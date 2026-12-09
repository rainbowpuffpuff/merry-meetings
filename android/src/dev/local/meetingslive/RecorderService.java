package dev.local.meetingslive;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;

import java.io.File;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.Locale;

import dev.local.meetingslive.core.AudioStreamer;
import dev.local.meetingslive.core.Outbox;
import dev.local.meetingslive.core.SessionGate;
import dev.local.meetingslive.core.WavWriter;

/**
 * Records the phone's microphone (16 kHz mono PCM) as a foreground service, so it keeps going with the screen off.
 * Every 100 ms frame goes to a full local WAV copy and to the laptop (POST /api/audio/phone, see AudioStreamer).
 * It also sends waiting photos while it runs, and stops by itself when the session ends on the laptop.
 */
public class RecorderService extends Service {
    static final String ACTION_START = "dev.local.meetingslive.START";
    static final String ACTION_STOP = "dev.local.meetingslive.STOP";
    static final String EXTRA_SESSION = "session";
    static final int RATE = 16000;
    private static final int NOTIF_ID = 1;
    private static final String CHANNEL = "recording";

    /** What the screen shows. Written by the service's threads, read by the screen's ticker. */
    static final class Status {
        volatile boolean recording;
        volatile long startEpochMs;
        volatile float level;
        volatile boolean streaming;
        volatile String note = "";
        volatile long sentBytes;
        volatile double gapSeconds;
        volatile boolean everStreamed;
        volatile File wavFile;
        volatile String endNote;      // why it stopped (set when it stops)
        volatile long endedAt;        // 0 while recording; set once the copy is closed
        volatile boolean sessionEnded; // the session ended on the laptop (no need to ask to end it)
    }

    static final Status STATUS = new Status();

    private final Handler main = new Handler(Looper.getMainLooper());
    private AudioRecord rec;
    private Thread recThread, watchThread;
    private volatile boolean stopFlag;
    private AudioStreamer streamer;
    private SessionGate gate;
    private WavWriter wav;
    private PowerManager.WakeLock wake;
    private WifiManager.WifiLock wifi;
    private volatile long samples;
    private volatile String lastNotified = "";

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_STOP.equals(action)) {
            stopRecording("Stopped on the phone", false);
            return START_NOT_STICKY;
        }
        if (ACTION_START.equals(action)) {
            Shared.init(this);
            // Every startForegroundService() must be answered with startForeground(), even when already recording.
            if (!startForegroundNow()) {
                if (!STATUS.recording) stopSelf();
                return START_NOT_STICKY;
            }
            if (STATUS.recording) return START_NOT_STICKY;
            String err = startRecording(intent.getStringExtra(EXTRA_SESSION));
            if (err != null) {
                STATUS.recording = false;
                STATUS.endNote = err;
                STATUS.endedAt = System.currentTimeMillis();
                stopForegroundCompat();
                stopSelf();
            }
        }
        return START_NOT_STICKY;
    }

    // ------------------------------------------------------------------ foreground notification

    private boolean startForegroundNow() {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26 && nm != null && nm.getNotificationChannel(CHANNEL) == null) {
            NotificationChannel ch = new NotificationChannel(CHANNEL, "Recording", NotificationManager.IMPORTANCE_LOW);
            ch.setDescription("Shown while Meetings Live records the microphone");
            ch.setShowBadge(false);
            nm.createNotificationChannel(ch);
        }
        try {
            Notification n = STATUS.recording ? notification(STATUS.note, STATUS.startEpochMs)
                : notification("Connecting to the laptop…", System.currentTimeMillis());
            if (Build.VERSION.SDK_INT >= 29) {
                startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
            } else {
                startForeground(NOTIF_ID, n);
            }
            return true;
        } catch (RuntimeException e) { // e.g. SecurityException without the microphone permission
            STATUS.endNote = "Can't record: " + e.getMessage();
            STATUS.endedAt = System.currentTimeMillis();
            return false;
        }
    }

    private Notification notification(String text, long when) {
        Intent open = new Intent(this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent openPi = PendingIntent.getActivity(this, 0, open,
            PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Intent stop = new Intent(this, RecorderService.class).setAction(ACTION_STOP);
        PendingIntent stopPi = PendingIntent.getService(this, 1, stop,
            PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, CHANNEL)
            : new Notification.Builder(this);
        b.setSmallIcon(R.drawable.ic_stat_rec)
            .setContentTitle("Meetings Live is recording")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setShowWhen(true)
            .setWhen(when)
            .setUsesChronometer(true)
            .setContentIntent(openPi)
            .addAction(new Notification.Action.Builder(null, "Stop", stopPi).build());
        if (Build.VERSION.SDK_INT >= 31) b.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE);
        return b.build();
    }

    private void updateNotification(String text) {
        if (text == null || text.equals(lastNotified) || !STATUS.recording) return;
        lastNotified = text;
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm != null) nm.notify(NOTIF_ID, notification(text, STATUS.startEpochMs));
    }

    private void stopForegroundCompat() {
        if (Build.VERSION.SDK_INT >= 24) stopForeground(STOP_FOREGROUND_REMOVE);
        else stopForeground(true);
    }

    // ------------------------------------------------------------------ recording

    /** Returns null when recording started, else why not. */
    private String startRecording(String sessionId) {
        int min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        int size = Math.max(min, RATE * 2); // 1 s of slack
        try {
            rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, size);
            if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
                rec.release();
                rec = new AudioRecord(MediaRecorder.AudioSource.MIC, RATE, AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT, size);
            }
        } catch (SecurityException e) {
            return "Meetings Live needs the microphone permission";
        } catch (RuntimeException e) {
            return "Microphone unavailable: " + e.getMessage();
        }
        if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
            rec.release();
            rec = null;
            return "Microphone unavailable (another app may be using it)";
        }
        try {
            rec.startRecording();
        } catch (IllegalStateException e) {
            rec.release();
            rec = null;
            return "Microphone unavailable: " + e.getMessage();
        }
        long epoch0 = System.currentTimeMillis();
        String stamp = new SimpleDateFormat("yyyyMMdd-HHmmss-SSS", Locale.US).format(new Date(epoch0));
        File f = new File(Shared.recordingsDir(this), "phone-" + stamp + ".wav");
        try {
            wav = new WavWriter(f, RATE);
        } catch (IOException e) {
            wav = null; // still stream; the laptop keeps the audio
        }

        stopFlag = false;
        samples = 0;
        STATUS.recording = true;
        STATUS.startEpochMs = epoch0;
        STATUS.level = 0;
        STATUS.streaming = false;
        STATUS.note = "Connecting to the laptop…";
        STATUS.sentBytes = 0;
        STATUS.gapSeconds = 0;
        STATUS.everStreamed = false;
        STATUS.wavFile = wav != null ? f : null;
        STATUS.endNote = null;
        STATUS.endedAt = 0;
        STATUS.sessionEnded = false;

        gate = new SessionGate(Shared.api, true, sessionId);
        streamer = new AudioStreamer(Shared.api, gate, RATE, epoch0, 900); // 90 s may wait while the laptop is away
        streamer.setListener(reason -> stopRecording(reason, true));
        streamer.start();

        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (pm != null) {
            wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "meetingslive:record");
            wake.acquire(8 * 3600 * 1000L);
        }
        WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
        if (wm != null) {
            //noinspection deprecation
            wifi = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "meetingslive:stream");
            wifi.acquire();
        }

        recThread = new Thread(this::recordLoop, "ml-record");
        recThread.setPriority(Thread.MAX_PRIORITY);
        recThread.start();
        watchThread = new Thread(this::watchLoop, "ml-watch");
        watchThread.start();
        updateNotification("Connecting to the laptop…");
        return null;
    }

    private void recordLoop() {
        byte[] buf = new byte[RATE / 10 * 2]; // 100 ms
        float level = 0f;
        while (!stopFlag) {
            int got = 0;
            while (got < buf.length && !stopFlag) {
                int n = rec.read(buf, got, buf.length - got);
                if (n < 0) {
                    if (stopFlag) return; // read() fails once the recorder is stopped: expected
                    STATUS.note = "Microphone error " + n;
                    main.post(() -> stopRecording("Microphone error " + n, false));
                    return;
                }
                got += n;
            }
            if (got == 0) continue;
            byte[] frame = got == buf.length ? buf.clone() : Arrays.copyOf(buf, got);
            WavWriter w = wav;
            if (w != null) {
                try {
                    w.write(frame, 0, frame.length);
                } catch (IOException e) {
                    STATUS.note = "Can't write the phone's copy: " + e.getMessage();
                }
            }
            streamer.offer(frame, samples);
            samples += frame.length / 2;
            int peak = 0;
            for (int k = 0; k + 1 < frame.length; k += 2) {
                int v = Math.abs((short) ((frame[k] & 0xff) | (frame[k + 1] << 8)));
                if (v > peak) peak = v;
            }
            level = Math.max(peak / 32768f, level * 0.75f);
            STATUS.level = level;
        }
    }

    private void watchLoop() {
        int tick = 0;
        while (!stopFlag) {
            try {
                Thread.sleep(1000);
            } catch (InterruptedException e) {
                return;
            }
            tick++;
            AudioStreamer s = streamer;
            if (s == null) continue;
            STATUS.streaming = s.connected;
            STATUS.sentBytes = s.bytesSent;
            if (s.connections > 0) STATUS.everStreamed = true;
            String gateNote = gate.note();
            String note = s.connected ? "Streaming to the laptop"
                : (gateNote != null && !gateNote.isEmpty() ? gateNote : s.note);
            STATUS.note = note;
            if (gate.sessionId() != null) Shared.noteSession(gate.sessionId(), gate.sessionTitle());
            if (tick % 3 == 0) updateNotification(note);
            // Photos taken while the screen was off or the laptop was away.
            if (tick % 15 == 0 && Shared.outbox.count() > 0) {
                Outbox.Result r = Shared.outbox.flush(Shared.api, "phone", (id, t) -> {
                    Shared.lastPhotoId = id;
                    if (Shared.explainWhenSent && id != null) {
                        Shared.explainWhenSent = false;
                        try {
                            Shared.api.explainPhoto(id);
                        } catch (IOException ignored) {
                            // the screen's Explain can be pressed again
                        }
                    }
                });
                if (r == Outbox.Result.NO_SESSION) STATUS.note = "Photos wait: no session on the laptop";
            }
            // Did the session end on the laptop? (The streamer only asks when it reconnects.)
            if (tick % 5 == 0 && s.connected && gate.check() == AudioStreamer.Decision.STOP) {
                main.post(() -> stopRecording(gate.note(), true));
                return;
            }
        }
    }

    /** Stops recording; the slow parts (draining the stream, closing the WAV) run off the main thread. */
    private synchronized void stopRecording(String reason, boolean sessionEnded) {
        if (!STATUS.recording) {
            main.post(() -> {
                stopForegroundCompat();
                stopSelf();
            });
            return;
        }
        STATUS.recording = false;
        STATUS.endNote = reason;
        STATUS.sessionEnded = sessionEnded;
        stopFlag = true;
        final AudioRecord r = rec;
        final WavWriter w = wav;
        final AudioStreamer s = streamer;
        final Thread rt = recThread;
        new Thread(() -> {
            try {
                if (r != null) r.stop();
            } catch (IllegalStateException ignored) {
                // already stopped
            }
            if (rt != null) {
                try {
                    rt.join(2000);
                } catch (InterruptedException ignored) {
                    Thread.currentThread().interrupt();
                }
            }
            if (r != null) r.release();
            if (w != null) {
                try {
                    w.close();
                } catch (IOException ignored) {
                    // the header was patched a few seconds ago at worst
                }
            }
            if (s != null) {
                s.finish(sessionEnded ? 500 : 8000); // send what is queued and get the last confirmation
                STATUS.sentBytes = s.bytesSent;
                if (s.connections > 0) STATUS.everStreamed = true;
                STATUS.gapSeconds = s.lostSamples.get() / (double) RATE;
            }
            if (wake != null && wake.isHeld()) wake.release();
            if (wifi != null && wifi.isHeld()) wifi.release();
            STATUS.streaming = false;
            STATUS.level = 0;
            STATUS.endedAt = System.currentTimeMillis();
            main.post(() -> {
                stopForegroundCompat();
                stopSelf();
            });
        }, "ml-stop").start();
    }

    @Override
    public void onDestroy() {
        if (STATUS.recording) stopRecording("Stopped", false);
        super.onDestroy();
    }
}
