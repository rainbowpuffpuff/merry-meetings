package dev.local.meetingslive;

import android.content.Context;

import java.io.File;

import dev.local.meetingslive.core.ApiClient;
import dev.local.meetingslive.core.Outbox;

/** State shared by the screen and the recording service (one process). */
final class Shared {
    static ApiClient api;
    static Outbox outbox;
    /** The latest photo this phone sent, for Explain. Cleared when the session changes. */
    static volatile String lastPhotoId;
    /** Explain the next photo as soon as it reaches the laptop. */
    static volatile boolean explainWhenSent;
    static volatile String sessionId;
    static volatile String sessionTitle;

    private Shared() {}

    static synchronized void init(Context c) {
        Context app = c.getApplicationContext();
        if (api == null) {
            api = new ApiClient(Prefs.candidates(app), Prefs.token(app));
            outbox = new Outbox(new File(app.getFilesDir(), "outbox"));
        }
    }

    /** After pairing or Settings changed the address or token. */
    static synchronized void reload(Context c) {
        init(c);
        api.setCandidates(Prefs.candidates(c));
        api.setToken(Prefs.token(c));
    }

    static void noteSession(String id, String title) {
        if (id != null && !id.equals(sessionId)) {
            sessionId = id;
            lastPhotoId = null;
        }
        if (title != null) sessionTitle = title;
    }

    /** The phone's own WAV copies: Android/data/dev.local.meetingslive/files/recordings (adb pull works). */
    static File recordingsDir(Context c) {
        File d = c.getExternalFilesDir("recordings");
        if (d == null) d = new File(c.getFilesDir(), "recordings");
        //noinspection ResultOfMethodCallIgnored
        d.mkdirs();
        return d;
    }

    static File latestRecording(Context c) {
        File[] files = recordingsDir(c).listFiles((dir, name) -> name.endsWith(".wav"));
        File best = null;
        if (files != null) for (File f : files) {
            if (best == null || f.lastModified() > best.lastModified()) best = f;
        }
        return best;
    }

    /** "phone-20261201-101530.wav" → its start time (epoch ms), from the name the service gives it. */
    static long startOf(File wav) {
        try {
            String stamp = wav.getName().replace("phone-", "").replace(".wav", "");
            java.text.SimpleDateFormat f = new java.text.SimpleDateFormat("yyyyMMdd-HHmmss-SSS", java.util.Locale.US);
            java.util.Date d = f.parse(stamp);
            return d == null ? wav.lastModified() : d.getTime();
        } catch (Exception e) {
            return wav.lastModified();
        }
    }
}
