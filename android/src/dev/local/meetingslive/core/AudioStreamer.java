package dev.local.meetingslive.core;

import java.io.IOException;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Streams the phone's audio to the laptop: POST /api/audio/phone with chunked transfer, raw PCM s16le mono
 * (CONTRACT.md). The recording thread hands over 100 ms frames with {@link #offer}, which never blocks; a worker
 * thread writes them.
 *
 * <p>Nothing is lost silently. A POST lasts at most {@link #maxPostMs}; when it ends, the laptop answers
 * {@code {"received_s": ...}}, which confirms what arrived. Frames it didn't get (a dropped connection, a network that
 * swallowed what was still in the socket buffer) are sent again in the next POST, whose X-Start-Ms says where they
 * belong. The laptop places each body at its X-Start-Ms, so a resent frame may overlap what it already has. A
 * watchdog cuts a connection whose write has hung. Only when the laptop is away for longer than the queue holds
 * (90 s by default) are frames dropped; those are counted in {@link #lostSamples} (the phone's own WAV has them).
 */
public final class AudioStreamer {
    public enum Decision { STREAM, WAIT, STOP }

    /** Asked before each (re)connection: may we stream now? Should block at most a few seconds. */
    public interface Gate {
        Decision check();

        /** Why the last check said WAIT or STOP ("Laptop not reachable", "No session", ...). */
        String note();
    }

    public interface Listener {
        /** The gate said STOP (e.g. the session ended on the laptop). Called once, on the worker thread. */
        void onStop(String reason);
    }

    static final class Frame {
        final byte[] pcm;
        final long sample;

        Frame(byte[] pcm, long sample) {
            this.pcm = pcm;
            this.sample = sample;
        }

        long end() {
            return sample + pcm.length / 2;
        }
    }

    private final ApiClient api;
    private final Gate gate;
    private final int rate;
    private final long epochMs0;
    private final ArrayBlockingQueue<Frame> queue;
    private volatile Listener listener;

    private volatile boolean running;
    private Thread worker;
    private Thread watchdog;
    private volatile HttpURLConnection conn;
    // Worker thread only:
    private OutputStream out;
    private long nextSample = -1;                       // the sample the open POST expects next
    private long postStart = -1;                        // first sample of the open POST
    private final ArrayDeque<Frame> retry = new ArrayDeque<>();   // to send before new frames, in order
    private final List<Frame> inFlight = new ArrayList<>();       // written in the open POST, not yet confirmed
    private volatile long writeStarted;                 // System.nanoTime() when a write began; 0 when idle

    /** A write (or the end of a POST) that takes longer than this is treated as a dead connection. */
    public volatile long stallMs = 8000;
    /** Longest wait between reconnection attempts. */
    public volatile long maxBackoffMs = 5000;
    /** A POST covers at most this much audio; its answer confirms what arrived. */
    public volatile long maxPostMs = 20000;
    /** How long to wait for the laptop's answer when a POST ends. */
    public volatile int answerTimeoutMs = 10000;

    // Status, read by the UI.
    public volatile boolean connected;
    public volatile long bytesSent;                     // includes resent frames
    public volatile long confirmedSamples;              // the laptop said it got these (overlaps counted twice)
    public volatile long resentFrames;
    public volatile int connections;
    public final AtomicLong lostSamples = new AtomicLong(); // never reached the laptop
    public volatile String note = "";
    public volatile String stopReason;

    /**
     * @param epochMs0       wall-clock time (epoch ms) of sample 0
     * @param capacityFrames how many frames may wait while the laptop is away (900 = 90 s of 100 ms frames)
     */
    public AudioStreamer(ApiClient api, Gate gate, int rate, long epochMs0, int capacityFrames) {
        this.api = api;
        this.gate = gate;
        this.rate = rate;
        this.epochMs0 = epochMs0;
        this.queue = new ArrayBlockingQueue<>(capacityFrames);
    }

    public void setListener(Listener l) {
        listener = l;
    }

    /** Epoch ms of a sample index. */
    public long epochOf(long sample) {
        return epochMs0 + sample * 1000L / rate;
    }

    /** From the recording thread. Never blocks: when the queue is full the oldest frame is dropped. */
    public void offer(byte[] pcm, long sample) {
        Frame f = new Frame(pcm, sample);
        while (!queue.offer(f)) {
            Frame old = queue.poll();
            if (old != null) lostSamples.addAndGet(old.pcm.length / 2);
        }
    }

    public synchronized void start() {
        if (running) return;
        running = true;
        worker = new Thread(this::loop, "ml-stream");
        worker.start();
        watchdog = new Thread(this::watch, "ml-stream-watch");
        watchdog.setDaemon(true);
        watchdog.start();
    }

    /**
     * Sends what is still queued and ends the POST cleanly, giving up after maxWaitMs (or at once if the laptop can't
     * be reached). Safe to call from any thread, also more than once.
     */
    public void finish(long maxWaitMs) {
        running = false;
        Thread w = worker;
        if (w == null || w == Thread.currentThread()) return;
        try {
            w.join(maxWaitMs);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
        if (w.isAlive()) {
            w.interrupt();
            abort();
            try {
                w.join(3000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
    }

    /** Cuts the current connection (a blocked write or wait then fails). */
    private void abort() {
        HttpURLConnection c = conn;
        if (c != null) c.disconnect();
    }

    private void loop() {
        long backoff = 300;
        int endAttempts = 0;
        try {
            while (!Thread.currentThread().isInterrupted()) {
                Frame f = retry.pollFirst();
                if (f == null) {
                    try {
                        f = queue.poll(200, TimeUnit.MILLISECONDS);
                    } catch (InterruptedException e) {
                        break;
                    }
                }
                if (f == null) {
                    if (running) continue;
                    // Stopping and everything is written: end the POST; resend what it says is missing (twice at most).
                    if (out == null) break;
                    List<Frame> missing = endPost();
                    if (missing.isEmpty() || ++endAttempts > 2) break;
                    pushFront(missing, null);
                    continue;
                }
                if (out == null || f.sample != nextSample) {
                    if (out != null) {
                        pushFront(endPost(), f);
                        continue; // the earliest frame goes first
                    }
                    Decision d = gate.check();
                    if (d == Decision.STOP) {
                        stopReason = gate.note();
                        note = stopReason;
                        retry.addFirst(f);
                        Listener l = listener;
                        if (l != null) l.onStop(stopReason);
                        break;
                    }
                    if (d == Decision.WAIT) {
                        connected = false;
                        note = gate.note();
                        retry.addFirst(f);
                        if (!running) break; // stopping, laptop away: the phone's WAV has it all
                        sleep(backoff);
                        backoff = Math.min(backoff * 2, maxBackoffMs);
                        continue;
                    }
                    try {
                        openPost(f.sample);
                        backoff = 300;
                    } catch (IOException e) {
                        dropConnection();
                        note = "Laptop not reachable";
                        retry.addFirst(f);
                        if (!running) break;
                        sleep(backoff);
                        backoff = Math.min(backoff * 2, maxBackoffMs);
                        continue;
                    }
                }
                try {
                    writeStarted = System.nanoTime();
                    out.write(f.pcm);
                    out.flush();
                    writeStarted = 0;
                } catch (IOException e) {
                    writeStarted = 0;
                    note = "Connection dropped; resending";
                    List<Frame> again = new ArrayList<>(inFlight);
                    inFlight.clear();
                    dropConnection();
                    pushFront(again, f);
                    if (!running && Thread.currentThread().isInterrupted()) break;
                    sleep(backoff);
                    backoff = Math.min(backoff * 2, maxBackoffMs);
                    continue;
                }
                inFlight.add(f);
                nextSample = f.end();
                bytesSent += f.pcm.length;
                if ((nextSample - postStart) * 1000L / rate >= maxPostMs) pushFront(endPost(), null);
            }
        } finally {
            if (out != null) endPost(); // interrupted: best effort, no resend
            dropConnection();
            connected = false;
            long unsent = 0;
            for (Frame r : retry) unsent += r.pcm.length / 2;
            for (Frame r : inFlight) unsent += r.pcm.length / 2;
            for (Frame r : queue) unsent += r.pcm.length / 2;
            retry.clear();
            inFlight.clear();
            queue.clear();
            lostSamples.addAndGet(unsent);
        }
    }

    /** Puts frames back in front of the retry queue, in sample order, followed by {@code then} if not null. */
    private void pushFront(List<Frame> frames, Frame then) {
        if (then != null) retry.addFirst(then);
        for (int k = frames.size() - 1; k >= 0; k--) {
            retry.addFirst(frames.get(k));
            resentFrames++;
        }
    }

    private void openPost(long sample) throws IOException {
        HttpURLConnection c = api.openStreaming("/api/audio/phone");
        c.setDoOutput(true);
        c.setChunkedStreamingMode(8192);
        c.setRequestProperty("Content-Type", "application/octet-stream");
        c.setRequestProperty("X-Start-Ms", Long.toString(epochOf(sample)));
        c.setRequestProperty("X-Rate", Integer.toString(rate));
        c.setReadTimeout(answerTimeoutMs);
        conn = c;
        writeStarted = System.nanoTime(); // connecting can hang too
        try {
            out = c.getOutputStream();
        } finally {
            writeStarted = 0;
        }
        postStart = sample;
        nextSample = sample;
        inFlight.clear();
        connections++;
        connected = true;
        note = "Streaming to the laptop";
    }

    /**
     * Ends the open POST and reads the laptop's answer. Returns the frames the laptop did not confirm (all of them if
     * it didn't answer; none if it answered 409: the session is over and the gate will say so).
     */
    private List<Frame> endPost() {
        List<Frame> unconfirmed = new ArrayList<>(inFlight);
        inFlight.clear();
        HttpURLConnection c = conn;
        OutputStream o = out;
        out = null;
        connected = false;
        if (c == null || o == null) {
            dropConnection();
            return unconfirmed;
        }
        try {
            writeStarted = System.nanoTime();
            o.close(); // the last chunk
            int code = c.getResponseCode();
            writeStarted = 0;
            if (code >= 400) {
                try {
                    ApiClient.readJson(c);
                } catch (ApiClient.HttpError e) {
                    note = "no-session".equals(e.error) ? "No session on the laptop" : e.getMessage();
                }
                if (code == 409) {
                    for (Frame f : unconfirmed) lostSamples.addAndGet(f.pcm.length / 2);
                    return Collections.emptyList();
                }
                return unconfirmed;
            }
            Map<String, Object> answer = Json.obj(ApiClient.readJson(c));
            double receivedS = Json.num(answer, "received_s", -1);
            if (receivedS < 0) return Collections.emptyList(); // no count: trust it
            long got = Math.round(receivedS * rate);
            confirmedSamples += got;
            long confirmedEnd = postStart + got;
            List<Frame> missing = new ArrayList<>();
            for (Frame f : unconfirmed) {
                if (f.end() > confirmedEnd + 1) missing.add(f);
            }
            if (!missing.isEmpty()) note = "The laptop missed " + missing.size() / 10.0 + " s; resending";
            return missing;
        } catch (IOException e) {
            writeStarted = 0;
            return unconfirmed; // no answer: send all of it again
        } finally {
            writeStarted = 0;
            dropConnection();
        }
    }

    private void dropConnection() {
        HttpURLConnection c = conn;
        conn = null;
        out = null;
        connected = false;
        if (c != null) c.disconnect();
    }

    private void watch() {
        while (true) {
            Thread w = worker;
            if (w == null || !w.isAlive()) return;
            long ws = writeStarted;
            if (ws != 0 && System.nanoTime() - ws > stallMs * 1_000_000L) {
                note = "Network stalled; reconnecting";
                writeStarted = 0;
                abort();
            }
            sleep(250);
        }
    }

    private static void sleep(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }
}
