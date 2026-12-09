import dev.local.meetingslive.core.ApiClient;
import dev.local.meetingslive.core.AudioStreamer;
import dev.local.meetingslive.core.Json;
import dev.local.meetingslive.core.Outbox;
import dev.local.meetingslive.core.SessionGate;
import dev.local.meetingslive.core.WavWriter;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Exercises the app's network and file code (the Android-free core) on a plain JDK against test/stub_server.py:
 * the API calls, the token, address fallback, photo outbox, the chunked audio stream with drops, a stalled network,
 * the end of a session, and the WAV writer. Run by test/run_tests.sh.
 */
public class CoreTest {
    static int checks, failures;
    static String stub;
    static final String TOKEN = "test-token-123";
    static final int RATE = 16000;

    public static void main(String[] args) throws Exception {
        stub = "http://127.0.0.1:" + args[0];
        File out = new File(args[1]);
        out.mkdirs();

        json();
        wav(out);
        ApiClient api = api();
        photos(api, out);
        stream(api);
        streamDrop(api);
        streamStall(api);
        streamRotation(api);
        sessionEnd(api);
        backup(api, new File(out, "test.wav"));

        System.out.printf("%n%d checks, %d failed%n", checks, failures);
        System.exit(failures == 0 ? 0 : 1);
    }

    // ------------------------------------------------------------------ helpers

    static void check(boolean ok, String what) {
        checks++;
        if (!ok) failures++;
        System.out.println((ok ? "  ok   " : "  FAIL ") + what);
    }

    static void section(String s) {
        System.out.println("\n" + s);
    }

    static Object control(String method, String path, String body) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(stub + path).openConnection();
        c.setRequestMethod(method);
        if (body != null) {
            c.setDoOutput(true);
            c.setRequestProperty("Content-Type", "application/json");
            try (OutputStream o = c.getOutputStream()) {
                o.write(body.getBytes(StandardCharsets.UTF_8));
            }
        }
        String text = new String(ApiClient.readAll(c.getInputStream()), StandardCharsets.UTF_8);
        c.disconnect();
        return Json.parse(text);
    }

    static Map<String, Object> log() throws IOException {
        return Json.obj(control("GET", "/_log", null));
    }

    static void mode(String json) throws IOException {
        control("POST", "/_mode", json);
    }

    /** Audio requests whose X-Start-Ms falls in [from, to). */
    static List<Map<String, Object>> audio(long from, long to) throws IOException {
        List<Map<String, Object>> r = new ArrayList<>();
        for (Object o : Json.list(log(), "audio")) {
            Map<String, Object> e = Json.obj(o);
            double s = Json.num(e, "start_ms", -1);
            if (s >= from && s < to) r.add(e);
        }
        return r;
    }

    /** How many ms of [from, from+lenMs) the requests' received bytes cover (overlaps count once). */
    static long covered(List<Map<String, Object>> reqs, long from, long lenMs) {
        boolean[] ms = new boolean[(int) lenMs];
        for (Map<String, Object> e : reqs) {
            long s = (long) Json.num(e, "start_ms", 0) - from;
            long n = (long) Json.num(e, "bytes", 0) / 32; // 32 bytes per ms at 16 kHz s16
            for (long k = Math.max(0, s); k < Math.min(lenMs, s + n); k++) ms[(int) k] = true;
        }
        long c = 0;
        for (boolean b : ms) if (b) c++;
        return c;
    }

    static byte[] tone(int samples, long offset) {
        byte[] b = new byte[samples * 2];
        for (int k = 0; k < samples; k++) {
            short v = (short) (8000 * Math.sin(2 * Math.PI * 440 * (offset + k) / RATE));
            b[2 * k] = (byte) v;
            b[2 * k + 1] = (byte) (v >> 8);
        }
        return b;
    }

    static void feed(AudioStreamer s, int frames, long paceMs) throws InterruptedException {
        for (int i = 0; i < frames; i++) {
            s.offer(tone(1600, i * 1600L), i * 1600L);
            if (paceMs > 0) Thread.sleep(paceMs);
        }
    }

    static int le32(byte[] h, int at) {
        return (h[at] & 0xff) | (h[at + 1] & 0xff) << 8 | (h[at + 2] & 0xff) << 16 | (h[at + 3] & 0xff) << 24;
    }

    // ------------------------------------------------------------------ tests

    static void json() {
        section("JSON");
        Map<String, Object> m = Json.obj(Json.parse(
            "{\"a\": 1, \"b\": [true, null, \"x\\\"y\\u00e9\"], \"c\": {\"d\": -2.5e1}, \"e\": \"\"}"));
        check(Json.num(m, "a", 0) == 1, "number");
        check(Boolean.TRUE.equals(Json.list(m, "b").get(0)) && Json.list(m, "b").get(1) == null, "true, null");
        check("x\"yé".equals(Json.list(m, "b").get(2)), "escapes and \\u");
        check(Json.num(Json.obj(m, "c"), "d", 0) == -25, "nested object, exponent");
        check("{\"k\":\"v\\n\\\"\",\"n\":null,\"b\":true}".equals(Json.object("k", "v\n\"", "n", null, "b", true)),
            "writer escapes");
        boolean threw = false;
        try {
            Json.parse("{\"a\":1,}");
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check(threw, "rejects bad JSON");
    }

    static void wav(File out) throws Exception {
        section("WAV writer");
        File f = new File(out, "test.wav");
        WavWriter w = new WavWriter(f, RATE);
        w.patchEveryMs = 0; // patch on every write: the file is valid at any moment
        for (int i = 0; i < 30; i++) w.write(tone(1600, i * 1600L), 0, 3200);
        byte[] h = new byte[44];
        try (RandomAccessFile r = new RandomAccessFile(f, "r")) {
            r.readFully(h);
        }
        check(le32(h, 40) >= 29 * 3200, "header is patched while recording (crash-safe): " + le32(h, 40) + " bytes");
        w.close();
        try (RandomAccessFile r = new RandomAccessFile(f, "r")) {
            r.readFully(h);
        }
        check(f.length() == 44 + 30 * 3200, "length " + f.length());
        check(new String(h, 0, 4, StandardCharsets.US_ASCII).equals("RIFF")
            && new String(h, 8, 4, StandardCharsets.US_ASCII).equals("WAVE"), "RIFF/WAVE");
        check(le32(h, 4) == 36 + 96000 && le32(h, 40) == 96000, "RIFF and data sizes");
        check(le32(h, 24) == RATE && h[22] == 1 && h[34] == 16, "16 kHz, mono, 16-bit");
    }

    static ApiClient api() throws Exception {
        section("API, token, addresses");
        ApiClient bad = new ApiClient(Arrays.asList("http://127.0.0.1:1", stub), "wrong");
        bad.probeTimeoutMs = 1000;
        try {
            bad.getState();
            check(false, "wrong token is refused");
        } catch (ApiClient.HttpError e) {
            check(e.code == 401 && "token".equals(e.error), "wrong token → 401 \"token\"");
        }
        ApiClient api = new ApiClient(Arrays.asList("http://127.0.0.1:1", stub + "/"), TOKEN);
        api.probeTimeoutMs = 1000;
        check(stub.equals(api.resolve()), "resolve skips the dead address, keeps " + api.base());
        Map<String, Object> st = api.getState();
        check(st != null && Json.obj(st, "session") == null, "state: no session yet");
        try {
            api.uploadPhoto(new byte[] {(byte) 0xff, (byte) 0xd8, 1, 2}, 1000, "phone");
            check(false, "photo without a session is refused");
        } catch (ApiClient.HttpError e) {
            check(e.code == 409 && "no-session".equals(e.error), "photo without a session → 409 no-session");
        }
        try {
            api.ask(null);
            check(false, "ask without a session is refused");
        } catch (ApiClient.HttpError e) {
            check(e.code == 409, "ask without a session → 409");
        }
        SessionGate gate = new SessionGate(api, false, null);
        check(gate.check() == AudioStreamer.Decision.WAIT && gate.note().contains("No session"),
            "gate without autoStart waits: " + gate.note());
        SessionGate auto = new SessionGate(api, true, null);
        check(auto.check() == AudioStreamer.Decision.STREAM && auto.sessionId() != null,
            "gate with autoStart starts a session: " + auto.sessionId());
        Map<String, Object> s = api.startSession("lecture", null);
        check(auto.sessionId().equals(Json.str(s, "id")), "startSession returns the running session");
        ApiClient away = new ApiClient(Collections.singletonList("http://127.0.0.1:1"), TOKEN);
        away.probeTimeoutMs = 500;
        try {
            away.getState();
            check(false, "unreachable laptop");
        } catch (ApiClient.HttpError e) {
            check(false, "unreachable laptop gives an IOException, not " + e.getMessage());
        } catch (IOException e) {
            check(e.getMessage().contains("not reachable"), "unreachable laptop → \"" + e.getMessage() + "\"");
        }
        return api;
    }

    static void photos(ApiClient api, File out) throws Exception {
        section("Photos and outbox");
        byte[] jpeg = new byte[50_000];
        jpeg[0] = (byte) 0xff;
        jpeg[1] = (byte) 0xd8;
        long taken = System.currentTimeMillis();
        Map<String, Object> p = api.uploadPhoto(jpeg, taken, "phone");
        check(p != null && "p001".equals(Json.str(p, "id")), "upload returns the photo id " + Json.str(p, "id"));
        Map<String, Object> got = Json.obj(Json.list(log(), "photos").get(0));
        check("phone".equals(Json.str(got, "source")) && Json.num(got, "bytes", 0) == jpeg.length
            && Json.bool(got, "jpeg"), "laptop got X-Source, the bytes, image/jpeg");
        check(Math.abs(Json.num(got, "taken_at", 0) * 1000 - taken) < 2, "X-Taken-At = shutter time");
        check("reading".equals(Json.str(api.explainPhoto("p001"), "status")), "explain → 202 with the photo");
        try {
            api.explainPhoto("p999");
            check(false, "explain of an unknown photo");
        } catch (ApiClient.HttpError e) {
            check(e.code == 404, "explain of an unknown photo → 404 (the app then asks instead)");
        }
        api.ask(null);
        check(Json.list(log(), "asks").size() == 1, "ask → 202");

        File dir = new File(out, "outbox");
        File[] old = dir.listFiles();
        if (old != null) for (File f : old) f.delete();
        Outbox box = new Outbox(dir);
        box.add(jpeg, 2000);
        box.add(jpeg, 1000);
        box.add(jpeg, 1000); // same millisecond: kept apart
        check(box.count() == 3, "three photos waiting");
        mode("{\"session\": null}");
        check(box.flush(api, "phone", null) == Outbox.Result.NO_SESSION && box.count() == 3,
            "no session: photos stay waiting (NO_SESSION)");
        ApiClient away = new ApiClient(Collections.singletonList("http://127.0.0.1:1"), TOKEN);
        away.probeTimeoutMs = 500;
        check(box.flush(away, "phone", null) == Outbox.Result.UNREACHABLE && box.count() == 3,
            "laptop away: photos stay waiting (UNREACHABLE)");
        api.startSession("lecture", null);
        List<Long> order = new ArrayList<>();
        List<String> ids = new ArrayList<>();
        Outbox.Result r = box.flush(api, "phone", (id, t) -> {
            order.add(t);
            ids.add(id);
        });
        check(r == Outbox.Result.ALL_SENT && box.count() == 0, "session back: all sent");
        check(order.equals(Arrays.asList(1000L, 1001L, 2000L)), "sent in the order taken: " + order);
        check(ids.size() == 3 && ids.get(0) != null, "listener gets the photo ids " + ids);
    }

    static void stream(ApiClient api) throws Exception {
        section("Audio stream: normal");
        long e0 = 1_764_580_000_000L;
        AudioStreamer s = new AudioStreamer(api, new SessionGate(api, false, null), RATE, e0, 900);
        s.start();
        feed(s, 50, 20); // 5 s of audio at 5x real time
        s.finish(15000);
        List<Map<String, Object>> reqs = audio(e0, e0 + 100_000);
        check(reqs.size() == 1, "one POST for 5 s (" + reqs.size() + ")");
        Map<String, Object> e = reqs.isEmpty() ? null : reqs.get(0);
        check(e != null && Json.num(e, "start_ms", 0) == e0, "X-Start-Ms = epoch of sample 0");
        check(e != null && "16000".equals(Json.str(e, "rate")) && Json.bool(e, "chunked")
            && "application/octet-stream".equals(Json.str(e, "content_type")), "X-Rate, chunked, octet-stream");
        check(e != null && Json.num(e, "bytes", 0) == 160_000 && Json.bool(e, "complete"),
            "laptop got all 160000 bytes and a clean end");
        check(s.confirmedSamples == 80_000 && s.lostSamples.get() == 0 && s.resentFrames == 0,
            "confirmed 80000 samples, none lost or resent");
    }

    static void streamDrop(ApiClient api) throws Exception {
        section("Audio stream: the laptop drops the connection");
        long e1 = 1_764_580_100_000L;
        mode("{\"drop_after\": 48000}");
        AudioStreamer s = new AudioStreamer(api, new SessionGate(api, false, null), RATE, e1, 900);
        s.start();
        feed(s, 50, 20);
        s.finish(20000);
        List<Map<String, Object>> reqs = audio(e1, e1 + 100_000);
        check(reqs.size() >= 2 && Json.bool(reqs.get(0), "dropped"), "dropped, then a new POST (" + reqs.size() + " POSTs)");
        boolean aligned = true;
        for (Map<String, Object> e : reqs) aligned &= ((long) Json.num(e, "start_ms", 0) - e1) % 100 == 0;
        check(aligned, "every X-Start-Ms is on a frame boundary");
        long cov = covered(reqs, e1, 5000);
        check(cov == 5000, "all 5 s reached the laptop (" + cov + " ms covered; " + s.resentFrames + " frames resent)");
        check(Json.bool(reqs.get(reqs.size() - 1), "complete") && s.lostSamples.get() == 0, "clean end, nothing lost");
    }

    static void streamStall(ApiClient api) throws Exception {
        section("Audio stream: the network stalls (watchdog)");
        long e2 = 1_764_580_200_000L;
        mode("{\"stall\": [32000, 20]}");
        AudioStreamer s = new AudioStreamer(api, new SessionGate(api, false, null), RATE, e2, 5000);
        s.stallMs = 1500;
        s.maxPostMs = 600_000; // one long POST, so the write itself blocks
        s.start();
        long t0 = System.currentTimeMillis();
        feed(s, 3000, 0); // 300 s of audio as fast as possible: fills the socket buffers
        s.finish(60000);
        long took = System.currentTimeMillis() - t0;
        List<Map<String, Object>> reqs = audio(e2, e2 + 1_000_000);
        check(reqs.size() >= 2 && Json.bool(reqs.get(0), "stalled"), "stalled POST cut, then resent (" + reqs.size() + " POSTs)");
        check(took < 19000, "didn't wait out the 20 s stall (" + took + " ms)");
        long cov = covered(reqs, e2, 300_000);
        check(cov == 300_000, "all 300 s reached the laptop (" + cov + " ms covered)");
    }

    static void streamRotation(ApiClient api) throws Exception {
        section("Audio stream: POSTs roll over and are confirmed");
        long e3 = 1_764_580_300_000L;
        AudioStreamer s = new AudioStreamer(api, new SessionGate(api, false, null), RATE, e3, 900);
        s.maxPostMs = 1000;
        s.start();
        feed(s, 50, 10);
        s.finish(15000);
        List<Map<String, Object>> reqs = audio(e3, e3 + 100_000);
        boolean contiguous = true;
        for (int k = 1; k < reqs.size(); k++) {
            long prevEnd = (long) Json.num(reqs.get(k - 1), "start_ms", 0) + (long) Json.num(reqs.get(k - 1), "bytes", 0) / 32;
            contiguous &= (long) Json.num(reqs.get(k), "start_ms", 0) == prevEnd;
        }
        check(reqs.size() == 5, "5 s in 1 s POSTs: " + reqs.size() + " POSTs");
        check(contiguous, "each POST starts where the previous ended");
        check(s.confirmedSamples == 80_000 && s.resentFrames == 0, "all confirmed by received_s, nothing resent");
    }

    static void sessionEnd(ApiClient api) throws Exception {
        section("Audio stream: the session ends on the laptop");
        long e4 = 1_764_580_400_000L;
        SessionGate gate = new SessionGate(api, true, null);
        AudioStreamer s = new AudioStreamer(api, gate, RATE, e4, 900);
        final String[] reason = {null};
        s.setListener(r -> reason[0] = r);
        s.start();
        Thread feeder = new Thread(() -> {
            try {
                feed(s, 60, 50);
            } catch (InterruptedException ignored) {
                // test over
            }
        });
        feeder.start();
        Thread.sleep(1000);
        mode("{\"session\": null}");
        feeder.join();
        s.finish(10000);
        check("Session ended on the laptop".equals(reason[0]), "listener told why: " + reason[0]);
        check(s.lostSamples.get() > 0, "what came after is counted as lost (" + s.lostSamples.get() / 16 + " ms; the phone's WAV has it)");
        Map<String, Object> started = api.startSession("lecture", null);
        check(started != null && Json.bool(started, "live"), "a new session can start afterwards");
        SessionGate old = new SessionGate(api, true, "some-old-session");
        check(old.check() == AudioStreamer.Decision.STREAM, "a stale session id from before is replaced by the live one");
    }

    static void backup(ApiClient api, File wav) throws Exception {
        section("Backup upload");
        long[] last = {0, 0};
        String file = api.uploadBackup(wav, 1_764_580_000_000L, (sent, total) -> {
            last[0] = sent;
            last[1] = total;
        });
        check(file != null && file.startsWith("phone-backup-"), "laptop stored it as " + file);
        Map<String, Object> b = Json.obj(Json.list(log(), "backups").get(0));
        check(Json.num(b, "bytes", 0) == wav.length() && Json.bool(b, "riff"), "all " + wav.length() + " bytes, a RIFF file");
        check(Json.num(b, "start_ms", 0) == 1_764_580_000_000L, "X-Start-Ms sent");
        check(last[0] == wav.length() && last[1] == wav.length(), "progress reached 100%");
    }
}
