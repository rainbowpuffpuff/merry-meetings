package dev.local.meetingslive.core;

import java.io.ByteArrayOutputStream;
import java.net.ConnectException;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * The laptop's Meetings Live API (see CONTRACT.md). It knows several addresses for the laptop (the Tailscale name,
 * the Tailscale IP, localhost over USB) and uses the first that answers; when a request can't connect it looks again
 * once. Plain java.net only, so it runs the same on Android and on a JDK.
 */
public final class ApiClient {
    /** The laptop answered with an error status; {@code error} is the contract's error code ("no-session", "token"). */
    public static final class HttpError extends IOException {
        public final int code;
        public final String error;

        public HttpError(int code, String error, String detail) {
            super("HTTP " + code + (error != null ? " " + error : "")
                + (detail != null && !detail.isEmpty() ? ": " + detail : ""));
            this.code = code;
            this.error = error;
        }
    }

    public interface Progress {
        void onProgress(long sent, long total);
    }

    private final List<String> candidates = new ArrayList<>(); // guarded by this
    private volatile String base;
    private volatile String token;
    public volatile int connectTimeoutMs = 4000;
    public volatile int readTimeoutMs = 15000;
    public volatile int probeTimeoutMs = 2000;

    public ApiClient(List<String> candidates, String token) {
        setCandidates(candidates);
        this.token = token;
    }

    public synchronized void setCandidates(List<String> list) {
        candidates.clear();
        for (String x : list) {
            String n = normalize(x);
            if (n != null && !candidates.contains(n)) candidates.add(n);
        }
        if (base == null || !candidates.contains(base)) base = candidates.isEmpty() ? null : candidates.get(0);
    }

    public synchronized List<String> candidates() {
        return new ArrayList<>(candidates);
    }

    public void setToken(String t) {
        token = t;
    }

    public String token() {
        return token;
    }

    /** The address in use (may be null before the first successful contact). */
    public String base() {
        return base;
    }

    /** "your-laptop.your-tailnet.ts.net:8790/" → "http://your-laptop.your-tailnet.ts.net:8790"; blank → null. */
    public static String normalize(String url) {
        if (url == null) return null;
        String u = url.trim();
        while (u.endsWith("/")) u = u.substring(0, u.length() - 1);
        if (u.isEmpty()) return null;
        if (!u.startsWith("http://") && !u.startsWith("https://")) u = "http://" + u;
        return u;
    }

    /**
     * Tries every address (GET /api/state) and keeps the first that answers. A 401 counts as an answer (the laptop
     * is there; the token is wrong). Returns the address, or null when none answers.
     */
    public String resolve() {
        for (String b : candidates()) {
            int code = probe(b, token, probeTimeoutMs);
            if (code == 200 || code == 401) {
                base = b;
                return b;
            }
        }
        return null;
    }

    /** HTTP status of GET /api/state at this address, or -1 if it can't be reached. */
    public static int probe(String base, String token, int timeoutMs) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(base + "/api/state").openConnection();
            c.setConnectTimeout(timeoutMs);
            c.setReadTimeout(timeoutMs);
            c.setUseCaches(false);
            if (token != null && !token.isEmpty()) c.setRequestProperty("X-Token", token);
            int code = c.getResponseCode();
            InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream();
            if (in != null) readAll(in);
            return code;
        } catch (IOException e) {
            return -1;
        } finally {
            if (c != null) c.disconnect();
        }
    }

    // ------------------------------------------------------------------ the API

    public Map<String, Object> getState() throws IOException {
        return Json.obj(call("GET", "/api/state", null, null, null));
    }

    /** POST /api/session/start; returns the Session (the running one if there is one). */
    public Map<String, Object> startSession(String kind, String title) throws IOException {
        String body = title == null ? Json.object("kind", kind) : Json.object("kind", kind, "title", title);
        return Json.obj(Json.obj(call("POST", "/api/session/start", "application/json", utf8(body), null)), "session");
    }

    public Map<String, Object> stopSession() throws IOException {
        return Json.obj(Json.obj(call("POST", "/api/session/stop", "application/json", utf8("{}"), null)), "session");
    }

    /** POST /api/photo/{id}/explain (202); returns the Photo. */
    public Map<String, Object> explainPhoto(String id) throws IOException {
        String path = "/api/photo/" + URLEncoder.encode(id, "UTF-8") + "/explain";
        return Json.obj(Json.obj(call("POST", path, "application/json", utf8("{}"), null)), "photo");
    }

    /** POST /api/agent/ask: no prompt = analyse the recent transcript now. */
    public void ask(String prompt) throws IOException {
        String body = prompt == null ? "{}" : Json.object("prompt", prompt);
        call("POST", "/api/agent/ask", "application/json", utf8(body), null);
    }

    /** POST /api/photo with the JPEG; returns the Photo. 409 (HttpError "no-session") when no session runs. */
    public Map<String, Object> uploadPhoto(byte[] jpeg, long takenAtMs, String source) throws IOException {
        Map<String, String> h = new HashMap<>();
        h.put("X-Taken-At", Long.toString(takenAtMs));
        h.put("X-Source", source);
        return Json.obj(Json.obj(call("POST", "/api/photo", "image/jpeg", jpeg, h)), "photo");
    }

    /** POST /api/audio/phone-backup with the phone's full WAV copy; returns the file name the laptop stored. */
    public String uploadBackup(File wav, long startMs, Progress progress) throws IOException {
        String b = base != null ? base : resolve();
        if (b == null) throw new ConnectException("laptop not reachable");
        HttpURLConnection c = open(b, "POST", "/api/audio/phone-backup");
        try {
            long total = wav.length();
            c.setDoOutput(true);
            c.setReadTimeout(120000); // the laptop answers after it has stored the whole file
            c.setRequestProperty("Content-Type", "audio/wav");
            c.setRequestProperty("X-Start-Ms", Long.toString(startMs));
            c.setFixedLengthStreamingMode(total);
            byte[] buf = new byte[64 * 1024];
            long sent = 0;
            try (InputStream in = new FileInputStream(wav); OutputStream out = c.getOutputStream()) {
                int n;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                    sent += n;
                    if (progress != null) progress.onProgress(sent, total);
                }
            }
            return Json.str(Json.obj(readJson(c)), "file");
        } finally {
            c.disconnect();
        }
    }

    /**
     * A connection for streaming a request body (the phone's audio). Uses the current address; the caller sets the
     * method, headers and streaming mode.
     */
    public HttpURLConnection openStreaming(String path) throws IOException {
        String b = base != null ? base : resolve();
        if (b == null) throw new ConnectException("laptop not reachable");
        return open(b, "POST", path);
    }

    // ------------------------------------------------------------------ plumbing

    /** One request; if it can't connect, look for the laptop again once and retry. HTTP errors are not retried. */
    private Object call(String method, String path, String type, byte[] body, Map<String, String> headers)
            throws IOException {
        String b = base;
        if (b == null) {
            b = resolve();
            if (b == null) throw new ConnectException("laptop not reachable");
        }
        try {
            return once(b, method, path, type, body, headers);
        } catch (HttpError e) {
            throw e;
        } catch (IOException e) {
            String nb = resolve();
            if (nb == null) throw new ConnectException("laptop not reachable");
            return once(nb, method, path, type, body, headers);
        }
    }

    private Object once(String b, String method, String path, String type, byte[] body, Map<String, String> headers)
            throws IOException {
        HttpURLConnection c = open(b, method, path);
        try {
            if (headers != null) for (Map.Entry<String, String> h : headers.entrySet()) {
                c.setRequestProperty(h.getKey(), h.getValue());
            }
            if (body != null) {
                c.setDoOutput(true);
                c.setRequestProperty("Content-Type", type);
                c.setFixedLengthStreamingMode(body.length);
                try (OutputStream o = c.getOutputStream()) {
                    o.write(body);
                }
            }
            return readJson(c);
        } finally {
            c.disconnect();
        }
    }

    HttpURLConnection open(String b, String method, String path) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(b + path).openConnection();
        c.setRequestMethod(method);
        c.setConnectTimeout(connectTimeoutMs);
        c.setReadTimeout(readTimeoutMs);
        c.setUseCaches(false);
        String t = token;
        if (t != null && !t.isEmpty()) c.setRequestProperty("X-Token", t);
        c.setRequestProperty("Accept", "application/json");
        return c;
    }

    /** Reads the answer; turns 4xx/5xx into HttpError with the contract's error code. */
    public static Object readJson(HttpURLConnection c) throws IOException {
        int code = c.getResponseCode();
        InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream();
        String text = in == null ? "" : new String(readAll(in), StandardCharsets.UTF_8);
        Object parsed = null;
        try {
            if (!text.trim().isEmpty()) parsed = Json.parse(text);
        } catch (RuntimeException e) {
            parsed = null;
        }
        if (code >= 400) {
            Map<String, Object> m = Json.obj(parsed);
            String detail = Json.str(m, "detail");
            if (m == null && !text.isEmpty()) detail = text.length() > 200 ? text.substring(0, 200) : text;
            throw new HttpError(code, Json.str(m, "error"), detail);
        }
        return parsed;
    }

    public static byte[] readAll(InputStream in) throws IOException {
        try (InputStream s = in) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[16 * 1024];
            int n;
            while ((n = s.read(buf)) > 0) out.write(buf, 0, n);
            return out.toByteArray();
        }
    }

    static byte[] utf8(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
    }
}
