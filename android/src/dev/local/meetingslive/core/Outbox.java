package dev.local.meetingslive.core;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Photos waiting to reach the laptop, one JPEG file each ({@code p_<takenAtMs>.jpg}), so nothing is lost when the
 * laptop is away or the app is closed. {@link #flush} sends them in the order they were taken.
 */
public final class Outbox {
    public static final class Item {
        public final File file;
        public final long takenAtMs;

        Item(File file, long takenAtMs) {
            this.file = file;
            this.takenAtMs = takenAtMs;
        }
    }

    public enum Result { NOTHING, ALL_SENT, NO_SESSION, UNREACHABLE, ERROR }

    public interface Listener {
        void onSent(String photoId, long takenAtMs);
    }

    private static final Pattern NAME = Pattern.compile("p_(\\d+)\\.jpg");
    private final File dir;
    public volatile String lastError = "";

    public Outbox(File dir) {
        this.dir = dir;
        dir.mkdirs();
    }

    public synchronized Item add(byte[] jpeg, long takenAtMs) throws IOException {
        long t = takenAtMs;
        while (new File(dir, "p_" + t + ".jpg").exists()) t++;
        File part = new File(dir, "p_" + t + ".jpg.part");
        try (OutputStream o = new FileOutputStream(part)) {
            o.write(jpeg);
        }
        File f = new File(dir, "p_" + t + ".jpg");
        if (!part.renameTo(f)) throw new IOException("can't store the photo in " + dir);
        return new Item(f, t);
    }

    public synchronized List<Item> pending() {
        List<Item> out = new ArrayList<>();
        File[] files = dir.listFiles();
        if (files != null) for (File f : files) {
            Matcher m = NAME.matcher(f.getName());
            if (m.matches()) out.add(new Item(f, Long.parseLong(m.group(1))));
        }
        Collections.sort(out, (a, b) -> Long.compare(a.takenAtMs, b.takenAtMs));
        return out;
    }

    public int count() {
        return pending().size();
    }

    synchronized void remove(Item it) {
        //noinspection ResultOfMethodCallIgnored
        it.file.delete();
    }

    /** A photo the laptop refused as malformed: keep it aside (the original is in the phone's gallery anyway). */
    synchronized void park(Item it) {
        //noinspection ResultOfMethodCallIgnored
        it.file.renameTo(new File(dir, it.file.getName() + ".refused"));
    }

    /**
     * Sends every waiting photo, oldest first, and stops at the first that can't be sent. Only one flush runs at a
     * time (others return NOTHING at once).
     */
    public Result flush(ApiClient api, String source, Listener listener) {
        if (!flushing.compareAndSet(false, true)) return Result.NOTHING;
        try {
            List<Item> items = pending();
            if (items.isEmpty()) return Result.NOTHING;
            for (Item it : items) {
                try {
                    Map<String, Object> photo = api.uploadPhoto(read(it.file), it.takenAtMs, source);
                    remove(it);
                    if (listener != null) listener.onSent(Json.str(photo, "id"), it.takenAtMs);
                } catch (ApiClient.HttpError e) {
                    lastError = e.getMessage();
                    if (e.code == 409) return Result.NO_SESSION;
                    if (e.code == 400 || e.code == 413 || e.code == 415) {
                        park(it);
                        continue;
                    }
                    return Result.ERROR;
                } catch (IOException e) {
                    lastError = "Laptop not reachable";
                    return Result.UNREACHABLE;
                }
            }
            lastError = "";
            return Result.ALL_SENT;
        } finally {
            flushing.set(false);
        }
    }

    private final java.util.concurrent.atomic.AtomicBoolean flushing = new java.util.concurrent.atomic.AtomicBoolean();

    public static byte[] read(File f) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            ByteArrayOutputStream out = new ByteArrayOutputStream((int) Math.max(1024, f.length()));
            byte[] buf = new byte[64 * 1024];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            return out.toByteArray();
        }
    }
}
