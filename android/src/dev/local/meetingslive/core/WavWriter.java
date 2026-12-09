package dev.local.meetingslive.core;

import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;

/**
 * Writes 16-bit mono PCM to a WAV file. The header's sizes are rewritten every few seconds, so the file stays
 * playable up to that point even if the app is killed mid-recording.
 */
public final class WavWriter implements Closeable {
    private final RandomAccessFile f;
    private final int rate;
    private long dataBytes;
    private long lastPatch = System.nanoTime();
    public volatile long patchEveryMs = 5000;

    public WavWriter(File file, int rate) throws IOException {
        this.rate = rate;
        File dir = file.getParentFile();
        if (dir != null) dir.mkdirs();
        f = new RandomAccessFile(file, "rw");
        f.setLength(0);
        f.write(header(rate, 0));
    }

    public synchronized void write(byte[] pcm, int off, int len) throws IOException {
        f.write(pcm, off, len);
        dataBytes += len;
        if (System.nanoTime() - lastPatch > patchEveryMs * 1_000_000L) patch();
    }

    public synchronized long dataBytes() {
        return dataBytes;
    }

    /** Seconds of audio written so far. */
    public synchronized double seconds() {
        return dataBytes / (2.0 * rate);
    }

    private void patch() throws IOException {
        long end = f.getFilePointer();
        f.seek(4);
        f.write(le32(36 + dataBytes));
        f.seek(40);
        f.write(le32(dataBytes));
        f.seek(end);
        lastPatch = System.nanoTime();
    }

    @Override
    public synchronized void close() throws IOException {
        try {
            patch();
        } finally {
            f.close();
        }
    }

    /** The 44-byte header of a 16-bit mono PCM WAV with dataLen bytes of samples. */
    public static byte[] header(int rate, long dataLen) {
        byte[] h = new byte[44];
        put(h, 0, "RIFF");
        System.arraycopy(le32(36 + dataLen), 0, h, 4, 4);
        put(h, 8, "WAVE");
        put(h, 12, "fmt ");
        System.arraycopy(le32(16), 0, h, 16, 4);     // fmt chunk size
        h[20] = 1;                                    // PCM
        h[22] = 1;                                    // mono
        System.arraycopy(le32(rate), 0, h, 24, 4);
        System.arraycopy(le32(rate * 2L), 0, h, 28, 4); // byte rate
        h[32] = 2;                                    // block align
        h[34] = 16;                                   // bits per sample
        put(h, 36, "data");
        System.arraycopy(le32(dataLen), 0, h, 40, 4);
        return h;
    }

    private static void put(byte[] h, int at, String s) {
        for (int k = 0; k < 4; k++) h[at + k] = (byte) s.charAt(k);
    }

    private static byte[] le32(long v) {
        // WAV sizes are 32-bit; past 4 GB (37 h at 16 kHz) they saturate.
        long x = Math.min(v, 0xFFFFFFFFL);
        return new byte[] {(byte) x, (byte) (x >>> 8), (byte) (x >>> 16), (byte) (x >>> 24)};
    }
}
