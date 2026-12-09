package dev.local.meetingslive;

import android.content.Context;
import android.content.SharedPreferences;

import java.util.ArrayList;
import java.util.List;

/** Where the laptop is (url, extra addresses) and its token, set by pairing or in Settings. */
final class Prefs {
    /** Over a USB cable, after `adb reverse tcp:8790 tcp:8790` (install.sh sets it up). */
    static final String USB = "http://127.0.0.1:8790";

    private Prefs() {}

    static SharedPreferences sp(Context c) {
        return c.getApplicationContext().getSharedPreferences("meetingslive", Context.MODE_PRIVATE);
    }

    static String url(Context c) {
        return sp(c).getString("url", "");
    }

    static String token(Context c) {
        return sp(c).getString("token", "");
    }

    /** Other addresses for the laptop, separated by commas (e.g. its Tailscale IP). */
    static String alts(Context c) {
        return sp(c).getString("alts", "");
    }

    static void save(Context c, String url, String token, String alts) {
        sp(c).edit()
            .putString("url", url == null ? "" : url.trim())
            .putString("token", token == null ? "" : token.trim())
            .putString("alts", alts == null ? "" : alts.trim())
            .apply();
    }

    static boolean paired(Context c) {
        return !url(c).isEmpty() && !token(c).isEmpty();
    }

    /** The addresses to try, in order: the paired one, the extra ones, then USB. */
    static List<String> candidates(Context c) {
        List<String> out = new ArrayList<>();
        add(out, url(c));
        for (String a : alts(c).split("[,\\s]+")) add(out, a);
        add(out, USB);
        return out;
    }

    private static void add(List<String> out, String u) {
        if (u == null) return;
        String t = u.trim();
        if (!t.isEmpty() && !out.contains(t)) out.add(t);
    }
}
