package dev.local.meetingslive;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.widget.Button;
import android.widget.TextView;

/** Colours and small view helpers. Follows the system's dark or light mode. */
final class Ui {
    final boolean dark;
    final int bg, surface, surface2, ink, muted, line, red, redInk, accent, ok, warn;

    Ui(Context c) {
        int mode = c.getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
        dark = mode != Configuration.UI_MODE_NIGHT_NO;
        if (dark) {
            bg = 0xff141418; surface = 0xff1f1f27; surface2 = 0xff2a2a35; ink = 0xffecebf2; muted = 0xffa3a2b3;
            line = 0xff34343f; red = 0xffe5484d; redInk = 0xffffffff; accent = 0xff9d92f3; ok = 0xff55c98a;
            warn = 0xfff0c060;
        } else {
            bg = 0xfff6f6f4; surface = 0xffffffff; surface2 = 0xffefeff3; ink = 0xff17161d; muted = 0xff5f6070;
            line = 0xffdcdce3; red = 0xffd92d20; redInk = 0xffffffff; accent = 0xff5a48d0; ok = 0xff1d7f47;
            warn = 0xff8a5a00;
        }
    }

    /** The app theme before setContentView, so dialogs and the WebView's prefers-color-scheme match. */
    static void applyTheme(Activity a) {
        int mode = a.getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
        boolean dark = mode != Configuration.UI_MODE_NIGHT_NO;
        a.setTheme(dark ? android.R.style.Theme_DeviceDefault_NoActionBar
            : android.R.style.Theme_DeviceDefault_Light_NoActionBar);
    }

    /**
     * Android 15+ draws apps edge to edge: pad the root so nothing sits under the status bar, the navigation bar or
     * the keyboard, and pick status bar icons that show on our background.
     */
    void fitSystemBars(Activity a, View root) {
        if (Build.VERSION.SDK_INT >= 30) {
            WindowInsetsController wic = a.getWindow().getInsetsController();
            if (wic != null) {
                int light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                    | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
                wic.setSystemBarsAppearance(dark ? 0 : light, light);
            }
        }
        if (Build.VERSION.SDK_INT >= 35) {
            root.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets i = insets.getInsets(WindowInsets.Type.systemBars()
                    | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                v.setPadding(i.left, i.top, i.right, i.bottom);
                return WindowInsets.CONSUMED;
            });
        } else {
            a.getWindow().setStatusBarColor(bg);
            a.getWindow().setNavigationBarColor(bg);
        }
    }

    AlertDialog.Builder dialog(Context c) {
        return new AlertDialog.Builder(c, dark ? android.R.style.Theme_DeviceDefault_Dialog_Alert
            : android.R.style.Theme_DeviceDefault_Light_Dialog_Alert);
    }

    static int dp(Context c, float v) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, c.getResources().getDisplayMetrics()));
    }

    static GradientDrawable rounded(int fill, int stroke, int radiusPx, int strokePx) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(fill);
        g.setCornerRadius(radiusPx);
        if (stroke != Color.TRANSPARENT && strokePx > 0) g.setStroke(strokePx, stroke);
        return g;
    }

    /** A big, calm button for one-handed use. */
    Button bigButton(Context c, String text) {
        Button b = new Button(c);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        b.setTextColor(ink);
        b.setGravity(Gravity.CENTER);
        b.setMinHeight(dp(c, 64));
        b.setStateListAnimator(null);
        b.setBackground(rounded(surface2, line, dp(c, 18), dp(c, 1)));
        return b;
    }

    void styleBig(Context c, Button b, int fill, int textColor) {
        b.setBackground(rounded(fill, fill == surface2 ? line : fill, dp(c, 18), dp(c, 1)));
        b.setTextColor(textColor);
    }

    TextView text(Context c, String s, float sp, int color) {
        TextView t = new TextView(c);
        t.setText(s);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        t.setTextColor(color);
        return t;
    }

    static String clock(long ms) {
        long s = Math.max(0, ms / 1000);
        long h = s / 3600, m = (s % 3600) / 60, sec = s % 60;
        return h > 0 ? String.format(java.util.Locale.US, "%d:%02d:%02d", h, m, sec)
            : String.format(java.util.Locale.US, "%d:%02d", m, sec);
    }
}
