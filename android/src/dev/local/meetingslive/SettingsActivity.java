package dev.local.meetingslive;

import android.app.Activity;
import android.app.AlertDialog;
import android.graphics.Typeface;
import android.os.Bundle;
import android.text.InputType;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import dev.local.meetingslive.core.ApiClient;
import dev.local.meetingslive.core.Json;

/** Where the laptop is and its token (normally set by `meetings-live phone`), a connection test, and the phone's copy. */
public class SettingsActivity extends Activity {
    private Ui ui;
    private EditText url, token, alts;
    private TextView result, info;
    private final ExecutorService io = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle state) {
        Ui.applyTheme(this);
        super.onCreate(state);
        ui = new Ui(this);
        int d8 = Ui.dp(this, 8), d16 = Ui.dp(this, 16), d20 = Ui.dp(this, 20);

        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(ui.bg);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(d20, d20, d20, d20);
        scroll.addView(col);

        TextView title = ui.text(this, "Meetings Live", 24, ui.ink);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        col.addView(title);
        col.addView(ui.text(this, "Normally `meetings-live phone` on the laptop fills these in over USB.", 14, ui.muted));

        url = field(col, "Laptop address", Prefs.url(this), "http://your-laptop.your-tailnet.ts.net:8790",
            InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        token = field(col, "Token (from ~/.config/meetings-live/token on the laptop)", Prefs.token(this), "",
            InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        alts = field(col, "Other addresses, comma-separated (e.g. the Tailscale IP)", Prefs.alts(this),
            "http://100.x.y.z:8790", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        Button test = ui.bigButton(this, "Test");
        Button save = ui.bigButton(this, "Save");
        ui.styleBig(this, save, ui.accent, ui.dark ? 0xff17161d : 0xffffffff);
        test.setOnClickListener(v -> test());
        save.setOnClickListener(v -> {
            Prefs.save(this, url.getText().toString(), token.getText().toString(), alts.getText().toString());
            Shared.reload(this);
            result.setText("Saved.");
            test();
        });
        LinearLayout.LayoutParams p1 = new LinearLayout.LayoutParams(0, Ui.dp(this, 56), 1f);
        LinearLayout.LayoutParams p2 = new LinearLayout.LayoutParams(0, Ui.dp(this, 56), 1f);
        p2.setMarginStart(Ui.dp(this, 10));
        row.addView(test, p1);
        row.addView(save, p2);
        LinearLayout.LayoutParams rp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT);
        rp.topMargin = d16;
        col.addView(row, rp);

        result = ui.text(this, "", 15, ui.ink);
        result.setPadding(0, d16, 0, d8);
        result.setTextIsSelectable(true);
        col.addView(result);

        TextView h = ui.text(this, "The phone's recordings", 18, ui.ink);
        h.setTypeface(Typeface.DEFAULT_BOLD);
        h.setPadding(0, d16, 0, d8);
        col.addView(h);
        info = ui.text(this, "", 14, ui.muted);
        info.setTextIsSelectable(true);
        col.addView(info);
        Button send = ui.bigButton(this, "Send last recording to the laptop");
        send.setOnClickListener(v -> sendLatest());
        LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            Ui.dp(this, 56));
        sp.topMargin = d16;
        col.addView(send, sp);

        setContentView(scroll);
        ui.fitSystemBars(this, scroll);
        Shared.init(this);
        showInfo();
    }

    @Override
    protected void onDestroy() {
        io.shutdown();
        super.onDestroy();
    }

    private EditText field(LinearLayout col, String label, String value, String hint, int type) {
        TextView l = ui.text(this, label, 14, ui.muted);
        l.setPadding(0, Ui.dp(this, 16), 0, Ui.dp(this, 4));
        col.addView(l);
        EditText e = new EditText(this);
        e.setText(value);
        e.setHint(hint);
        e.setSingleLine(true);
        e.setInputType(type);
        e.setTextColor(ui.ink);
        e.setHintTextColor(ui.muted);
        col.addView(e, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT));
        return e;
    }

    /** Tries each address with these settings (without saving them). */
    private void test() {
        result.setText("Testing…");
        final List<String> bases = new ArrayList<>();
        bases.add(url.getText().toString());
        for (String a : alts.getText().toString().split("[,\\s]+")) bases.add(a);
        bases.add(Prefs.USB);
        final String tok = token.getText().toString().trim();
        io.execute(() -> {
            StringBuilder out = new StringBuilder();
            boolean any = false;
            for (String b : bases) {
                String n = ApiClient.normalize(b);
                if (n == null) continue;
                int code = ApiClient.probe(n, tok, 2500);
                String what = code == 200 ? "OK" : code == 401 ? "reachable, but the token is wrong"
                    : code < 0 ? "not reachable" : "answered " + code;
                out.append(n).append(": ").append(what).append('\n');
                if (code == 200 && !any) {
                    any = true;
                    try {
                        ApiClient c = new ApiClient(java.util.Collections.singletonList(n), tok);
                        Map<String, Object> st = c.getState();
                        Map<String, Object> s = Json.obj(st, "session");
                        out.append(s != null && Json.bool(s, "live")
                            ? "Session running: " + Json.str(s, "title") + "\n" : "No session running.\n");
                        Map<String, Object> agent = Json.obj(st, "agent");
                        if (agent != null) out.append("Agent: ").append(Json.bool(agent, "reachable")
                            ? "AurumLLM reachable" : "waiting (" + Json.str(agent, "note") + ")").append('\n');
                    } catch (Exception e) {
                        out.append("State: ").append(e.getMessage()).append('\n');
                    }
                }
            }
            if (!any) out.append("\nNo address answered with this token. Is Meetings Live running on the laptop, "
                + "and Tailscale on, on both?");
            final String r = out.toString().trim();
            runOnUiThread(() -> result.setText(r));
        });
    }

    private void showInfo() {
        File dir = Shared.recordingsDir(this);
        File last = Shared.latestRecording(this);
        int waiting = Shared.outbox.count();
        String s = "Saved in " + dir.getAbsolutePath()
            + (last == null ? "\nNo recordings yet." : String.format(Locale.US, "\nLast: %s (%.0f MB)",
            last.getName(), last.length() / 1e6))
            + (waiting == 0 ? "" : "\n" + waiting + (waiting == 1 ? " photo is" : " photos are") + " waiting to be sent.");
        info.setText(s);
    }

    private void sendLatest() {
        File last = Shared.latestRecording(this);
        if (last == null) {
            result.setText("No recordings on the phone yet.");
            return;
        }
        if (RecorderService.STATUS.recording && last.equals(RecorderService.STATUS.wavFile)) {
            result.setText("That recording is still running. Stop it first.");
            return;
        }
        TextView t = ui.text(this, "Sending…", 16, ui.ink);
        int p = Ui.dp(this, 24);
        t.setPadding(p, p, p, p);
        AlertDialog dlg = ui.dialog(this).setTitle("Sending " + last.getName()).setView(t).setCancelable(false).show();
        final long[] lastUi = {0};
        io.execute(() -> {
            String r;
            try {
                String file = Shared.api.uploadBackup(last, Shared.startOf(last), (sent, total) -> {
                    long now = System.currentTimeMillis();
                    if (now - lastUi[0] < 300) return;
                    lastUi[0] = now;
                    runOnUiThread(() -> t.setText(String.format(Locale.US, "%.0f of %.0f MB", sent / 1e6, total / 1e6)));
                });
                r = "Sent. The laptop keeps it as " + file + ".";
            } catch (ApiClient.HttpError e) {
                r = "no-session".equals(e.error) ? "The laptop has no session running to add it to."
                    : "The laptop refused it: " + e.getMessage();
            } catch (java.io.IOException e) {
                r = "Laptop not reachable.";
            }
            final String msg = r;
            runOnUiThread(() -> {
                dlg.dismiss();
                result.setText(msg);
                showInfo();
            });
        });
    }
}
