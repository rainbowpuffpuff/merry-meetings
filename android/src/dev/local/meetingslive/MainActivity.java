package dev.local.meetingslive;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.ContentValues;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import dev.local.meetingslive.core.ApiClient;
import dev.local.meetingslive.core.Json;
import dev.local.meetingslive.core.Outbox;

/**
 * The live page from the laptop (WebView, /?view=phone) above a native bar: Record/Stop, Photo, Explain. A strip
 * shows whether the phone records (elapsed time, input level) and whether the laptop is reachable.
 */
public class MainActivity extends Activity {
    private static final int REQ_PHOTO = 1;
    private static final int REQ_RECORD_PERMS = 2;
    private static final int REQ_PHOTO_PERMS = 3;
    private static final int MAX_SIDE = 2560;
    private static final int JPEG_QUALITY = 88;

    private Ui ui;
    private WebView web;
    private LinearLayout overlay;
    private TextView overlayTitle, overlayText;
    private Button overlayRetry;
    private View recDot;
    private TextView recText, statusText, outboxText;
    private LevelView level;
    private Button recBtn, photoBtn, explainBtn;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private boolean visible;
    private boolean pageLoaded;
    private boolean pageError;
    private String pollText = "";
    private long handledEndedAt;
    private Uri pendingPhotoUri;
    private int tick;

    // ------------------------------------------------------------------ lifecycle

    @Override
    protected void onCreate(Bundle state) {
        Ui.applyTheme(this);
        super.onCreate(state);
        ui = new Ui(this);
        Shared.init(this);
        if (state != null) {
            String u = state.getString("pendingPhoto");
            if (u != null) pendingPhotoUri = Uri.parse(u);
            handledEndedAt = state.getLong("handledEndedAt", 0);
        } else {
            handledEndedAt = RecorderService.STATUS.endedAt; // don't replay an old stop
        }
        pair(getIntent());
        buildUi();
        registerBack();
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (pendingPhotoUri != null) out.putString("pendingPhoto", pendingPhotoUri.toString());
        out.putLong("handledEndedAt", handledEndedAt);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        if (pair(intent)) connectPage();
    }

    @Override
    protected void onResume() {
        super.onResume();
        visible = true;
        Shared.reload(this); // Settings may have changed the address or token
        if (!pageLoaded) connectPage();
        handler.post(ticker);
        handler.post(poller);
        if (Shared.outbox.count() > 0) flushOutbox(false);
    }

    @Override
    protected void onPause() {
        super.onPause();
        visible = false;
        handler.removeCallbacks(ticker);
        handler.removeCallbacks(poller);
        handler.removeCallbacks(retryPhotos);
    }

    @Override
    protected void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        if (web != null) web.destroy();
        io.shutdown();
        super.onDestroy();
    }

    /**
     * Pairing: `adb shell am start ... --es url <base> --es token <token> [--es alt <other base>]`, or a link like
     * http://host:8790/?t=TOKEN as the intent's data. Returns true if something was saved.
     */
    private boolean pair(Intent intent) {
        if (intent == null) return false;
        String url = intent.getStringExtra("url");
        String token = intent.getStringExtra("token");
        String alt = intent.getStringExtra("alt");
        Uri data = intent.getData();
        if ((url == null || token == null) && data != null && data.isHierarchical()) {
            if ("meetingslive".equals(data.getScheme())) {   // meetingslive://pair?url=...&t=...&alt=...
                url = data.getQueryParameter("url");
                token = data.getQueryParameter("t");
                if (alt == null) alt = data.getQueryParameter("alt");
            } else if (data.getQueryParameter("t") != null) {
                url = data.getScheme() + "://" + data.getAuthority();
                token = data.getQueryParameter("t");
            }
            intent.setData(null);   // pair once, not again on every recreate
        }
        if (url == null || token == null || url.trim().isEmpty() || token.trim().isEmpty()) return false;
        Prefs.save(this, url, token, alt != null ? alt : Prefs.alts(this));
        Shared.reload(this);
        pageLoaded = false;
        toast("Paired with " + url.trim());
        intent.removeExtra("url");
        intent.removeExtra("token");
        return true;
    }

    // ------------------------------------------------------------------ layout

    private void buildUi() {
        int d4 = Ui.dp(this, 4), d8 = Ui.dp(this, 8), d10 = Ui.dp(this, 10), d12 = Ui.dp(this, 12),
            d16 = Ui.dp(this, 16);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(ui.bg);

        // The live page, with a message card over it when it can't be shown.
        FrameLayout content = new FrameLayout(this);
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        web.setBackgroundColor(ui.bg);
        web.setWebViewClient(new Client());
        web.addJavascriptInterface(new Bridge(), "MeetingsLiveApp");
        content.addView(web, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT));
        content.addView(buildOverlay(), new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.MATCH_PARENT));
        root.addView(content, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        View divider = new View(this);
        divider.setBackgroundColor(ui.line);
        root.addView(divider, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, Ui.dp(this, 1) / 2)));

        // Status strip: recording dot, elapsed time, level meter, settings; then the laptop's status.
        LinearLayout strip = new LinearLayout(this);
        strip.setOrientation(LinearLayout.VERTICAL);
        strip.setBackgroundColor(ui.surface);
        strip.setPadding(d16, d8, d8, d4);

        LinearLayout row1 = new LinearLayout(this);
        row1.setOrientation(LinearLayout.HORIZONTAL);
        row1.setGravity(Gravity.CENTER_VERTICAL);
        recDot = new View(this);
        GradientDrawable dot = new GradientDrawable();
        dot.setShape(GradientDrawable.OVAL);
        dot.setColor(ui.muted);
        recDot.setBackground(dot);
        row1.addView(recDot, new LinearLayout.LayoutParams(Ui.dp(this, 12), Ui.dp(this, 12)));
        recText = ui.text(this, "Not recording", 16, ui.ink);
        recText.setTypeface(Typeface.DEFAULT_BOLD);
        recText.setFontFeatureSettings("tnum");
        LinearLayout.LayoutParams rtp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT);
        rtp.setMarginStart(d8);
        row1.addView(recText, rtp);
        level = new LevelView(this, ui.surface2, ui.ok, ui.red);
        LinearLayout.LayoutParams lvp = new LinearLayout.LayoutParams(0, Ui.dp(this, 8), 1f);
        lvp.setMarginStart(d12);
        lvp.setMarginEnd(d8);
        row1.addView(level, lvp);
        ImageButton settings = new ImageButton(this);
        settings.setImageResource(android.R.drawable.ic_menu_preferences);
        settings.setColorFilter(ui.muted);
        settings.setBackgroundColor(Color.TRANSPARENT);
        settings.setContentDescription("Settings");
        settings.setOnClickListener(v -> startActivity(new Intent(this, SettingsActivity.class)));
        row1.addView(settings, new LinearLayout.LayoutParams(Ui.dp(this, 48), Ui.dp(this, 48)));
        strip.addView(row1);

        LinearLayout row2 = new LinearLayout(this);
        row2.setOrientation(LinearLayout.HORIZONTAL);
        row2.setGravity(Gravity.CENTER_VERTICAL);
        row2.setPadding(0, 0, d8, d4);
        statusText = ui.text(this, "", 13, ui.muted);
        statusText.setMaxLines(2);
        statusText.setEllipsize(TextUtils.TruncateAt.END);
        statusText.setOnLongClickListener(v -> {
            pageLoaded = false;
            connectPage();
            toast("Reloading the live page");
            return true;
        });
        row2.addView(statusText, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        outboxText = ui.text(this, "", 13, ui.warn);
        LinearLayout.LayoutParams obp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT);
        obp.setMarginStart(d8);
        row2.addView(outboxText, obp);
        strip.addView(row2);
        root.addView(strip);

        // The three big buttons.
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setBackgroundColor(ui.surface);
        bar.setPadding(d12, d4, d12, d12);
        recBtn = ui.bigButton(this, "Record");
        photoBtn = ui.bigButton(this, "Photo");
        explainBtn = ui.bigButton(this, "Explain");
        recBtn.setOnClickListener(v -> onRecord());
        photoBtn.setOnClickListener(v -> onPhoto());
        explainBtn.setOnClickListener(v -> onExplain());
        explainBtn.setOnLongClickListener(v -> {
            onAsk();
            return true;
        });
        Button[] bs = {recBtn, photoBtn, explainBtn};
        for (int k = 0; k < bs.length; k++) {
            LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, Ui.dp(this, 64), 1f);
            if (k > 0) p.setMarginStart(d10);
            bar.addView(bs[k], p);
        }
        root.addView(bar);

        setContentView(root);
        ui.fitSystemBars(this, root);
        renderRecording();
    }

    private View buildOverlay() {
        int d16 = Ui.dp(this, 16), d24 = Ui.dp(this, 24);
        overlay = new LinearLayout(this);
        overlay.setOrientation(LinearLayout.VERTICAL);
        overlay.setGravity(Gravity.CENTER);
        overlay.setBackgroundColor(ui.bg);
        overlay.setPadding(d24, d24, d24, d24);
        overlay.setClickable(true);

        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(d24, d24, d24, d16);
        card.setBackground(Ui.rounded(ui.surface, ui.line, Ui.dp(this, 16), Ui.dp(this, 1)));
        overlayTitle = ui.text(this, "", 20, ui.ink);
        overlayTitle.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(overlayTitle);
        overlayText = ui.text(this, "", 15, ui.muted);
        overlayText.setLineSpacing(0, 1.2f);
        overlayText.setTextIsSelectable(true);
        LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT);
        tp.topMargin = Ui.dp(this, 10);
        card.addView(overlayText, tp);

        LinearLayout buttons = new LinearLayout(this);
        buttons.setOrientation(LinearLayout.HORIZONTAL);
        buttons.setGravity(Gravity.END);
        overlayRetry = new Button(this);
        overlayRetry.setText("Retry");
        overlayRetry.setAllCaps(false);
        overlayRetry.setOnClickListener(v -> {
            pageLoaded = false;
            connectPage();
        });
        Button settings = new Button(this);
        settings.setText("Settings");
        settings.setAllCaps(false);
        settings.setOnClickListener(v -> startActivity(new Intent(this, SettingsActivity.class)));
        buttons.addView(settings);
        buttons.addView(overlayRetry);
        LinearLayout.LayoutParams bp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT);
        bp.topMargin = d16;
        card.addView(buttons, bp);
        overlay.addView(card, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT));
        overlay.setVisibility(View.GONE);
        return overlay;
    }

    private void showOverlay(String title, String text, boolean retry) {
        overlayTitle.setText(title);
        overlayText.setText(text);
        overlayRetry.setVisibility(retry ? View.VISIBLE : View.GONE);
        overlay.setVisibility(View.VISIBLE);
    }

    private void hideOverlay() {
        overlay.setVisibility(View.GONE);
    }

    // ------------------------------------------------------------------ the live page

    private void connectPage() {
        if (!Prefs.paired(this)) {
            showOverlay("Not paired yet",
                "On the laptop, with this phone plugged in (USB debugging on), run:\n\n    meetings-live phone\n\n"
                    + "Or type the laptop's address and token in Settings.", false);
            return;
        }
        showOverlay("Connecting…", "Looking for the laptop at " + Prefs.url(this), false);
        io.execute(() -> {
            String base = Shared.api.resolve();
            int code = base == null ? -1 : ApiClient.probe(base, Shared.api.token(), 3000);
            List<String> tried = Shared.api.candidates();
            runOnUiThread(() -> {
                if (isFinishing()) return;
                if (base == null) {
                    showOverlay("Laptop not reachable",
                        "Is Meetings Live running on the laptop, and Tailscale on, on both? Over USB, run "
                            + "meetings-live phone again.\n\nTried: " + TextUtils.join(", ", tried), true);
                    return;
                }
                if (code == 401) {
                    showOverlay("Wrong token", "The laptop refused this phone's token. Pair again with "
                        + "meetings-live phone, or fix it in Settings.", true);
                    return;
                }
                pageError = false;
                web.loadUrl(base + "/?view=phone&t=" + Uri.encode(Shared.api.token()));
            });
        });
    }

    private final class Client extends WebViewClient {
        @Override
        public void onPageFinished(WebView view, String url) {
            if (url == null || url.startsWith("data:") || url.equals("about:blank")) return;
            if (!pageError) {
                pageLoaded = true;
                hideOverlay();
            }
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest req, WebResourceError err) {
            if (!req.isForMainFrame()) return;
            pageError = true;
            pageLoaded = false;
            showOverlay("Laptop not reachable", "The live page didn't load (" + err.getDescription()
                + "). Is Meetings Live running on the laptop?", true);
        }

        @Override
        public void onReceivedHttpError(WebView view, WebResourceRequest req, WebResourceResponse resp) {
            if (!req.isForMainFrame()) return;
            pageError = true;
            pageLoaded = false;
            int code = resp.getStatusCode();
            if (code == 401) showOverlay("Wrong token", "The laptop refused this phone's token. Pair again "
                + "with meetings-live phone, or fix it in Settings.", true);
            else showOverlay("The laptop answered " + code, "The live page isn't available right now.", true);
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
            Uri u = req.getUrl();
            String base = Shared.api.base();
            Uri b = base == null ? null : Uri.parse(base);
            if (b != null && TextUtils.equals(u.getHost(), b.getHost()) && u.getPort() == b.getPort()) return false;
            try { // papers, DOIs: the phone's browser
                startActivity(new Intent(Intent.ACTION_VIEW, u));
            } catch (ActivityNotFoundException ignored) {
                // nothing to open it with
            }
            return true;
        }
    }

    /** window.MeetingsLiveApp in the live page, so the page can offer the same actions. */
    private final class Bridge {
        @JavascriptInterface
        public void takePhoto() {
            runOnUiThread(MainActivity.this::onPhoto);
        }

        @JavascriptInterface
        public void explain() {
            runOnUiThread(MainActivity.this::onExplain);
        }

        @JavascriptInterface
        public void toggleRecord() {
            runOnUiThread(MainActivity.this::onRecord);
        }

        @JavascriptInterface
        public boolean isRecording() {
            return RecorderService.STATUS.recording;
        }
    }

    // ------------------------------------------------------------------ status: ticker (250 ms) and poller (4 s)

    private final Runnable ticker = new Runnable() {
        @Override
        public void run() {
            tick++;
            renderRecording();
            if (tick % 8 == 0) renderOutbox();
            RecorderService.Status s = RecorderService.STATUS;
            if (!s.recording && s.endedAt != 0 && s.endedAt != handledEndedAt) {
                handledEndedAt = s.endedAt;
                afterStop();
            }
            if (visible) handler.postDelayed(this, 250);
        }
    };

    private final Runnable poller = new Runnable() {
        @Override
        public void run() {
            if (!visible) return;
            if (Prefs.paired(MainActivity.this)) io.execute(MainActivity.this::poll);
            handler.postDelayed(this, 4000);
        }
    };

    private void poll() {
        String text;
        boolean reachable = true;
        try {
            Map<String, Object> st = Shared.api.getState();
            Map<String, Object> session = Json.obj(st, "session");
            if (session != null && Json.bool(session, "live")) {
                Shared.noteSession(Json.str(session, "id"), Json.str(session, "title"));
                String title = Json.str(session, "title");
                text = "Laptop: session running" + (title != null && !title.isEmpty() ? " · " + title : "");
            } else {
                text = "Laptop: no session. Record or Photo starts one.";
            }
            Map<String, Object> agent = Json.obj(st, "agent");
            String note = Json.str(agent, "note");
            if (note != null && !note.isEmpty()) text += "\nAgent: " + note;
        } catch (ApiClient.HttpError e) {
            text = e.code == 401 ? "Wrong token: open Settings" : "Laptop error: " + e.getMessage();
        } catch (IOException e) {
            text = "Laptop not reachable";
            reachable = false;
        }
        final String t = text;
        final boolean ok = reachable;
        runOnUiThread(() -> {
            pollText = t;
            if (ok && !pageLoaded && overlay.getVisibility() == View.VISIBLE && overlayRetry.getVisibility() == View.VISIBLE) {
                connectPage(); // the laptop came back: show the page
            }
            renderRecording();
        });
    }

    private Boolean styledRecording; // the Record button's last look, so it is restyled only on a change

    private void renderRecording() {
        RecorderService.Status s = RecorderService.STATUS;
        GradientDrawable dot = (GradientDrawable) recDot.getBackground();
        boolean restyle = styledRecording == null || styledRecording != s.recording;
        styledRecording = s.recording;
        if (s.recording) {
            long ms = System.currentTimeMillis() - s.startEpochMs;
            recText.setText(Ui.clock(ms));
            recText.setTextColor(ui.ink);
            dot.setColor(ui.red);
            recDot.setAlpha((ms / 500) % 2 == 0 ? 1f : 0.35f);
            level.setLevel(s.level);
            String note = s.note == null ? "" : s.note;
            statusText.setText(s.streaming ? "Phone audio → laptop" + titleSuffix()
                : (note.isEmpty() ? "Recording on the phone" : note + " · saving on the phone"));
            statusText.setTextColor(s.streaming ? ui.muted : ui.warn);
            if (restyle) {
                recBtn.setText("Stop");
                ui.styleBig(this, recBtn, ui.red, ui.redInk);
            }
        } else {
            recText.setText("Not recording");
            recText.setTextColor(ui.muted);
            dot.setColor(ui.muted);
            recDot.setAlpha(1f);
            level.setLevel(0);
            statusText.setText(pollText);
            statusText.setTextColor(pollText.startsWith("Laptop not") || pollText.startsWith("Wrong") ? ui.warn : ui.muted);
            if (restyle && recBtn.isEnabled()) {
                recBtn.setText("Record");
                ui.styleBig(this, recBtn, ui.surface2, ui.ink);
            }
        }
    }

    private String titleSuffix() {
        String t = Shared.sessionTitle;
        return t == null || t.isEmpty() ? "" : " · " + t;
    }

    private void renderOutbox() {
        io.execute(() -> {
            int n = Shared.outbox.count();
            runOnUiThread(() -> outboxText.setText(n == 0 ? "" : n == 1 ? "1 photo waiting" : n + " photos waiting"));
        });
    }

    // ------------------------------------------------------------------ Record / Stop

    private void onRecord() {
        if (RecorderService.STATUS.recording) {
            startService(new Intent(this, RecorderService.class).setAction(RecorderService.ACTION_STOP));
            return;
        }
        if (!Prefs.paired(this)) {
            toast("Pair with the laptop first (Settings)");
            return;
        }
        List<String> need = new ArrayList<>();
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            need.add(Manifest.permission.RECORD_AUDIO);
        }
        if (Build.VERSION.SDK_INT >= 33
            && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            need.add(Manifest.permission.POST_NOTIFICATIONS);
        }
        if (!need.isEmpty()) {
            requestPermissions(need.toArray(new String[0]), REQ_RECORD_PERMS);
            return;
        }
        startRecordingFlow();
    }

    /** Make sure a session runs on the laptop (start one if not), then start recording. */
    private void startRecordingFlow() {
        recBtn.setEnabled(false);
        recBtn.setText("Starting…");
        io.execute(() -> {
            String error = null;
            boolean reachable = true;
            String sessionId = null;
            try {
                Map<String, Object> session = Json.obj(Shared.api.getState(), "session");
                if (session == null || !Json.bool(session, "live")) session = Shared.api.startSession("lecture", null);
                sessionId = Json.str(session, "id");
                Shared.noteSession(sessionId, Json.str(session, "title"));
            } catch (ApiClient.HttpError e) {
                error = e.code == 401 ? "The laptop refused the token. Fix it in Settings." : "The laptop said: " + e.getMessage();
            } catch (IOException e) {
                reachable = false;
            }
            final String err = error, sid = sessionId;
            final boolean ok = reachable;
            runOnUiThread(() -> {
                recBtn.setEnabled(true);
                styledRecording = null; // undo "Starting…"
                renderRecording();
                if (err != null) {
                    ui.dialog(this).setTitle("Can't start").setMessage(err).setPositiveButton("OK", null).show();
                    return;
                }
                if (!ok) {
                    ui.dialog(this).setTitle("Laptop not reachable")
                        .setMessage("Record on the phone anyway? It keeps a full copy, starts a session and streams "
                            + "as soon as the laptop is back.")
                        .setPositiveButton("Record anyway", (dl, w) -> launchRecorder(null))
                        .setNegativeButton("Cancel", null).show();
                    return;
                }
                launchRecorder(sid);
            });
        });
    }

    private void launchRecorder(String sessionId) {
        Intent i = new Intent(this, RecorderService.class).setAction(RecorderService.ACTION_START);
        if (sessionId != null) i.putExtra(RecorderService.EXTRA_SESSION, sessionId);
        try {
            if (Build.VERSION.SDK_INT >= 26) startForegroundService(i);
            else startService(i);
        } catch (RuntimeException e) {
            ui.dialog(this).setTitle("Can't record").setMessage(String.valueOf(e.getMessage()))
                .setPositiveButton("OK", null).show();
        }
        handler.postDelayed(this::renderRecording, 300);
    }

    /** After the phone stopped: offer the full copy if the laptop missed audio, then ask about the session. */
    private void afterStop() {
        RecorderService.Status s = RecorderService.STATUS;
        renderRecording();
        final String why = s.endNote;
        final boolean ended = s.sessionEnded;
        final File wav = s.wavFile;
        final double missed = s.gapSeconds;
        Runnable askEnd = ended ? () -> toast(why != null ? why : "Session ended")
            : this::askEndSession;
        if (why != null && why.startsWith("Microphone")) {
            ui.dialog(this).setTitle("Recording stopped").setMessage(why).setPositiveButton("OK", null).show();
        }
        if (wav != null && wav.exists() && (missed >= 1.0 || !s.everStreamed)) {
            String msg = (!s.everStreamed ? "The laptop got none of the phone's audio."
                : String.format(Locale.US, "The laptop missed about %s of the phone's audio.", Ui.clock((long) (missed * 1000))))
                + String.format(Locale.US, " Send the phone's full copy (%.0f MB) now?", wav.length() / 1e6);
            ui.dialog(this).setTitle("Phone stopped recording").setMessage(msg)
                .setPositiveButton("Send copy", (d, w) -> sendBackup(wav, Shared.startOf(wav), askEnd))
                .setNegativeButton("Not now", (d, w) -> askEnd.run())
                .setCancelable(false).show();
        } else {
            askEnd.run();
        }
    }

    private void askEndSession() {
        io.execute(() -> {
            boolean live = false;
            try {
                Map<String, Object> session = Json.obj(Shared.api.getState(), "session");
                live = session != null && Json.bool(session, "live");
            } catch (IOException ignored) {
                // laptop away: nothing to end
            }
            if (!live) return;
            runOnUiThread(() -> ui.dialog(this).setTitle("End the session on the laptop too?")
                .setMessage("The laptop is still recording and transcribing.")
                .setPositiveButton("End session", (d, w) -> io.execute(() -> {
                    try {
                        Shared.api.stopSession();
                        runOnUiThread(() -> toast("Session ended"));
                    } catch (IOException e) {
                        runOnUiThread(() -> toast("Couldn't end it: " + e.getMessage()));
                    }
                }))
                .setNegativeButton("Keep running", null).show());
        });
    }

    /** Sends a WAV copy with POST /api/audio/phone-backup, with progress in a small dialog. */
    void sendBackup(File wav, long startMs, Runnable then) {
        TextView t = ui.text(this, "Sending…", 16, ui.ink);
        int p = Ui.dp(this, 24);
        t.setPadding(p, p, p, p);
        AlertDialog dlg = ui.dialog(this).setTitle("Sending the phone's copy").setView(t).setCancelable(false).show();
        final long[] lastUi = {0};
        io.execute(() -> {
            String result;
            try {
                String file = Shared.api.uploadBackup(wav, startMs, (sent, total) -> {
                    long now = System.currentTimeMillis();
                    if (now - lastUi[0] < 300) return;
                    lastUi[0] = now;
                    runOnUiThread(() -> t.setText(String.format(Locale.US, "%.0f of %.0f MB", sent / 1e6, total / 1e6)));
                });
                result = "Sent. The laptop keeps it as " + file + ".";
            } catch (ApiClient.HttpError e) {
                result = "no-session".equals(e.error) ? "The laptop has no session to add it to. The copy stays on the phone (Settings → Send last recording)."
                    : "The laptop refused it: " + e.getMessage();
            } catch (IOException e) {
                result = "Laptop not reachable. The copy stays on the phone (Settings → Send last recording).";
            }
            final String r = result;
            runOnUiThread(() -> {
                dlg.dismiss();
                ui.dialog(this).setTitle("Phone copy").setMessage(r)
                    .setPositiveButton("OK", (d, w) -> {
                        if (then != null) then.run();
                    }).setCancelable(false).show();
            });
        });
    }

    // ------------------------------------------------------------------ Photo

    private void onPhoto() {
        if (!Prefs.paired(this)) {
            toast("Pair with the laptop first (Settings)");
            return;
        }
        if (Build.VERSION.SDK_INT < 29
            && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.WRITE_EXTERNAL_STORAGE}, REQ_PHOTO_PERMS);
            return;
        }
        ContentValues v = new ContentValues();
        String name = "ML_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date()) + ".jpg";
        v.put(MediaStore.Images.Media.DISPLAY_NAME, name);
        v.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        if (Build.VERSION.SDK_INT >= 29) v.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MeetingsLive");
        Uri uri;
        try {
            uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v);
        } catch (RuntimeException e) {
            uri = null;
        }
        if (uri == null) {
            toast("Can't create the photo file");
            return;
        }
        pendingPhotoUri = uri;
        Intent cam = new Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            .putExtra(MediaStore.EXTRA_OUTPUT, uri)
            .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            startActivityForResult(cam, REQ_PHOTO);
        } catch (ActivityNotFoundException e) {
            discard(uri);
            pendingPhotoUri = null;
            toast("No camera app found");
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_PHOTO) return;
        final long takenAt = System.currentTimeMillis(); // when the shutter returned (CONTRACT)
        final Uri uri = pendingPhotoUri;
        pendingPhotoUri = null;
        if (uri == null) return;
        if (resultCode != RESULT_OK) {
            discard(uri);
            return;
        }
        photoBtn.setEnabled(false);
        photoBtn.setText("Sending…");
        io.execute(() -> {
            try {
                byte[] jpeg = PhotoProcessor.prepare(getContentResolver(), uri, MAX_SIDE, JPEG_QUALITY);
                Shared.outbox.add(jpeg, takenAt);
            } catch (IOException | RuntimeException e) {
                runOnUiThread(() -> {
                    resetPhotoButton();
                    toast("Couldn't read the photo: " + e.getMessage());
                });
                return;
            }
            flushNow(true);
        });
    }

    private void discard(Uri uri) {
        try {
            getContentResolver().delete(uri, null, null);
        } catch (RuntimeException ignored) {
            // the camera may not have created it
        }
    }

    private void resetPhotoButton() {
        photoBtn.setEnabled(true);
        photoBtn.setText("Photo");
    }

    private void flushOutbox(boolean userAsked) {
        io.execute(() -> flushNow(userAsked));
    }

    /** On the io thread: send waiting photos and tell the user what happened. */
    private void flushNow(boolean userAsked) {
        final int[] sent = {0};
        Outbox.Result r = Shared.outbox.flush(Shared.api, "phone", (id, takenAt) -> {
            sent[0]++;
            Shared.lastPhotoId = id;
            if (Shared.explainWhenSent && id != null) {
                Shared.explainWhenSent = false;
                try {
                    Shared.api.explainPhoto(id);
                    runOnUiThread(() -> toast("Photo sent. The agent is explaining it."));
                } catch (IOException e) {
                    runOnUiThread(() -> toast("Photo sent, but Explain failed: " + e.getMessage()));
                }
            }
        });
        String err = Shared.outbox.lastError;
        runOnUiThread(() -> {
            resetPhotoButton();
            renderOutbox();
            switch (r) {
                case ALL_SENT:
                    if (userAsked) toast(sent[0] == 1 ? "Photo sent" : sent[0] + " photos sent");
                    break;
                case NO_SESSION:
                    ui.dialog(this).setTitle("No session on the laptop")
                        .setMessage("No session is running, so the photo can't be added. Start one and send it?")
                        .setPositiveButton("Start session", (d, w) -> io.execute(() -> {
                            try {
                                Map<String, Object> s = Shared.api.startSession("lecture", null);
                                Shared.noteSession(Json.str(s, "id"), Json.str(s, "title"));
                                flushNow(true);
                            } catch (IOException e) {
                                runOnUiThread(() -> toast("Couldn't start a session: " + e.getMessage()));
                            }
                        }))
                        .setNegativeButton("Keep it waiting", null).show();
                    break;
                case UNREACHABLE:
                    if (userAsked) toast("Laptop not reachable. The photo waits and is sent when it's back.");
                    scheduleRetry();
                    break;
                case ERROR:
                    if (userAsked) toast("Couldn't send the photo: " + err);
                    scheduleRetry();
                    break;
                default:
                    break;
            }
        });
    }

    private final Runnable retryPhotos = () -> {
        if (visible && Shared.outbox.count() > 0) flushOutbox(false);
    };

    private void scheduleRetry() {
        handler.removeCallbacks(retryPhotos);
        if (visible) handler.postDelayed(retryPhotos, 15000);
    }

    // ------------------------------------------------------------------ Explain

    /** Explain the latest photo (one button); before any photo: analyse the last minutes now. */
    private void onExplain() {
        final String id = Shared.lastPhotoId;
        io.execute(() -> {
            String msg;
            try {
                if (Shared.outbox.count() > 0) {
                    Shared.explainWhenSent = true;
                    runOnUiThread(() -> toast("The photo is still on its way; it's explained once it arrives."));
                    flushNow(false);
                    return;
                }
                if (id != null) {
                    try {
                        Shared.api.explainPhoto(id);
                        msg = "Asked the agent to explain the photo";
                    } catch (ApiClient.HttpError e) {
                        if (e.code != 404) throw e;
                        Shared.lastPhotoId = null; // from an older session
                        Shared.api.ask(null);
                        msg = "Asked the agent about the last minutes";
                    }
                } else {
                    Shared.api.ask(null);
                    msg = "No photo yet: asked the agent about the last minutes";
                }
            } catch (ApiClient.HttpError e) {
                msg = e.code == 409 ? "No session on the laptop" : "The laptop said: " + e.getMessage();
            } catch (IOException e) {
                msg = "Laptop not reachable";
            }
            final String m = msg;
            runOnUiThread(() -> toast(m));
        });
    }

    /** Long-press Explain: ask the agent about the last minutes, whatever the photos. */
    private void onAsk() {
        io.execute(() -> {
            String msg;
            try {
                Shared.api.ask(null);
                msg = "Asked the agent about the last minutes";
            } catch (ApiClient.HttpError e) {
                msg = e.code == 409 ? "No session on the laptop" : "The laptop said: " + e.getMessage();
            } catch (IOException e) {
                msg = "Laptop not reachable";
            }
            final String m = msg;
            runOnUiThread(() -> toast(m));
        });
    }

    // ------------------------------------------------------------------ permissions, back, toasts

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(requestCode, permissions, results);
        if (requestCode == REQ_RECORD_PERMS) {
            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                startRecordingFlow(); // the notification permission is optional
            } else {
                ui.dialog(this).setTitle("Microphone needed")
                    .setMessage("Meetings Live records the room with the phone's microphone. Allow it in "
                        + "Android Settings → Apps → Meetings Live → Permissions.")
                    .setPositiveButton("OK", null).show();
            }
        } else if (requestCode == REQ_PHOTO_PERMS) {
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) onPhoto();
            else toast("Storage permission is needed to keep the photo");
        }
    }

    private void registerBack() {
        if (Build.VERSION.SDK_INT >= 33) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::handleBack);
        }
    }

    private void handleBack() {
        if (web != null && web.canGoBack()) web.goBack();
        else moveTaskToBack(true); // keep the page and its connection
    }

    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {
        handleBack(); // Android 12 and older
    }

    private void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_SHORT).show();
    }
}
