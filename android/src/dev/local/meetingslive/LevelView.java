package dev.local.meetingslive;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;

/** A thin horizontal input-level meter (0–1, drawn on a square-root scale so speech fills a useful part). */
final class LevelView extends View {
    private final Paint track = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF r = new RectF();
    private float level;
    private final int fillColor, hotColor;

    LevelView(Context c, int trackColor, int fillColor, int hotColor) {
        super(c);
        track.setColor(trackColor);
        this.fillColor = fillColor;
        this.hotColor = hotColor;
        setContentDescription("Input level");
    }

    void setLevel(float v) {
        float n = Math.max(0f, Math.min(1f, v));
        if (Math.abs(n - level) > 0.005f) {
            level = n;
            invalidate();
        }
    }

    @Override
    protected void onDraw(Canvas canvas) {
        float h = getHeight(), w = getWidth(), rad = h / 2f;
        r.set(0, 0, w, h);
        canvas.drawRoundRect(r, rad, rad, track);
        float shown = (float) Math.sqrt(level);
        if (shown <= 0.01f) return;
        fill.setColor(level > 0.95f ? hotColor : fillColor);
        r.set(0, 0, Math.max(h, w * shown), h);
        canvas.drawRoundRect(r, rad, rad, fill);
    }
}
