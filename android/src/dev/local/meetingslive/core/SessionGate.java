package dev.local.meetingslive.core;

import java.io.IOException;
import java.util.Map;

/**
 * Decides whether the phone may stream into the laptop's session (GET /api/state):
 * <ul>
 * <li>a live session → stream (and remember its id);</li>
 * <li>the session we streamed into has ended, or another one replaced it → stop recording;</li>
 * <li>no session yet and {@code autoStart} → start one (Record was pressed while the laptop was away);</li>
 * <li>laptop not reachable, wrong token, other errors → wait and ask again later.</li>
 * </ul>
 */
public final class SessionGate implements AudioStreamer.Gate {
    private final ApiClient api;
    private final boolean autoStart;
    private volatile String sessionId;
    private volatile String sessionTitle;
    private volatile boolean sawLive;
    private volatile String note = "";

    public SessionGate(ApiClient api, boolean autoStart, String knownSessionId) {
        this.api = api;
        this.autoStart = autoStart;
        this.sessionId = knownSessionId;
    }

    @Override
    public synchronized AudioStreamer.Decision check() {
        try {
            Map<String, Object> session = Json.obj(api.getState(), "session");
            boolean live = session != null && Json.bool(session, "live");
            if (live) {
                String id = Json.str(session, "id");
                if (sessionId != null && id != null && !sessionId.equals(id) && sawLive) {
                    note = "The session on the laptop changed";
                    return AudioStreamer.Decision.STOP;
                }
                if (id != null) sessionId = id;
                sessionTitle = Json.str(session, "title");
                sawLive = true;
                note = "";
                return AudioStreamer.Decision.STREAM;
            }
            if (sawLive) {
                note = "Session ended on the laptop";
                return AudioStreamer.Decision.STOP;
            }
            if (autoStart) {
                Map<String, Object> s = api.startSession("lecture", null);
                if (s != null && Json.str(s, "id") != null) {
                    sessionId = Json.str(s, "id");
                    sessionTitle = Json.str(s, "title");
                    sawLive = true;
                    note = "";
                    return AudioStreamer.Decision.STREAM;
                }
            }
            note = "No session on the laptop";
            return AudioStreamer.Decision.WAIT;
        } catch (ApiClient.HttpError e) {
            note = e.code == 401 ? "Wrong token: check Settings" : "Laptop error: " + e.getMessage();
            return AudioStreamer.Decision.WAIT;
        } catch (IOException e) {
            note = "Laptop not reachable";
            return AudioStreamer.Decision.WAIT;
        }
    }

    @Override
    public String note() {
        return note;
    }

    public String sessionId() {
        return sessionId;
    }

    public String sessionTitle() {
        return sessionTitle;
    }

    /** True once we have seen our session live (so its disappearance means it ended). */
    public boolean sawLive() {
        return sawLive;
    }
}
