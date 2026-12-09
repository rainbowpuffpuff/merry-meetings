#!/usr/bin/env python3
"""A stand-in for the Meetings Live laptop service (CONTRACT.md), enough to test the Android app's network code.

It answers /api/state, /api/session/start|stop, chunked /api/audio/phone, /api/audio/phone-backup, /api/photo,
/api/photo/<id>/explain, /api/agent/ask and serves a tiny page at / for the WebView. Stdlib only.

Test hooks (no token needed):
  GET  /_log    everything it received (audio requests with X-Start-Ms and byte counts, photos, backups, asks)
  POST /_mode   {"drop_after": N}        close the next phone-audio connection after N bytes (once)
                {"stall": [N, seconds]}  stop reading the next phone-audio connection after N bytes (once)
                {"session": null}        end the session (an audio upload in progress gets 409 and is closed)
                {"reset": true}          forget everything

Usage: stub_server.py [--host 127.0.0.1] [--port 18790] [--token T] [--out DIR] [--small-rcvbuf]
"""
import argparse
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

LOCK = threading.Lock()
S = {}


def reset():
    with LOCK:
        S.clear()
        S.update(session=None, audio=[], photos=[], backups=[], asks=[], explains=[], drop_after=None, stall=None,
                 sessions_started=0)


reset()


def session_live():
    s = S["session"]
    return s is not None and s["live"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MeetingsLiveStub/0.1"

    def log_message(self, fmt, *args):  # quiet
        if os.environ.get("STUB_VERBOSE"):
            super().log_message(fmt, *args)

    # ------------------------------------------------------------------ helpers
    def reply(self, code, obj, close=False):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def token_ok(self):
        tok = self.server.token
        if not tok:
            return True
        q = parse_qs(urlparse(self.path).query)
        return self.headers.get("X-Token") == tok or q.get("t", [None])[0] == tok

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = b""
        while len(data) < n:
            chunk = self.rfile.read(n - len(data))
            if not chunk:
                break
            data += chunk
        return data

    def chunks(self):
        """Yields the pieces of a chunked request body."""
        while True:
            line = self.rfile.readline()
            if not line:
                raise ConnectionError("eof in chunk size")
            size = int(line.split(b";")[0].strip(), 16)
            if size == 0:
                while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                    pass
                return
            data = self.rfile.read(size)
            if len(data) < size:
                raise ConnectionError("eof in chunk")
            self.rfile.readline()
            yield data

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/_log":
            with LOCK:
                return self.reply(200, {k: v for k, v in S.items()})
        if not self.token_ok():
            return self.reply(401, {"error": "token", "detail": "wrong or missing token"})
        if path == "/api/state":
            with LOCK:
                st = {"server": {"version": "stub", "urls": [f"http://{self.server.server_address[0]}:{self.server.server_address[1]}"]},
                      "session": dict(S["session"], elapsed=time.time() - S["session"]["started_at"]) if S["session"] else None,
                      "sources": {"laptop": {"live": session_live(), "level": 0.1}, "phone": {"live": False, "level": 0.0, "last_seen": 0}},
                      "asr": {"source": "laptop", "ready": True, "lag_s": 0.5},
                      "agent": {"backend": "stub", "reachable": True, "busy": 0, "auto_photos": True,
                                "auto_questions": True, "note": ""}}
            return self.reply(200, st)
        if path == "/":
            q = parse_qs(urlparse(self.path).query)
            body = (f"<!doctype html><meta name=viewport content='width=device-width'><body style='font:16px system-ui;"
                    f"padding:20px'><h2>Stub live page</h2><p>view={q.get('view', ['-'])[0]}</p>"
                    f"<p>session: {json.dumps(S['session'])}</p><p>photos: {len(S['photos'])}, audio requests: "
                    f"{len(S['audio'])}</p><button onclick='MeetingsLiveApp.takePhoto()'>Photo via bridge</button>"
                    f"</body>").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return self.reply(404, {"error": "not-found", "detail": path})

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/_mode":
            mode = json.loads(self.read_body() or b"{}")
            with LOCK:
                if mode.get("reset"):
                    reset()
                if "drop_after" in mode:
                    S["drop_after"] = mode["drop_after"]
                if "stall" in mode:
                    S["stall"] = mode["stall"]
                if "session" in mode and mode["session"] is None and S["session"]:
                    S["session"]["live"] = False
            return self.reply(200, {"ok": True})
        if not self.token_ok():
            # don't read a streaming body we refuse
            return self.reply(401, {"error": "token", "detail": "wrong or missing token"}, close=True)
        if path == "/api/session/start":
            body = json.loads(self.read_body() or b"{}")
            with LOCK:
                if not session_live():
                    S["sessions_started"] += 1
                    t = time.time()
                    S["session"] = {"id": time.strftime("%Y-%m-%d-%H%M", time.localtime(t)) + f"-s{S['sessions_started']}",
                                    "folder": "/stub", "title": body.get("title") or "Stub lecture",
                                    "kind": body.get("kind", "lecture"), "started_at": t, "elapsed": 0.0, "live": True}
                return self.reply(200, {"session": S["session"]})
        if path == "/api/session/stop":
            self.read_body()
            with LOCK:
                if S["session"]:
                    S["session"]["live"] = False
                return self.reply(200, {"session": S["session"]})
        if path == "/api/audio/phone":
            return self.audio()
        if path == "/api/audio/phone-backup":
            data = self.read_body()
            start = self.headers.get("X-Start-Ms")
            with LOCK:
                n = len(S["backups"]) + 1
                S["backups"].append({"bytes": len(data), "start_ms": int(start) if start else None,
                                     "riff": data[:4] == b"RIFF", "content_type": self.headers.get("Content-Type")})
            if self.server.out:
                with open(os.path.join(self.server.out, f"phone-backup-{n}.wav"), "wb") as f:
                    f.write(data)
            if not start:
                return self.reply(400, {"error": "start", "detail": "X-Start-Ms missing"})
            return self.reply(200, {"file": f"phone-backup-{n}.wav"})
        if path == "/api/photo":
            data = self.read_body()
            with LOCK:
                if not session_live():
                    return self.reply(409, {"error": "no-session", "detail": "no session runs"})
                if (self.headers.get("Content-Type") or "").split(";")[0] != "image/jpeg":
                    return self.reply(415, {"error": "type", "detail": "image/jpeg expected"})
                taken = self.headers.get("X-Taken-At")
                pid = "p%03d" % (len(S["photos"]) + 1)
                photo = {"id": pid, "file": f"photos/{pid}.jpg", "url": f"/photos/stub/{pid}.jpg",
                         "t": 0.0, "taken_at": int(taken) / 1000 if taken else time.time(),
                         "source": self.headers.get("X-Source", "?"), "status": "new", "slide_text": "",
                         "explanation": "", "questions": [], "clarify": [], "refs": [], "error": "",
                         "bytes": len(data), "jpeg": data[:2] == b"\xff\xd8"}
                S["photos"].append(photo)
            if self.server.out:
                with open(os.path.join(self.server.out, f"{pid}.jpg"), "wb") as f:
                    f.write(data)
            return self.reply(200, {"photo": photo})
        if path.startswith("/api/photo/") and path.endswith("/explain"):
            self.read_body()
            pid = path.split("/")[3]
            with LOCK:
                photo = next((p for p in S["photos"] if p["id"] == pid), None)
                if photo is None:
                    return self.reply(404, {"error": "not-found", "detail": pid})
                photo["status"] = "reading"
                S["explains"].append(pid)
            return self.reply(202, {"photo": photo})
        if path == "/api/agent/ask":
            body = json.loads(self.read_body() or b"{}")
            with LOCK:
                if not session_live():
                    return self.reply(409, {"error": "no-session", "detail": "no session runs"})
                S["asks"].append(body)
            return self.reply(202, {})
        return self.reply(404, {"error": "not-found", "detail": path})

    def audio(self):
        with LOCK:
            live = session_live()
            drop_after, S["drop_after"] = S["drop_after"], None
            stall, S["stall"] = S["stall"], None
            entry = {"start_ms": None, "rate": self.headers.get("X-Rate"), "bytes": 0, "chunks": 0,
                     "complete": False, "dropped": False, "stalled": False, "ended_409": False,
                     "content_type": self.headers.get("Content-Type"),
                     "chunked": (self.headers.get("Transfer-Encoding") or "").lower() == "chunked",
                     "opened": time.time()}
            try:
                entry["start_ms"] = int(self.headers.get("X-Start-Ms"))
            except (TypeError, ValueError):
                pass
            S["audio"].append(entry)
        if not live:
            entry["ended_409"] = True
            return self.reply(409, {"error": "no-session", "detail": "no session runs"}, close=True)
        if entry["start_ms"] is None or not entry["chunked"]:
            return self.reply(400, {"error": "bad-request", "detail": "X-Start-Ms and chunked body required"}, close=True)
        try:
            for data in self.chunks():
                entry["bytes"] += len(data)
                entry["chunks"] += 1
                if drop_after is not None and entry["bytes"] >= drop_after:
                    entry["dropped"] = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    self.close_connection = True
                    return
                if stall is not None and not entry["stalled"] and entry["bytes"] >= stall[0]:
                    entry["stalled"] = True
                    time.sleep(stall[1])
                with LOCK:
                    ended = not session_live()
                if ended:
                    entry["ended_409"] = True
                    return self.reply(409, {"error": "no-session", "detail": "the session ended"}, close=True)
        except (ConnectionError, OSError, ValueError):
            entry["dropped"] = True
            self.close_connection = True
            return
        entry["complete"] = True
        entry["closed"] = time.time()
        return self.reply(200, {"received_s": entry["bytes"] / 32000.0}, close=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, token, out, small_rcvbuf):
        self.token, self.out, self.small_rcvbuf = token, out, small_rcvbuf
        super().__init__(addr, Handler)

    def server_bind(self):
        if self.small_rcvbuf:  # inherited by accepted sockets: makes a stalled reader block the client quickly
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        super().server_bind()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18790)
    ap.add_argument("--token", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--small-rcvbuf", action="store_true")
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    srv = Server((a.host, a.port), a.token, a.out, a.small_rcvbuf)
    print(f"stub on http://{a.host}:{a.port} token={'set' if a.token else 'none'}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
