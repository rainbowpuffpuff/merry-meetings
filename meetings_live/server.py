"""The service: HTTP API + WebSocket + the live page (CONTRACT.md). One session at a time."""
from __future__ import annotations

import asyncio
import shutil
import ipaddress
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from . import __version__, asr as asr_mod, config, postprocess, translate
from .agent import Agent
from .asr import LiveASR
from .audio import LaptopMic
from .context import Retriever
from .llm import LLM
from .session import Session
from .util import touch

STATIC = Path(__file__).resolve().parent / "static"
TAILNET4 = ipaddress.ip_network("<tailnet-ip>/10")
TAILNET6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


def tailscale_urls() -> list:
    urls = []
    try:
        st = json.loads(subprocess.run(["tailscale", "status", "--self", "--json"], capture_output=True, text=True,
                                       timeout=5).stdout)
        name = (st.get("Self", {}).get("DNSName") or "").rstrip(".")
        if name:
            urls.append(f"http://{name}:{config.PORT}")
        for ip in st.get("Self", {}).get("TailscaleIPs", []):
            if ":" not in ip:
                urls.append(f"http://{ip}:{config.PORT}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return urls



def clock_s(t: float) -> str:
    t = int(max(0, t))
    return f"{t // 60}:{t % 60:02d}"


class Server:
    def __init__(self, lan: bool = False):
        self.lan = lan
        self.token = config.token()
        self.settings = config.settings()
        self.session: Session | None = None
        self.recent: list = []                # sessions that may still get late changes (agent, post-processing)
        self.mic: LaptopMic | None = None
        self.streams: dict = {}               # audio streams: name -> {"asr", "level", "last_seen", "uploads"}
        self.retriever = Retriever()
        self.llm = LLM()
        self.agent = Agent(self.llm, self.retriever, lambda: self.settings)
        self.sockets: set = set()
        self.urls = tailscale_urls() + [f"http://127.0.0.1:{config.PORT}"]
        self.busy_starting = asyncio.Lock()
        self.post_running = 0
        self._last_state = ""
        self._unload_at = 0.0
        self.tq: asyncio.Queue | None = None   # Czech lines waiting for English

    # ================================================================ state / broadcast
    def state(self) -> dict:
        s = self.session
        sources = {"laptop": {"live": bool(self.mic and self.mic.live and s and s.live),
                              "level": round(self.mic.level if self.mic else 0.0, 3),
                              "error": self.mic.error if self.mic else "", "transcribed": self.transcribes("laptop")}}
        for name, st in self.streams.items():
            if name != "laptop":
                sources[name] = {"live": st["uploads"] > 0, "level": round(st["level"], 3), "last_seen": st["last_seen"],
                                 "transcribed": self.transcribes(name)}
        sources.setdefault("phone", {"live": False, "level": 0.0, "last_seen": 0.0, "transcribed": self.transcribes("phone")})
        asrs = [st["asr"] for st in self.streams.values() if st.get("asr")]
        return {"server": {"version": __version__, "urls": self.urls},
                "session": dict(s.to_json(), notes=s.notes, topic=self.agent.topic,
                                streams=sorted({g.get("source", "laptop") for g in s.segments})) if s else None,
                "sources": sources,
                "asr": {"source": self.settings.get("asr_source", "both"), "ready": asr_mod._RECOGNIZER is not None,
                        "lag_s": round(max((a.lag_s for a in asrs), default=0.0), 1),
                        "error": next((a.error for a in asrs if a.error), "")},
                "agent": {"backend": self.llm.name, "deep": self.llm.model("deep"), "fast": self.llm.model("fast"),
                          "profile": config.PROFILE_NAME, "reachable": self.llm.reachable, "busy": self.llm.busy,
                          "auto_photos": bool(self.settings["auto_photos"]),
                          "auto_questions": bool(self.settings["auto_questions"]),
                          "context": self.retriever.ready, "note": self.agent.note,
                          "translate": bool(self.settings.get("translate", True)),
                          "translator": self.settings.get("translator", "auto"),
                          "asr_model": config.PARAKEET_DIR.name,
                          "postprocessing": self.post_running > 0}}

    def broadcast(self, event: dict) -> None:
        if event.get("type") == "state":
            event = {"type": "state", "state": self.state()}
        data = json.dumps(event, ensure_ascii=False)
        for ws in list(self.sockets):
            if ws.closed:
                self.sockets.discard(ws)
                continue
            asyncio.get_running_loop().create_task(self._send(ws, data))

    async def _send(self, ws, data: str) -> None:
        try:
            await ws.send_str(data)
        except (ConnectionError, RuntimeError):
            self.sockets.discard(ws)

    async def ticker(self) -> None:
        n = 0
        while True:
            await asyncio.sleep(0.5)
            n += 1
            for s in list(self.recent):
                s.flush()
            live = self.session is not None and self.session.live
            if live and n % 4 == 0:
                self.session.refresh_audio()
            if live and n % 60 == 0:   # heartbeat: Meetings treats a session whose files stop changing as ended
                touch(self.session.folder / "live" / "changed")
            for st in self.streams.values():
                if st["uploads"] == 0:
                    st["level"] *= 0.5
            if live or n % 6 == 0:
                st = json.dumps(self.state(), sort_keys=True)
                if live or st != self._last_state:
                    self._last_state = st
                    self.broadcast({"type": "state"})
            if n % 60 == 0:
                await self.llm.check()
            if self._unload_at and time.time() > self._unload_at and not live:
                self._unload_at = 0.0
                for st in self.streams.values():
                    st["asr"] = None
                asr_mod.unload()

    # ================================================================ session control
    async def start_session(self, title: str | None, kind: str) -> Session:
        async with self.busy_starting:
            if self.session and self.session.live:
                return self.session
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, LiveASR(lambda raw: None, lambda t, s: None).load)   # the model, once
            if not self.retriever.ready:
                loop.run_in_executor(None, self._load_context)
            if self.settings.get("translate", True) and translate.LocalTranslator.available():
                loop.run_in_executor(None, translate.local().load)
            sess = Session.create(title, kind)
            sess.listeners.append(self.broadcast)
            self.session, self._unload_at, self.streams = sess, 0.0, {}
            self.recent = [s for s in self.recent if s is not sess][-3:] + [sess]
            self.agent.attach(sess)
            self.mic = LaptopMic(self._on_laptop_pcm)
            if self.settings.get("laptop_mic", True):
                self.asr_for("laptop")
                self.mic.start()
            self.agent.spawn(self.llm.check(force=True))
            self.broadcast({"type": "hello", **self.hello()})
            return sess

    def _load_context(self) -> None:
        try:
            self.retriever.load()
        except Exception as exc:
            self.retriever.error = str(exc)

    async def stop_session(self) -> Session | None:
        sess = self.session
        if not sess or not sess.live:
            return sess
        loop = asyncio.get_running_loop()
        if self.mic:
            await loop.run_in_executor(None, self.mic.stop)
        sess.live = False   # uploads still open stop writing; then every stream's transcriber finishes
        for st in list(self.streams.values()):
            if st.get("asr"):
                await loop.run_in_executor(None, st["asr"].finish)
        sess.live = True
        sess.stop()
        self.broadcast({"type": "state"})
        self._unload_at = time.time() + 600
        self.agent.spawn(self._after(sess))
        return sess

    async def _after(self, sess: Session) -> None:
        try:
            await self.agent.summary(sess)
        except Exception:
            pass
        if self.settings.get("postprocess", True):
            self.post_running += 1
            try:
                await asyncio.get_running_loop().run_in_executor(None, postprocess.run, sess.folder)
            finally:
                self.post_running -= 1
            self.broadcast({"type": "state"})

    # ---------------------------------------------------------------- audio and transcript callbacks
    def _on_laptop_pcm(self, pcm: bytes) -> None:        # mic thread
        sess = self.session
        if not sess or not sess.live:
            return
        start = sess.laptop_audio(pcm)
        st = self.streams.get("laptop")
        if st and st.get("asr") and self.transcribes("laptop"):
            st["asr"].feed(pcm, start)

    # ---------------------------------------------------------------- streams
    def stream(self, name: str) -> dict:
        st = self.streams.get(name)
        if st is None:
            st = self.streams[name] = {"asr": None, "level": 0.0, "last_seen": 0.0, "uploads": 0}
        return st

    def transcribes(self, name: str) -> bool:
        src = self.settings.get("asr_source", "both")
        return src in ("both", "all") or src == name

    def asr_for(self, name: str) -> LiveASR | None:
        """The stream's own live transcriber, started on first use (the model is loaded once and shared)."""
        st = self.stream(name)
        if not self.transcribes(name):
            return None
        if st["asr"] is None and self.session and self.session.live:
            a = LiveASR(lambda raw, n=name: self._on_segment_thread(n, raw),
                        lambda text, start, n=name: self._on_partial_thread(n, text, start))
            a.partials = bool(self.settings.get("partials", True))
            a.load()
            a.start()
            st["asr"] = a
        return st["asr"]

    def _on_segment_thread(self, name: str, raw: dict) -> None:     # ASR thread
        self.loop.call_soon_threadsafe(self._on_segment, name, raw)

    def _on_segment(self, name: str, raw: dict) -> None:
        sess = self.session
        if not sess:
            return
        seg = sess.add_segment(raw, name)
        if not seg.get("hidden"):
            self.queue_translation(sess, seg)
            self.agent.on_segment(seg)

    def queue_translation(self, sess: Session, seg: dict) -> None:
        if seg.get("lang") == "cs" and self.settings.get("translate", True) and self.tq is not None:
            self.tq.put_nowait((sess, seg["id"]))

    async def translator(self) -> None:
        """Czech lines -> English: the fast model in small batches when a service answers (setting translator=auto|glm),
        else the local Marian model (auto|local)."""
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.tq.get()]
            await asyncio.sleep(0.8)   # let a few lines gather
            while not self.tq.empty() and len(batch) < 6:
                batch.append(self.tq.get_nowait())
            for sess in {id(b[0]): b[0] for b in batch}.values():
                segs = [sess.segment(sid) for s2, sid in batch if s2 is sess]
                segs = [g for g in segs if g and g.get("lang") == "cs"]
                if not segs:
                    continue
                mode = self.settings.get("translator", "auto")
                done = {}
                if mode in ("auto", "glm") and self.llm.reachable:
                    try:
                        ctx = [g["en"] for g in sess.segments if g.get("en")][-4:]
                        done = await translate.glm_translate(self.llm, [{"id": g["id"], "text": g["text"]} for g in segs], ctx)
                        for g in segs:
                            if g["id"] in done:
                                sess.set_translation(g["id"], done[g["id"]], "glm")
                    except Exception:
                        done = {}
                for g in segs:
                    if g["id"] in done or mode not in ("auto", "local") or not translate.LocalTranslator.available():
                        continue
                    try:
                        en = await loop.run_in_executor(None, translate.local().translate, g["text"])
                        sess.set_translation(g["id"], en, "local")
                    except Exception as exc:
                        self.agent.note = f"translation failed: {str(exc)[:120]}"

    def _on_partial_thread(self, name: str, text: str, start: float) -> None:
        self.loop.call_soon_threadsafe(self.broadcast, {"type": "partial", "text": text, "start": round(start, 2),
                                                        "source": name})

    def set_source(self, source: str) -> None:
        """Which streams are transcribed live: "both" (every stream), "laptop" or "phone". All are recorded."""
        if source not in ("laptop", "phone", "both") or source == self.settings.get("asr_source"):
            return
        self.settings["asr_source"] = source
        config.save_settings({"asr_source": source})
        for name, st in list(self.streams.items()):
            if not self.transcribes(name) and st.get("asr"):
                asr, st["asr"] = st["asr"], None
                threading.Thread(target=asr.finish, daemon=True).start()
        if self.session and self.session.live and self.transcribes("laptop") and self.mic and self.mic.live:
            self.asr_for("laptop")

    def hello(self) -> dict:
        s = self.session
        return {"state": self.state(), "segments": s.segments if s else [], "photos": s.photos if s else [],
                "cards": s.cards if s else []}

    # ================================================================ HTTP
    @web.middleware
    async def guard(self, request: web.Request, handler):
        peer = request.remote or ""
        try:
            ip = ipaddress.ip_address(peer.split("%")[0])
        except ValueError:
            ip = None
        local = ip is not None and ip.is_loopback
        if not local:
            if not self.lan and not (ip and (ip in TAILNET4 or ip in TAILNET6)):
                return web.json_response({"error": "network", "detail": "only this laptop and the tailnet"}, status=403)
            tok = request.query.get("t") or request.headers.get("X-Token", "")
            if tok != self.token:
                return web.json_response({"error": "token"}, status=401)
        return await handler(request)

    def routes(self, app: web.Application) -> None:
        r = app.router
        r.add_get("/", self.page)
        r.add_get("/api/state", lambda req: web.json_response(self.state()))
        r.add_post("/api/session/start", self.h_start)
        r.add_post("/api/session/stop", self.h_stop)
        r.add_post("/api/session/title", self.h_title)
        r.add_post("/api/asr/source", self.h_source)
        r.add_post("/api/audio/phone-backup", self.h_phone_backup)
        r.add_post("/api/audio/{source}", self.h_audio)
        r.add_post("/api/photo", self.h_photo)
        r.add_post("/api/photo/{pid}/explain", self.h_explain)
        r.add_post("/api/agent/ask", self.h_ask)
        r.add_post("/api/agent/auto", self.h_auto)
        r.add_post("/api/segment/{sid}/edit", self.h_edit)
        r.add_post("/api/card/{cid}", self.h_card)
        r.add_get("/photos/{session}/{file}", self.h_photo_file)
        r.add_get("/app.apk", self.h_apk)
        r.add_get("/pair", self.h_pair)
        r.add_get("/api/linked", self.h_linked)
        r.add_get("/api/phone-link", self.h_phone_link)
        r.add_get("/ws", self.h_ws)

    async def page(self, request: web.Request) -> web.Response:
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @staticmethod
    async def body(request: web.Request) -> dict:
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}

    def need_session(self) -> Session:
        if not self.session or not self.session.live:
            raise web.HTTPConflict(text=json.dumps({"error": "no-session", "detail": "no session is running"}),
                                   content_type="application/json")
        return self.session

    async def h_start(self, request):
        b = await self.body(request)
        try:
            sess = await self.start_session(b.get("title"), b.get("kind") or "lecture")
        except Exception as exc:
            return web.json_response({"error": "start", "detail": str(exc)[:300]}, status=500)
        return web.json_response({"session": sess.to_json()})

    async def h_stop(self, request):
        sess = await self.stop_session()
        return web.json_response({"session": sess.to_json() if sess else None})

    async def h_title(self, request):
        b = await self.body(request)
        sess = self.session
        if not sess:
            return web.json_response({"error": "no-session"}, status=409)
        sess.set_title(str(b.get("title", "")))
        return web.json_response({"session": sess.to_json()})

    async def h_source(self, request):
        b = await self.body(request)
        self.set_source(str(b.get("source", "")))
        self.broadcast({"type": "state"})
        return web.json_response(self.state())

    async def h_auto(self, request):
        b = await self.body(request)
        vals = {}
        if "photos" in b:
            vals["auto_photos"] = bool(b["photos"])
        if "questions" in b:
            vals["auto_questions"] = bool(b["questions"])
        self.settings.update(vals)
        config.save_settings(vals)
        self.broadcast({"type": "state"})
        return web.json_response(self.state())

    async def h_audio(self, request):
        """A stream's audio: POST /api/audio/phone (also phone2, …; laptop only when the laptop mic is off)."""
        sess = self.need_session()
        name = request.match_info.get("source", "phone")
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,19}", name) or (name == "laptop" and self.mic and self.mic.live):
            return web.json_response({"error": "source", "detail": f"not an audio stream name: {name}"}, status=400)
        try:
            start_ms = float(request.headers["X-Start-Ms"])
        except (KeyError, ValueError):
            return web.json_response({"error": "header", "detail": "X-Start-Ms (epoch ms) is required"}, status=400)
        sample0 = round((start_ms / 1000 - sess.started_at) * config.RATE)
        got, carry = 0, b""
        st = self.stream(name)
        st["uploads"] += 1
        asr = self.asr_for(name)
        try:
            while True:
                chunk = await request.content.read(8000)
                if not chunk:
                    break
                data = carry + chunk
                cut = len(data) - len(data) % 2
                data, carry = data[:cut], data[cut:]
                if not data:
                    continue
                idx = sample0 + got // 2
                got += len(data)
                if idx < 0:   # recorded before the session started
                    skip = min(len(data) // 2, -idx)
                    data, idx = data[skip * 2:], idx + skip
                if not data:
                    continue
                if not sess.live:
                    break
                sess.stream_audio(name, idx, data)
                if asr is not None and self.transcribes(name):
                    asr.feed(data, idx)
                x = np.frombuffer(data, dtype=np.int16)
                st["level"] = max(float(np.abs(x).max()) / 32768 if len(x) else 0.0, st["level"] * 0.8)
                st["last_seen"] = time.time()
        except Exception:   # the phone dropped off: it reconnects with a new X-Start-Ms
            pass
        finally:
            st["uploads"] -= 1
        return web.json_response({"received_s": round(got / 2 / config.RATE, 2)})

    async def h_phone_backup(self, request):
        sess = self.session
        if not sess:
            return web.json_response({"error": "no-session"}, status=409)
        n = 1
        while (sess.folder / f"phone-backup-{n}.wav").exists():
            n += 1
        f = sess.folder / f"phone-backup-{n}.wav"
        with open(f, "wb") as out:
            while True:
                chunk = await request.content.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        meta = {"file": f.name, "start_ms": request.headers.get("X-Start-Ms", "")}
        (sess.folder / "live").mkdir(exist_ok=True)
        with open(sess.folder / "live" / "phone-backups.jsonl", "a") as fh:
            fh.write(json.dumps(meta) + "\n")
        return web.json_response({"file": f.name})

    async def h_photo(self, request):
        sess = self.need_session()
        jpeg = await request.read()
        if len(jpeg) < 100 or jpeg[:2] != b"\xff\xd8":
            return web.json_response({"error": "jpeg", "detail": "send the JPEG bytes as the body"}, status=400)
        try:
            taken = float(request.headers.get("X-Taken-At", "")) / 1000
        except ValueError:
            taken = time.time()
        if not (sess.started_at - 3600 < taken < time.time() + 120):
            taken = time.time()
        photo = sess.add_photo(jpeg, taken, request.headers.get("X-Source", "phone"))
        if self.settings.get("auto_photos", True):
            self.agent.explain_photo(photo["id"])
        return web.json_response({"photo": photo})

    async def h_explain(self, request):
        sess = self.session
        pid = request.match_info["pid"]
        if not sess or sess.photo(pid) is None:
            return web.json_response({"error": "photo", "detail": "no such photo in this session"}, status=404)
        if sess.photo(pid)["status"] not in ("reading", "explaining"):
            sess.update_photo(pid, explanation="", questions=[], clarify=[], refs=[], error="")
            self.agent.explain_photo(pid)
        return web.json_response({"photo": sess.photo(pid)}, status=202)

    async def h_ask(self, request):
        b = await self.body(request)
        sess = self.session
        if not sess:
            return web.json_response({"error": "no-session"}, status=409)
        if b.get("photo"):
            if sess.photo(str(b["photo"])):
                self.agent.explain_photo(str(b["photo"]))
        elif str(b.get("prompt", "")).strip():
            self.agent.ask(str(b["prompt"]).strip())
        else:
            self.agent.start_digest()
        return web.json_response({}, status=202)

    async def h_edit(self, request):
        sess = self.session
        b = await self.body(request)
        seg = sess.edit_segment(request.match_info["sid"], str(b.get("text", ""))) if sess else None
        if seg is None:
            return web.json_response({"error": "segment"}, status=404)
        self.queue_translation(sess, seg)
        return web.json_response({"segment": seg})

    async def h_card(self, request):
        sess = self.session
        b = await self.body(request)
        status = str(b.get("status", ""))
        if status not in ("new", "pinned", "dismissed", "accepted", "asked"):
            return web.json_response({"error": "status"}, status=400)
        card = sess.set_card_status(request.match_info["cid"], status) if sess else None
        if card is None:
            return web.json_response({"error": "card"}, status=404)
        return web.json_response({"card": card})

    async def h_photo_file(self, request):
        sid, name = request.match_info["session"], request.match_info["file"]
        if not SAFE.match(sid) or not SAFE.match(name):
            raise web.HTTPNotFound()
        f = config.MEETINGS_DIR / sid / "photos" / name
        if not f.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(f, headers={"Cache-Control": "max-age=86400"})

    async def h_apk(self, request):
        apks = sorted((config.PROJECT / "android" / "build").glob("*.apk"), key=lambda p: p.stat().st_mtime)
        apks = [p for p in apks if p.stem not in ("unsigned", "aligned", "base")]
        if not apks:
            raise web.HTTPNotFound(text="no APK built yet")
        return web.FileResponse(apks[-1], headers={"Content-Type": "application/vnd.android.package-archive",
                                                   "Content-Disposition": "attachment; filename=meetings-live.apk"})

    async def h_linked(self, request):
        """What the last ~2.5 minutes touch in the local context (papers, earlier meetings): search only, no model.
        Cached until a new line arrives."""
        from .context import as_ref
        s = self.session
        if not s or not s.segments:
            return web.json_response({"items": [], "ready": self.retriever.ready})
        key = (s.id, s.segments[-1]["id"], len(s.segments), self.agent.topic)
        if getattr(self, "_linked_key", None) == key:
            return web.json_response(self._linked)
        window = [g for g in s.window(seconds=150, max_words=350) if not g.get("hidden")]
        text = " ".join(g.get("en") or g["text"] for g in window)
        query = f"{self.agent.topic}. {text}" if self.agent.topic else text
        docs = await self.agent.search(query, 5, 4) if text.strip() else []
        items = [dict(as_ref(d, 280), title=d.get("title") or "", score=d.get("score")) for d in docs]
        self._linked_key, self._linked = key, {"items": items, "ready": self.retriever.ready,
                                               "basis": clock_s(window[0]["start"]) if window else ""}
        return web.json_response(self._linked)

    async def h_phone_link(self, request):
        """The phone view's address (with the token) and a QR code for it, for the "Open on phone" button."""
        ts = [u for u in self.urls if "127.0.0.1" not in u]
        if not ts:
            return web.json_response({"error": "no-tailscale", "detail": "no Tailscale address on this laptop"}, status=404)
        from urllib.parse import quote
        url = f"{ts[0]}/?view=phone&t={quote(self.token, safe='')}"
        svg = ""
        if shutil.which("qrencode"):
            proc = await asyncio.create_subprocess_exec("qrencode", "-t", "SVG", "-m", "1", "-o", "-", url,
                                                        stdout=asyncio.subprocess.PIPE)
            out, _ = await proc.communicate()
            svg = out.decode(errors="replace")
            svg = svg[svg.find("<svg"):] if "<svg" in svg else ""
        return web.json_response({"url": url, "svg": svg, "pair": f"{ts[0]}/pair"})

    async def h_pair(self, request):
        """Phone setup page (reached from a QR code): download the app, then a link that opens it paired."""
        from urllib.parse import quote
        ts = [u for u in self.urls if "127.0.0.1" not in u]
        url = ts[0] if ts else f"http://{request.host}"
        alt = ts[1] if len(ts) > 1 else ""
        deep = f"meetingslive://pair?url={quote(url, safe='')}&t={quote(self.token, safe='')}" + \
               (f"&alt={quote(alt, safe='')}" if alt else "")
        apk = f"/app.apk?t={quote(self.token, safe='')}"
        html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Set up Meetings Live</title>
<style>:root{{--bg:#f6f6f4;--ink:#17161d;--muted:#5f6070;--card:#fff;--line:#e3e3e9;--accent:#5a48d0}}
@media (prefers-color-scheme: dark){{:root{{--bg:#121218;--ink:#e9e8f0;--muted:#a3a2b3;--card:#1a1a22;--line:#2d2d39;--accent:#9d92f3}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,sans-serif;padding:20px 16px}}
h1{{font-size:1.3rem;margin:0 0 14px}} .step{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin:12px 0}}
.step b{{display:block;margin-bottom:6px}} .muted{{color:var(--muted);font-size:.92rem}}
a.btn{{display:block;text-align:center;background:var(--accent);color:#fff;text-decoration:none;border-radius:12px;padding:14px;font-weight:600;margin:10px 0 4px}}</style>
</head><body><h1>Set up Meetings Live</h1>
<div class="step"><b>1. Install the app</b><a class="btn" href="{apk}">Download Meetings Live</a>
<div class="muted">Open the downloaded file. If Android asks, allow installs from this browser. Play Protect may warn about
an unknown app (it is your own build): choose Install anyway.</div></div>
<div class="step"><b>2. Pair it with this laptop</b><a class="btn" href="{deep}">Open Meetings Live, paired</a>
<div class="muted">Pairs with {url}{' (also ' + alt + ')' if alt else ''}.</div></div>
<div class="step"><b>3. In the app</b><div class="muted">Allow the microphone and notifications. So it keeps recording with the
screen off: Settings → Apps → Meetings Live → Battery → Unrestricted.</div></div>
</body></html>"""
        return web.Response(text=html, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def h_ws(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.sockets.add(ws)
        await ws.send_str(json.dumps({"type": "hello", **self.hello()}, ensure_ascii=False))
        async for msg in ws:
            if msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
        self.sockets.discard(ws)
        return ws

    # ================================================================ run
    async def run(self, host: str | None = None) -> None:
        self.loop = asyncio.get_running_loop()
        app = web.Application(middlewares=[self.guard], client_max_size=64 * 1024 * 1024)
        self.routes(app)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, host or "0.0.0.0", config.PORT).start()
        print(f"meetings-live {__version__} on port {config.PORT}", flush=True)
        for u in self.urls:
            print(f"  {u}", flush=True)
        await self.llm.check(force=True)
        self.tq = asyncio.Queue()
        ticker = asyncio.create_task(self.ticker())
        worker = asyncio.create_task(self.translator())
        try:
            await asyncio.Event().wait()
        finally:
            ticker.cancel()
            worker.cancel()
            if self.session and self.session.live:
                await self.stop_session()
            await self.llm.close()
            await runner.cleanup()
