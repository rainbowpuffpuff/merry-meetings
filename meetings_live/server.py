"""The service: HTTP API + WebSocket + the live page (CONTRACT.md). One session at a time."""
from __future__ import annotations

import asyncio
import shutil
import ipaddress
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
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
from .context import as_ref
from .util import read_json, touch, write_json

STATIC = Path(__file__).resolve().parent / "static"
# A server without speech models or a microphone (a cloud server): sessions start without Parakeet and without the
# laptop mic; audio that is uploaded is still recorded. The stage demo never needs either.
NO_ASR = os.environ.get("MEETINGS_LIVE_NO_ASR", "") not in ("", "0", "false")
STAGE_DIR = Path(os.environ.get("MEETINGS_LIVE_STAGE_DIR") or config.PROJECT / "stage").expanduser()   # pack + slides
DEMO_DIR = Path(os.environ.get("MEETINGS_LIVE_DEMO_DIR") or config.LOG_DIR / "demo-sessions").expanduser()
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


WORD_S = 1 / 2.7   # a scripted line's spoken length per word, when the pack gives no "dur"
_STOPW = frozenset("""the and for are but not you your yours with what why how who does did that this these those from
into get gets got can could would should will was were been has have had its it's they them their there here than then
when where which while about only just also more most some any all one two our out over very""".split())


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in _STOPW}


class StageDemo:
    """The stage demo, about 30 s end to end, from stage/pack.json (the user edits it; it is read at every start):
    - start: a fresh session (in DEMO_DIR) with the pack's canned brief (no model call) and its speakers named; the
      scripted lines play as if live: a "say" event (the page speaks the line), partials while it is spoken, then
      the segment, which the agent hears like any other line. No microphone, no speech model.
    - the line that asks the user something ("reply" in the pack): the agent's fast tier answers it live. When no
      reply card exists REPLY_WAIT_S after the line (or the live round fails, or decides it wasn't a question), the
      pack's prepared reply is shown instead: the same kind of card, never both.
    - a photo: the photo card at once; the vision read streams, and as soon as its text names one of the pack's
      slides (the words of the slide's question, its keywords, embedding similarity), that slide's prepared
      contribution and questions are shown, marked as prepared. Without a match after PHOTO_WAIT_S, or when the read
      fails, the default slide's. The live explanation follows into the photo's "more" fields.
    - reset: stop and drop the demo session (the page goes blank), for the next rehearsal.
    The timeline (seconds from the session start) is in GET /api/demo and <session>/live/demo.json."""

    REPLY_WAIT_S = 3.0
    PHOTO_WAIT_S = 5.0
    KEEP = 12   # demo session folders kept in DEMO_DIR

    def __init__(self, srv: "Server"):
        self.srv = srv
        self.pack: dict | None = None
        self.session: Session | None = None
        self.spk: dict = {}
        self.timeline: list = []
        self.tasks: set = set()
        self._agent_before: set = set()
        self._slide_vecs: dict = {}
        self.cue = asyncio.Event()   # a line with "cue": waits for the presenter (POST /api/demo/next: → key or clicker)
        self.waiting = False
        self.heard: list = []        # the presenter's own words at the cue (stage/ear.py on the laptop mic): "Me" lines
        self.me_text = ""            # what the recogniser has of the current sentence (not finished yet)
        self.me_start = 0.0
        self.me_open_until = 0.0     # a sentence finished just after → still lands
        self.me_last = 0.0

    # ---------------------------------------------------------------- state
    def state_json(self) -> dict:
        s = self.session
        audio = []
        try:
            pk = self.pack or json.loads((STAGE_DIR / "pack.json").read_text())
            audio = [f"/stage/{ln['audio']}" for ln in pk.get("script") or [] if ln.get("audio")
                     and (STAGE_DIR / ln["audio"]).is_file()]
        except (OSError, ValueError):
            pass
        return {"available": (STAGE_DIR / "pack.json").is_file(),
                "active": bool(s is not None and s is self.srv.session and s.live), "waiting": self.waiting,
                "audio": audio}

    def info(self) -> dict:
        p = self.pack or {}
        return dict(self.state_json(), session=self.session.id if self.session else None,
                    title=(p.get("brief") or {}).get("title", ""), timeline=self.timeline,
                    slides=[{"id": x.get("id"), "file": x.get("file"), "question": x.get("question")}
                            for x in p.get("slides") or [] if isinstance(x, dict)])

    def log(self, ev: str, **kw) -> None:
        s = self.session
        item = {"t": round(time.time() - s.started_at, 2) if s else 0.0, "ev": ev, **kw}
        self.timeline.append(item)
        self.srv.broadcast({"type": "demo", "event": item})
        if s is not None:
            try:
                write_json(s.folder / "live" / "demo.json", {"timeline": self.timeline})
            except OSError:
                pass

    def spawn(self, coro) -> asyncio.Task:
        t = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    @staticmethod
    async def sleep_until(t: float) -> None:
        if t > time.time():
            await asyncio.sleep(t - time.time())

    # ---------------------------------------------------------------- the pack
    @staticmethod
    def load_pack() -> dict:
        pack = json.loads((STAGE_DIR / "pack.json").read_text())
        if not isinstance(pack, dict) or not isinstance(pack.get("brief"), dict):
            raise ValueError('needs a "brief" object')
        if not isinstance(pack.get("script"), list) or not pack["script"]:
            raise ValueError('needs a "script" list of lines')
        for ln in pack["script"]:
            if not isinstance(ln, dict) or not str(ln.get("text", "")).strip() or not str(ln.get("speaker", "")).strip():
                raise ValueError("every script line needs a speaker and a text")
        slides = [x for x in pack.get("slides") or [] if isinstance(x, dict)]
        if slides and not any(x.get("default") for x in slides):
            slides[0]["default"] = True
        pack["slides"] = slides
        return pack

    def ref(self, label) -> dict:
        """A ref (context.as_ref's shape) for a label of the pack's papers or meetings."""
        if isinstance(label, dict):
            return label
        lab, p = str(label).strip(), self.pack or {}
        for x in p.get("papers") or []:
            if x.get("label") == lab:
                return {"kind": "paper", "label": lab, "text": x.get("title", ""), "meeting": None, "t": None,
                        "doi": x.get("doi")}
        for x in p.get("meetings") or []:
            if x.get("label") == lab:
                return {"kind": "meeting", "label": lab, "text": x.get("text", ""), "meeting": x.get("id"),
                        "t": x.get("t"), "doi": None}
        return {"kind": "file", "label": lab, "text": "", "meeting": None, "t": None, "doi": None}

    def refs(self, labels) -> list:
        return [self.ref(x) for x in labels or [] if isinstance(x, dict) or str(x).strip()]

    def brief(self, pack: dict) -> dict:
        b = json.loads(json.dumps(pack["brief"]))
        if b.get("setting") not in ("talk", "meeting", "explain", "chat"):
            b["setting"] = "meeting"
        for key in ("know", "threads", "opening", "watch", "terms"):
            b.setdefault(key, [])
        b.setdefault("people", list(dict.fromkeys(ln["speaker"].strip() for ln in pack["script"])))
        for key in ("threads", "opening", "watch"):
            for item in b[key]:
                if isinstance(item, dict) and item.get("refs"):
                    item["refs"] = self.refs(item["refs"])
        return b

    @staticmethod
    def default_slide(slides: list) -> dict:
        return next((x for x in slides if x.get("default")), slides[0])

    @staticmethod
    def questions(slide: dict) -> list:
        out = []
        for q in slide.get("questions") or []:
            q = q if isinstance(q, dict) else {"q": str(q)}
            if str(q.get("q", "")).strip():
                out.append({"q": str(q["q"]).strip(), "why": str(q.get("why", "")).strip()})
        return out[:2]

    # ---------------------------------------------------------------- start / reset
    async def start(self) -> Session:
        await self.reset(quiet=True)
        pack = self.pack = self.load_pack()
        from .prep import Prep
        brief = self.brief(pack)
        prep = Prep(note=str(pack.get("note") or ""), kind=brief["setting"], title=str(brief.get("title") or ""))
        prep.brief, prep.status, prep.built_at = brief, "ready", time.time()
        prep.built_version = prep.version
        self.timeline, self._slide_vecs = [], {}
        self._agent_before = set(self.srv.agent._tasks)
        sess = await self.srv.start_session(prep.title, brief["setting"], demo_prep=prep)
        if not sess.demo:
            raise ValueError("another session is recording")
        self.session = sess
        self.spk = {}
        for ln in pack["script"]:   # the speakers, named: k1, k2, ... in the order they first speak
            self.spk.setdefault(ln["speaker"].strip(), f"k{len(self.spk) + 1}")
        sess.speakers = {k: {"name": name, "known": False, "score": 0.0,
                             "n": sum(1 for ln in pack["script"] if ln["speaker"].strip() == name)}
                         for name, k in self.spk.items()}
        sess.changed()
        self.srv.broadcast({"type": "state"})
        self.log("start", session=sess.id, lines=len(pack["script"]), slides=[x.get("id") for x in pack["slides"]],
                 reachable=self.srv.llm.reachable)
        self.spawn(self.play(sess, pack))
        self.spawn(self.embed_slides(pack))
        return sess

    ME_DONE_S = 2.5    # after their last sentence, this much quiet ends the answer
    ME_NONE_S = 15.0   # nothing heard at all: the scripted line after this long

    def me(self, text: str, final: bool) -> bool:
        """The presenter's words at the cue, from stage/ear.py: partial ones show as they speak, a finished sentence
        becomes a "Me" line."""
        sess = self.session
        text = " ".join(str(text or "").split())[:600]
        if sess is None or not sess.live or sess is not self.srv.session:
            return False
        if not (self.waiting or time.monotonic() < self.me_open_until):
            return False
        self.me_last = time.monotonic()
        if not final:
            if text and not self.me_text:
                self.me_start = round(sess.elapsed, 2)
            self.me_text = text
            self.srv.broadcast({"type": "partial", "text": text, "start": self.me_start, "source": "laptop"})
            return True
        if text:
            self.me_line(sess, text)
        else:
            self.me_text = ""
            self.srv.broadcast({"type": "partial", "text": "", "start": self.me_start, "source": "laptop"})
        return True

    def me_line(self, sess: Session, text: str) -> None:
        self.srv.broadcast({"type": "partial", "text": "", "start": self.me_start, "source": "laptop"})
        start = self.me_start if self.me_text else round(sess.elapsed, 2)
        self.me_text = ""
        seg = sess.add_segment({"start": start, "end": round(max(sess.elapsed, start + 0.5), 2), "text": text,
                                "spk": self.spk.get("Me", ""), "speaker": "Me"}, "laptop")
        self.heard.append(seg)
        self.log("heard", segment=seg["id"], words=len(text.split()))

    def next(self) -> bool:
        """The presenter's cue (→ key, PageDown, a clicker): the script goes on."""
        if self.waiting:
            self.me_open_until = time.monotonic() + 1.5
            self.waiting = False
            self.cue.set()
            self.log("next")
            self.srv.broadcast({"type": "state"})
            return True
        return False

    async def reset(self, quiet: bool = False) -> None:
        self.waiting = False
        for t in list(self.tasks):
            t.cancel()
        self.tasks.clear()
        srv, sess = self.srv, self.srv.session
        if sess is not None and sess.demo:
            srv.agent.cancel(keep=self._agent_before)   # nothing of this session may write into the next one
            if sess.live:
                await srv.stop_session()
            if srv.broadcast in sess.listeners:
                sess.listeners.remove(srv.broadcast)
            srv.recent = [s for s in srv.recent if s is not sess]
            srv.session, srv.tracker = None, None
            srv.agent.session, srv.agent.brief, srv.agent.topic = None, None, ""
        self.session = None
        if not quiet:
            srv.broadcast({"type": "hello", **srv.hello()})
        await asyncio.get_running_loop().run_in_executor(None, self.prune)

    def prune(self) -> None:
        """Keep the newest KEEP demo sessions (folders this demo made: meeting.json says "demo")."""
        try:
            old = sorted(d for d in DEMO_DIR.iterdir() if d.is_dir()
                         and (read_json(d / "meeting.json", {}) or {}).get("demo"))
        except OSError:
            return
        cur = self.srv.session.folder if self.srv.session is not None else None
        for d in old[:-self.KEEP]:
            if d != cur:
                shutil.rmtree(d, ignore_errors=True)

    # ---------------------------------------------------------------- the conversation
    async def play(self, sess: Session, pack: dict) -> None:
        t0 = sess.started_at + float(pack.get("lead_s", 1.0))
        self.cue.clear()
        order = sorted(range(len(pack["script"])), key=lambda i: float(pack["script"][i].get("at", 0)))
        for i in order:
            ln = pack["script"][i]
            text = " ".join(str(ln["text"]).split())
            words = text.split()
            dur = float(ln.get("dur") or max(1.2, len(words) * WORD_S + 0.3))
            if ln.get("cue"):   # wait for the presenter (they answer out loud first); later lines follow from here
                self.heard, self.me_text = [], ""
                self.waiting = True
                self.log("cue", i=i)
                self.srv.broadcast({"type": "state"})
                began = self.me_last = time.monotonic()
                while not self.cue.is_set():   # → goes on; so does the end of their answer, or 15 s of nothing
                    await asyncio.sleep(0.1)
                    quiet = time.monotonic() - self.me_last
                    if self.me_text or not self.waiting:
                        continue
                    if (self.heard and quiet >= self.ME_DONE_S) or (not self.heard and time.monotonic() - began >= self.ME_NONE_S):
                        self.log("auto_next", heard=len(self.heard))
                        break
                    if sess is not self.srv.session or not sess.live:
                        return
                self.cue.clear()
                self.waiting = False
                self.me_open_until = time.monotonic() + 1.5
                end = time.monotonic() + 1.5   # the sentence they were finishing when they pressed →
                while self.me_text and time.monotonic() < end:
                    await asyncio.sleep(0.05)
                if self.me_text:
                    self.me_line(sess, self.me_text)
                t0 = time.time() - float(ln.get("at", 0))
                if self.heard:   # their own words are on screen: the scripted line is only the fallback
                    self.log("line_heard", i=i, segments=[g["id"] for g in self.heard])
                    t0 -= float(ln.get("dur") or 1.0)
                    continue
            await self.sleep_until(t0 + float(ln.get("at", 0)))
            if sess is not self.srv.session or not sess.live:
                return
            name = ln["speaker"].strip()
            spk = self.spk.get(name, "")
            start = round(sess.elapsed, 2)
            audio = ln.get("audio") if ln.get("audio") and (STAGE_DIR / ln["audio"]).is_file() else ""
            if not ln.get("silent"):   # "silent": the presenter's own words (they say them; the page doesn't)
                self.srv.broadcast({"type": "say", "text": text, "speaker": name, "spk": spk, "i": i,
                                    "voice": str(ln.get("voice") or ""), "dur": round(dur, 2),
                                    "audio": f"/stage/{audio}" if audio else "",
                                    "slide": str(ln.get("show_slide") or "")})
            self.log("say", i=i, speaker=name)
            steps = max(2, int(dur / 0.35))   # what a recogniser shows while the line is spoken: the words so far
            for k in range(1, steps):
                self.srv.broadcast({"type": "partial", "text": " ".join(words[:max(1, math.ceil(len(words) * k / steps))]),
                                    "start": start, "source": "laptop"})
                await asyncio.sleep(dur / steps)
            await asyncio.sleep(dur / steps)
            self.srv.broadcast({"type": "partial", "text": "", "start": start, "source": "laptop"})
            seg = sess.add_segment({"start": start, "end": round(sess.elapsed, 2), "text": text, "spk": spk,
                                    "speaker": name}, "laptop")
            self.log("line", i=i, speaker=name, segment=seg["id"], start=seg["start"], end=seg["end"],
                     asks=bool(ln.get("reply")))
            if ln.get("reply"):
                self.spawn(self.guard_reply(sess, seg, ln))
            self.srv.agent.on_segment(seg)
        self.log("script_done")

    async def guard_reply(self, sess: Session, seg: dict, ln: dict) -> None:
        """The question to the user: keep the live reply when it comes first; else the prepared one."""
        agent, landed, live = self.srv.agent, time.monotonic(), False
        name = ln["speaker"].strip()
        while sess is self.srv.session and sess.live:
            await asyncio.sleep(0.05)
            waited = round(time.monotonic() - landed, 2)
            card = next((c for c in sess.cards if c["kind"] == "reply" and seg["id"] in (c.get("segment_ids") or [])),
                        None)
            if card is not None and not card.get("canned"):
                if not live:
                    live = True
                    self.log("reply", source="live", after_s=waited, card=card["id"])
                if card.get("streaming") or card.get("checking"):
                    if waited < 90:
                        continue
                if not str(card.get("detail") or "").strip() or card.get("status") == "dismissed":
                    sess.update_card(card["id"], detail=str(ln["reply"]).strip(), status="new", streaming=False,
                                     checking=False, canned=True)   # the live round came out empty
                    self.log("reply_filled", source="canned", after_s=waited, card=card["id"])
                else:
                    self.log("reply_done", source="live", after_s=waited, card=card["id"],
                             refined=bool(card.get("refined")))
                return
            outcome = agent.reply_watch.get(seg["id"], "")
            if outcome in ("none", "failed") or waited >= self.REPLY_WAIT_S:
                agent.claimed_replies.add(seg["id"])
                c = sess.add_card("reply", str(ln.get("question") or ln["text"]).strip(), str(ln["reply"]).strip(),
                                  t=seg["end"], segment_ids=[seg["id"]], refs=self.refs(ln.get("refs")),
                                  tier="prepared", asked_by=name, asked_spk=self.spk.get(name, ""), streaming=False,
                                  canned=True)
                self.log("reply", source="canned", reason=outcome if outcome in ("none", "failed") else "timeout",
                         after_s=waited, card=c["id"])
                return

    # ---------------------------------------------------------------- photos
    async def embed_slides(self, pack: dict) -> None:
        for _ in range(240):   # the embedding model loads with the context at session start
            if self.srv.retriever.ready and self.srv.retriever.model is not None:
                break
            await asyncio.sleep(0.5)
        else:
            return
        slides = pack["slides"]
        texts = [f"{x.get('question', '')} {' '.join(map(str, x.get('keywords') or []))}" for x in slides]
        if texts:
            vecs = await asyncio.get_running_loop().run_in_executor(None, self.srv.retriever.embed_many, texts)
            self._slide_vecs = {x.get("id"): v for x, v in zip(slides, vecs)}

    def on_photo(self, sess: Session, pid: str) -> None:
        self.spawn(self.photo(sess, pid))

    async def photo(self, sess: Session, pid: str) -> None:
        t0 = time.monotonic()
        slides = (self.pack or {}).get("slides") or []
        self.log("photo", pid=pid)
        if not slides:   # a pack without slides: the normal explanation
            self.srv.agent.explain_photo(pid)
            return
        sess.update_photo(pid, status="reading", demo=True)
        state = {"shown": None}
        self.spawn(self.read(sess, pid, slides, state, t0))
        while state["shown"] is None and time.monotonic() - t0 < self.PHOTO_WAIT_S:
            await asyncio.sleep(0.05)
        if state["shown"] is None:
            self.show(sess, pid, self.default_slide(slides), "timeout", state, t0)

    async def read(self, sess: Session, pid: str, slides: list, state: dict, t0: float) -> None:
        from .agent import READ_PROMPTS
        from .llm import LLMError, image_part
        agent, text, tried, stats = self.srv.agent, "", 0, {}
        vec_at = [0]
        try:
            jpeg = await asyncio.get_running_loop().run_in_executor(None, sess.photo_bytes, pid)
            msgs = [{"role": "user", "content": [{"type": "text", "text": READ_PROMPTS.get(agent.setting, READ_PROMPTS["auto"])},
                                                 image_part(jpeg)]}]
            async for d in self.srv.llm.stream(msgs, model="fast", effort="low", max_tokens=3000, think=300,
                                               timeout=120, stats=stats):
                text += d
                if state["shown"] is None and len(text) - tried >= 24:
                    tried = len(text)
                    m = await self.match(text, slides, False, vec_at)
                    if m is not None:
                        self.show(sess, pid, m[0], "read", state, t0, score=m[1])
            self.log("photo_read", pid=pid, after_s=round(time.monotonic() - t0, 2), chars=len(text),
                     first_s=stats.get("first"), model_s=stats.get("total"))
        except (LLMError, OSError) as exc:
            self.log("photo_read_failed", pid=pid, after_s=round(time.monotonic() - t0, 2), error=str(exc)[:160])
            if state["shown"] is None:
                self.show(sess, pid, self.default_slide(slides), "fallback", state, t0)
            if not text.strip():
                sess.update_photo(pid, status="done", more_error="The slide couldn't be read this time.")
                self.log("photo_more", pid=pid, after_s=round(time.monotonic() - t0, 2), ok=False)
                return
        if state["shown"] is None:
            m = await self.match(text, slides, True, vec_at)
            self.show(sess, pid, m[0] if m else self.default_slide(slides), "read" if m else "fallback", state, t0,
                      score=m[1] if m else None)
        sess.update_photo(pid, slide_text=text.strip(), status="explaining")
        task = agent.explain_photo(pid, more=True)   # the live explanation, under "More detail"
        try:
            await task
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
        p = sess.photo(pid) or {}
        if p.get("status") in ("reading", "explaining"):
            sess.update_photo(pid, status="done", more_error=p.get("more_error") or "No more detail this time.")
        self.log("photo_more", pid=pid, after_s=round(time.monotonic() - t0, 2), ok=bool(p.get("more")))

    async def match(self, text: str, slides: list, final: bool, vec_at: list) -> tuple | None:
        """The slide the read names, as (slide, score), or None. The words of the slide's question (its big title)
        found in the text count most, then its keywords, then the embedding similarity of the text to the slide's
        question and keywords. It needs a clear winner over the other slides."""
        low, words = text.lower(), _words(text)
        rows = []
        for sl in slides:
            qw = _words(sl.get("question", ""))
            q = len(qw & words) / max(1, len(qw))
            hits = sum(1 for k in sl.get("keywords") or [] if str(k).strip() and str(k).lower() in low)
            rows.append({"slide": sl, "q": q, "k": min(1.0, hits / 2), "e": 0.0})
        if self._slide_vecs and (final or len(text) - vec_at[0] >= 150):
            vec_at[0] = len(text)
            v = await self.srv.agent.embed(text[:1500])
            if v is not None:
                for r in rows:
                    sv = self._slide_vecs.get(r["slide"].get("id"))
                    r["e"] = max(0.0, min(1.0, (float(v @ sv) - 0.55) / 0.3)) if sv is not None else 0.0
        for r in rows:
            r["s"] = 0.55 * r["q"] + 0.3 * r["k"] + 0.15 * r["e"]
        rows.sort(key=lambda r: -r["s"])
        best, second = rows[0], (rows[1]["s"] if len(rows) > 1 else 0.0)
        need, margin = (0.3, 0.1) if final else (0.55, 0.15)
        if best["s"] >= need and best["s"] - second >= margin:
            return best["slide"], round(best["s"], 3)
        return None

    def show(self, sess: Session, pid: str, slide: dict, how: str, state: dict, t0: float, score=None) -> None:
        """The slide's prepared contribution and questions, on the photo and as question cards."""
        photo = sess.photo(pid)
        if state["shown"] is not None or photo is None:
            return
        state["shown"] = slide.get("id") or "slide"
        after = round(time.monotonic() - t0, 2)
        refs, qs = self.refs(slide.get("refs")), self.questions(slide)
        sess.update_photo(pid, prepared={"slide": slide.get("id"), "question": slide.get("question", ""), "match": how,
                                         "score": score, "after_s": after},
                          explanation=str(slide.get("contribution", "")).strip(), questions=[q["q"] for q in qs],
                          refs=refs, error="")
        have = {c["title"].strip().lower() for c in sess.cards}
        for q in reversed(qs):   # the first question is added last: it becomes "Ask next"
            if q["q"].lower() not in have:
                sess.add_card("question", q["q"], q["why"], t=photo["t"], refs=refs[:2], photo_id=pid, tier="prepared")
        self.log("photo_prepared", pid=pid, slide=slide.get("id"), match=how, after_s=after, score=score)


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
        self.prep = None                       # prep.Prep being prepared for the next session (files, note, brief)
        self._brief_task: asyncio.Task | None = None
        self.bank = None                       # speakers.VoiceBank (loaded with the first session)
        self.tracker = None                    # speakers.SpeakerTracker of the current session
        self.spk_pool = ThreadPoolExecutor(1, thread_name_prefix="speakers")   # one thread: lines stay in order
        self.lexicon = None                    # lexicon.Lexicon: the dictionary of terms from the local context
        self.fixer = None                      # lexicon.TermFixer: the smart pass over lines with suspect words
        self.lexicon_n = 0                     # its size, for the state
        self.demo = StageDemo(self)            # the stage demo (stage/pack.json)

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
        prep = self.current_prep()
        return {"server": {"version": __version__, "urls": self.urls},
                "session": dict(s.to_json(), notes=s.notes, topic=self.agent.topic, speakers=s.speakers,
                                streams=sorted({g.get("source", "laptop") for g in s.segments})) if s else None,
                "prep": prep.to_json() if prep else self.empty_prep(),
                "voices": self.bank.people() if self.bank else [],
                "sources": sources,
                "demo": self.demo.state_json(),
                "asr": {"source": self.settings.get("asr_source", "both"), "ready": asr_mod._RECOGNIZER is not None,
                        "off": NO_ASR,
                        "lag_s": round(max((a.lag_s for a in asrs), default=0.0), 1),
                        "error": next((a.error for a in asrs if a.error), "")},
                "agent": {"backend": self.llm.name, "deep": self.llm.model("deep"), "fast": self.llm.model("fast"),
                          "profile": config.PROFILE_NAME, "reachable": self.llm.reachable, "busy": self.llm.busy,
                          "setting": getattr(self.agent, "setting", "") or (s.kind if s else ""),
                          "setting_source": getattr(self.agent, "setting_source", ""),
                          "name_hints": getattr(self.agent, "name_hints", {}) or {},
                          "dictionary": self.lexicon_n,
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
    async def start_session(self, title: str | None, kind: str, demo_prep=None) -> Session:
        """demo_prep: the stage demo's prep (its canned brief). The session then goes into DEMO_DIR, takes no audio
        and loads no speech model; the user's pending prep stays pending."""
        async with self.busy_starting:
            if self.session and self.session.live:
                return self.session
            loop = asyncio.get_running_loop()
            demo = demo_prep is not None
            listen = not (NO_ASR or demo)   # speech recognition, the laptop mic and the speaker tracker
            if listen:
                await loop.run_in_executor(None, LiveASR(lambda raw: None, lambda t, s: None).load)   # the model, once
            if not self.retriever.ready:
                loop.run_in_executor(None, self._load_context)
            if listen and self.settings.get("translate", True) and translate.LocalTranslator.available():
                loop.run_in_executor(None, translate.local().load)
            prep = demo_prep if demo else self.prep
            if prep is not None:
                title = title or prep.title or ((prep.brief or {}).get("title") if prep.brief else None)
                kind = kind if kind and kind != "auto" else (prep.kind or "auto")
            sess = Session.create(title, kind or "auto", root=DEMO_DIR if demo else None)
            if demo:
                sess.demo = True
                sess.write_meta()
            sess.listeners.append(self.broadcast)
            self.session, self._unload_at, self.streams = sess, 0.0, {}
            self.recent = [s for s in self.recent if s is not sess][-3:] + [sess]
            self.agent.attach(sess)
            self.tracker = None
            if listen and self.settings.get("live_speakers", True):
                try:
                    self.tracker = await loop.run_in_executor(self.spk_pool, self._new_tracker, sess.id)
                except Exception as exc:
                    self.agent.note = f"speaker recognition off: {str(exc)[:120]}"
            if listen:   # the dictionary corrects what the recogniser heard (brief and files merged in: cheap, cached)
                self.agent.spawn(self.ensure_lexicon(prep, rebuild=prep is not None, reset=True))
            if prep is None or demo:
                self.retriever.files = None   # files of an earlier session
            if prep is not None:   # the prepared brief and files belong to this session now
                if not demo:
                    self.prep = None
                sess.prep_obj = prep
                await loop.run_in_executor(None, prep.save, sess.folder / "prep")
                if prep.brief:
                    self.attach_brief(sess, prep)
            self.mic = LaptopMic(self._on_laptop_pcm)
            if listen and self.settings.get("laptop_mic", True):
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

    async def ensure_lexicon(self, prep=None, rebuild: bool = False, reset: bool = False):
        """The dictionary: terms from the papers, earlier meetings, the brief and the files, plus the user's own."""
        try:
            from .lexicon import Lexicon, TermFixer
        except ImportError:
            return None
        loop = asyncio.get_running_loop()
        if self.lexicon is None:
            folder = config.LOG_DIR / "profiles" / (config.PROFILE_NAME or "default") / "lexicon"
            self.lexicon = await loop.run_in_executor(None, Lexicon, folder)
            self.fixer = TermFixer(self.llm, self.lexicon)
            rebuild = True
        if reset:   # a new session: the fixer's sense of how technical the talk is starts over
            self.fixer.reset()
        if rebuild and await self.context_ready():
            try:
                await loop.run_in_executor(None, self.lexicon.build, self.retriever, prep)
            except Exception as exc:
                self.agent.note = f"dictionary: {str(exc)[:120]}"
        self.lexicon_n = len(await loop.run_in_executor(None, self.lexicon.terms))
        return self.lexicon

    async def fix_terms(self, sess: Session, seg: dict) -> None:
        """Words the recogniser probably got wrong, checked against the dictionary by the fast model."""
        if self.fixer is None or not self.settings.get("term_fixes", True) or seg.get("hidden") or seg.get("bg"):
            return
        machine = next((m for m in reversed(sess.machine) if m.get("id") == seg["id"]), None)
        i = sess.segments.index(seg) if seg in sess.segments else len(sess.segments)
        context = [g for g in sess.segments[max(0, i - 6):i] if not g.get("hidden") and not g.get("bg")]
        brief = sess.prep or {}
        if getattr(self, "_fix_lock", None) is None:
            self._fix_lock = asyncio.Lock()
        try:
            async with self._fix_lock:   # one line at a time, in order: the fixer follows the conversation
                fixes = await self.fixer.check(seg, machine, context, tuple(brief.get("terms") or ()) + tuple(brief.get("people") or ()))
        except Exception as exc:
            self.agent.note = f"term fixes: {str(exc)[:120]}"
            return
        cur = sess.segment(seg["id"])
        if not fixes or cur is None:
            return
        sure = [f for f in fixes if float(f.get("conf", 0)) >= float(self.settings.get("term_fix_auto", 0.85))]
        if sure:
            sess.autofix_segment(seg["id"], sure)
            self.queue_translation(sess, cur)
        for f in fixes:
            if f in sure or not f.get("from") or not f.get("to"):
                continue
            sess.add_card("fix", f"{f['from'].strip()} → {f['to'].strip()}", f.get("why", ""), t=seg["start"],
                          segment_ids=[seg["id"]], fix={"from": f["from"].strip(), "to": f["to"].strip()}, tier="fast")

    async def context_ready(self) -> bool:
        if not self.retriever.ready:
            await asyncio.get_running_loop().run_in_executor(None, self._load_context)
        return self.retriever.ready

    # ---------------------------------------------------------------- speakers
    def _new_tracker(self, session_id: str):     # speaker thread
        from . import speakers
        if self.bank is None:
            self.bank = speakers.VoiceBank(config.VOICEBANK_DIR)
        return speakers.SpeakerTracker(self.bank, session_id)

    async def _speaker_then_agent(self, sess: Session, seg: dict, samples) -> None:
        tr = self.tracker
        if tr is not None and samples is not None and sess is self.session:
            try:
                r = await asyncio.get_running_loop().run_in_executor(
                    self.spk_pool, tr.assign, seg["id"], samples, seg["source"], seg["start"], seg["end"])
                sess.set_segment_speaker(seg["id"], r.get("spk") or "", r.get("name") or "")
                for sid, (spk, name) in (r.get("changed") or {}).items():   # earlier lines of a voice just recognised
                    sess.set_segment_speaker(sid, spk or "", name or "")
                sess.speakers = tr.clusters()
                if r.get("background"):
                    self.mark_bg(sess, [seg["id"]], True)
            except Exception as exc:
                self.agent.note = f"speaker recognition: {str(exc)[:120]}"
        if not seg.get("hidden"):
            self.agent.on_segment(seg)

    async def relabel(self, sess: Session, labels: dict | None = None) -> int:
        tr = self.tracker
        if tr is None:
            return 0
        loop = asyncio.get_running_loop()
        if labels is None:
            labels = await loop.run_in_executor(self.spk_pool, tr.relabel_all)
        n = 0
        for sid, (spk, name) in labels.items():
            seg = sess.segment(sid)
            if seg is not None and (seg.get("spk") != spk or seg.get("speaker") != (name or "")):
                sess.set_segment_speaker(sid, spk, name or "")
                n += 1
        sess.speakers = tr.clusters()
        await loop.run_in_executor(self.spk_pool, self.save_speakers, sess)
        self.broadcast({"type": "state"})
        return n

    def mark_bg(self, sess: Session, sids: list, bg: bool) -> None:
        for sid in sids:
            seg = sess.segment(sid)
            if seg is not None and bool(seg.get("bg")) != bg:
                seg["bg"] = bg
                sess.changed()
                sess.emit({"type": "segment", "segment": seg})

    def save_speakers(self, sess: Session) -> None:
        if self.tracker is not None and sess is self.session:
            (sess.folder / "live").mkdir(exist_ok=True)
            self.tracker.save(sess.folder / "live" / "speakers.json")

    # ---------------------------------------------------------------- prep (files and a note before the meeting)
    _EMPTY_PREP = None

    def empty_prep(self) -> dict:
        if Server._EMPTY_PREP is None:
            from .prep import Prep
            Server._EMPTY_PREP = Prep().to_json()
        return Server._EMPTY_PREP

    def current_prep(self):
        s = self.session
        if s is not None and s.live and getattr(s, "prep_obj", None) is not None:
            return s.prep_obj
        return self.prep

    def editable_prep(self):
        p = self.current_prep()
        if p is None:
            from .prep import Prep
            p = self.prep = Prep()
            if self.session is not None and self.session.live:   # files given during a session belong to it
                self.session.prep_obj, self.prep = p, None
        return p

    def schedule_brief(self, prep, delay: float = 1.5) -> None:
        if self._brief_task and not self._brief_task.done():
            self._brief_task.cancel()
        self._brief_task = self.agent.spawn(self._build_brief(prep, delay))

    async def _build_brief(self, prep, delay: float) -> None:
        from . import prep as prep_mod
        await asyncio.sleep(delay)
        try:
            if not await self.context_ready():
                raise RuntimeError("the local context isn't loaded")
            await self.file_corpus(prep)
            await prep_mod.build_brief(self.llm, self.retriever, prep,
                                       notify=lambda p: self.broadcast({"type": "prep", "prep": p.to_json()}))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            prep.status, prep.error = "error", str(exc)[:300]
        self.broadcast({"type": "prep", "prep": prep.to_json()})
        self.broadcast({"type": "state"})
        if prep.brief and self.lexicon is not None:   # the brief's terms and the files join the dictionary
            self.agent.spawn(self.ensure_lexicon(prep, rebuild=True))
        sess = self.session
        if prep.brief and sess is not None and sess.live and getattr(sess, "prep_obj", None) is prep:
            await asyncio.get_running_loop().run_in_executor(None, prep.save, sess.folder / "prep")
            self.attach_brief(sess, prep)

    async def file_corpus(self, prep) -> None:
        """Embed the prep's files (once per file) and let every search include them."""
        if await self.context_ready():
            self.retriever.files = await asyncio.get_running_loop().run_in_executor(None, prep.corpus, self.retriever)

    async def read_image_file(self, prep, fid: str) -> None:
        """An image given as a file (a board, a slide, a page): the vision model writes down what it shows."""
        from .agent import SLIDE_READ
        from .llm import image_part
        data = prep.file_bytes(fid)
        if not data or not await self.agent.ready():
            return
        try:
            text = await self.llm.chat([{"role": "user", "content": [{"type": "text", "text": SLIDE_READ}, image_part(data)]}],
                                       model="fast", effort="low", max_tokens=4000, think=800, timeout=300)
            prep.set_text(fid, text.strip())
        except Exception as exc:
            prep.error = f"couldn't read the image: {str(exc)[:160]}"
        self.broadcast({"type": "prep", "prep": prep.to_json()})
        self.schedule_brief(prep, 0.3)

    def attach_brief(self, sess: Session, prep) -> None:
        sess.prep = prep.brief
        sess.changed()
        self.agent.set_prep(prep.brief)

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
        if self.tracker is not None:
            await loop.run_in_executor(self.spk_pool, self.save_speakers, sess)
        self.broadcast({"type": "state"})
        self._unload_at = time.time() + 600
        self.agent.spawn(self._after(sess))
        return sess

    async def _after(self, sess: Session) -> None:
        if sess.demo:   # a rehearsal: no notes, no speaker pass
            return
        try:
            await self.agent.summary(sess)
        except Exception:
            pass
        if self.settings.get("postprocess", True) and not NO_ASR:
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
        if not self.transcribes(name) or NO_ASR or (self.session is not None and self.session.demo):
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
        samples = raw.pop("samples", None)   # the line's audio (float32, 16 kHz): for the speaker tracker
        if samples is not None and len(samples):
            db = float(20 * np.log10(float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) + 1e-9))
            ref = [g["db"] for g in sess.segments[-40:] if g.get("source") == name and g.get("db") is not None
                   and not g.get("bg") and not g.get("faint")]
            raw["db"] = round(db, 1)
            raw["faint"] = len(ref) >= 5 and db < float(np.median(ref)) - 12
        seg = sess.add_segment(raw, name)
        if not seg.get("hidden"):
            self.queue_translation(sess, seg)
        if not seg.get("hidden"):
            self.agent.spawn(self.fix_terms(sess, seg))
        if self.tracker is not None and not seg.get("hidden"):
            self.agent.spawn(self._speaker_then_agent(sess, seg, samples))
        elif not seg.get("hidden"):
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
        local = ip is not None and ip.is_loopback and not config.PUBLIC
        if config.PUBLIC and request.path in ("/", "/favicon.ico") and not request.query.get("t"):
            return web.Response(text="Meetings Live: open the link with its ?t= token.", status=401)
        if not local:
            if not self.lan and not config.PUBLIC and not (ip and (ip in TAILNET4 or ip in TAILNET6)):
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
        r.add_get("/api/agent-sessions/search", self.h_agent_sessions_search)
        r.add_post("/api/agent-sessions/ask", self.h_agent_sessions_ask)
        r.add_post("/api/agent-sessions/index", self.h_agent_sessions_index)
        r.add_get("/api/sessions", self.h_sessions)
        r.add_get("/api/sessions/{sid}", self.h_session_view)
        r.add_get("/api/explore", self.h_explore)
        r.add_post("/api/prep/context", self.h_prep_context)
        r.add_get("/api/lexicon", self.h_lexicon)
        r.add_post("/api/lexicon", self.h_lexicon_add)
        r.add_delete("/api/lexicon/{term}", self.h_lexicon_delete)
        r.add_post("/api/prep", self.h_prep)
        r.add_post("/api/prep/file", self.h_prep_file)
        r.add_delete("/api/prep/file/{fid}", self.h_prep_file_delete)
        r.add_post("/api/speaker", self.h_speaker)
        r.add_post("/api/speaker/forget", self.h_speaker_forget)
        r.add_post("/api/demo/start", self.h_demo_start)
        r.add_post("/api/demo/reset", self.h_demo_reset)
        r.add_get("/api/demo", self.h_demo)
        r.add_post("/api/demo/next", self.h_demo_next)
        r.add_post("/api/demo/me", self.h_demo_me)
        r.add_post("/api/demo/photo", self.h_demo_photo)
        r.add_get("/stage/{file}", self.h_stage_file)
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
            kind = str(b.get("kind") or "auto")
            note = str(b.get("note") or "").strip()
            if note and not (self.session and self.session.live):   # Start pressed before the note was posted
                p = self.editable_prep()
                if p.note != note:
                    p.note = note
                    self.schedule_brief(p, 0.1)
            if kind == "lecture" and request.headers.get("User-Agent", "").startswith(("okhttp", "Dalvik", "Java")):
                kind = "auto"   # older phone apps always said "lecture"
            sess = await self.start_session(b.get("title"), kind)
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
        if sess.demo:   # the demo's conversation is scripted: a phone app that streams its microphone is not heard
            while await request.content.read(1 << 16):
                pass
            return web.json_response({"received_s": 0.0, "demo": True})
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
        if sess.demo:   # the prepared contribution for the slide within seconds, the live explanation after it
            self.demo.on_photo(sess, photo["id"])
        elif self.settings.get("auto_photos", True):
            self.agent.explain_photo(photo["id"])
        return web.json_response({"photo": photo})

    async def h_explain(self, request):
        sess = self.session
        pid = request.match_info["pid"]
        if not sess or sess.photo(pid) is None:
            return web.json_response({"error": "photo", "detail": "no such photo in this session"}, status=404)
        if sess.photo(pid).get("prepared"):   # a demo photo: its prepared part stays, the live part is redone
            if sess.photo(pid)["status"] not in ("reading", "explaining"):
                sess.update_photo(pid, status="explaining", more="", more_questions=[], more_refs=[], more_error="")
                self.agent.explain_photo(pid, more=True)
        elif sess.photo(pid)["status"] not in ("reading", "explaining"):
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
            self.agent.ask(str(b["prompt"]).strip(), deep=bool(b.get("deep")))
        else:
            self.agent.start_digest()
        return web.json_response({}, status=202)

    async def h_edit(self, request):
        sess = self.session
        b = await self.body(request)
        before = (sess.segment(request.match_info["sid"]) or {}).get("text", "") if sess else ""
        seg = sess.edit_segment(request.match_info["sid"], str(b.get("text", ""))) if sess else None
        if seg is None:
            return web.json_response({"error": "segment"}, status=404)
        self.queue_translation(sess, seg)
        if self.lexicon is not None and before and before != seg["text"]:   # the user's corrections teach the dictionary
            learned = await asyncio.get_running_loop().run_in_executor(None, self.lexicon.learn_from_edit, before, seg["text"])
            if learned:
                return web.json_response({"segment": seg, "learned": learned})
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
        fix = card.get("fix") or {}
        if status == "accepted" and card.get("kind") == "fix" and self.lexicon is not None and fix.get("to"):
            # an accepted fix is a mishearing worth remembering: next time it's a sure match
            await asyncio.get_running_loop().run_in_executor(
                None, lambda: self.lexicon.add(fix["to"], [fix["from"]] if fix.get("from") else [], via="card"))
            self.lexicon_n = len(self.lexicon)
        return web.json_response({"card": card})

    async def h_photo_file(self, request):
        sid, name = request.match_info["session"], request.match_info["file"]
        if not SAFE.match(sid) or not SAFE.match(name):
            raise web.HTTPNotFound()
        f = config.MEETINGS_DIR / sid / "photos" / name
        if not f.is_file():
            f = DEMO_DIR / sid / "photos" / name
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

    # ---------------------------------------------------------------- earlier sessions, explore, add context
    @staticmethod
    def meeting_record(folder: Path) -> dict | None:
        """An earlier meeting or session: its metadata, transcript lines, cards, photos and notes."""
        meta = read_json(folder / "meeting.json", None)
        if not isinstance(meta, dict):
            return None
        segs = read_json(folder / "live" / "segments.json", None)
        lines = []
        if isinstance(segs, list):
            lines = [{"t": g["start"], "end": g["end"], "speaker": g.get("speaker") or "", "text": g["text"],
                      "en": g.get("en") or ""} for g in segs if not g.get("hidden") and not g.get("bg")]
        elif (folder / "transcript.srt").exists():
            for block in re.split(r"\n\s*\n", (folder / "transcript.srt").read_text(errors="replace").strip()):
                rows = block.strip().splitlines()
                m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", rows[1] if len(rows) > 1 else "")
                if not m:
                    continue
                t0 = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000
                t1 = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8]) / 1000
                text = " ".join(rows[2:]).strip()
                who, _, rest = text.partition(": ")
                speaker, text = (who, rest) if rest and len(who) < 30 else ("", text)
                lines.append({"t": t0, "end": t1, "speaker": speaker, "text": text, "en": ""})
        summary = ""
        for name in ("notes/summary.md", "summary.md"):
            if (folder / name).exists():
                summary = (folder / name).read_text(errors="replace")
                break
        return {"id": folder.name, "title": meta.get("title") or folder.name, "start": meta.get("start", ""),
                "kind": meta.get("kind", ""), "source": meta.get("source", ""), "live": bool(meta.get("live")),
                "minutes": round((lines[-1]["end"] if lines else 0) / 60, 1), "lines": lines, "summary": summary,
                "cards": read_json(folder / "live" / "cards.json", []), "photos": read_json(folder / "live" / "photos.json", []),
                "brief": (read_json(folder / "prep" / "prep.json", {}) or {}).get("brief")}

    async def h_sessions(self, request):
        def scan():
            out = []
            for d in sorted(config.MEETINGS_DIR.iterdir(), reverse=True) if config.MEETINGS_DIR.is_dir() else []:
                if not d.is_dir() or not (d / "meeting.json").exists():
                    continue
                rec = self.meeting_record(d)
                if rec is None or (not rec["lines"] and not (self.session and d.name == self.session.id)):
                    continue
                first = next((ln["en"] or ln["text"] for ln in rec["lines"] if len((ln["text"] or "").split()) > 5), "")
                out.append({k: rec[k] for k in ("id", "title", "start", "kind", "source", "live", "minutes")}
                           | {"summary": bool(rec["summary"]), "lines": len(rec["lines"]), "first": first[:160],
                              "current": bool(self.session and d.name == self.session.id)})
            return out
        return web.json_response({"sessions": await asyncio.get_running_loop().run_in_executor(None, scan)})

    async def h_session_view(self, request):
        sid = request.match_info["sid"]
        if not SAFE.match(sid) or not (config.MEETINGS_DIR / sid / "meeting.json").exists():
            return web.json_response({"error": "session", "detail": "no such session"}, status=404)
        rec = await asyncio.get_running_loop().run_in_executor(None, self.meeting_record, config.MEETINGS_DIR / sid)
        return web.json_response({"session": rec})

    _CLOUD = None

    def cloud(self) -> list:
        """The words that stand out in the local context (meetings and paper titles), for the explore view."""
        if Server._CLOUD is not None or not self.retriever.ready:
            return Server._CLOUD or []
        from collections import Counter
        from .context import tokens
        texts = [re.sub(r"^task: ", "", d["text"]) for d in (self.retriever.meetings.docs if self.retriever.meetings else [])]
        texts += list({d.get("title") or "" for d in (self.retriever.papers.docs if self.retriever.papers else [])})
        generic = set("""supervisor postdoc collaborator presenter speaker chapter thesis paper papers model models
            simulation simulations result results data work study studies method methods using based also time system
            systems value values group meeting week month first second next would could should need want think start
            question questions answer analysis approach show shows shown different number figure table section case cases
            effect effects general known important small large high higher lower point points part since within
            molecular dynamics window error compare action item response initio good bulk prior task tasks run runs script scripts send check plot plots share draft email
            slide slides note notes update look make take need try give find keep done ready later today tomorrow
            one two three four five six seven eight nine ten half unit file pair block count frame full short bar
            machine roughly whole back read project bound axis last every whether thank something around exactly
            plus pipeline training hour already come least mostly real problem long version review space report shared
            image label setup versus target test near ones gives sense""".split())
        def norm(w):   # plural -> singular, so "membranes" and "membrane" count once
            if len(w) > 4 and w.endswith("ies"):
                return w[:-3] + "y"
            return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "cs", "ous")) else w
        df, tf = Counter(), Counter()
        for t in texts:
            toks = [norm(w) for w in tokens(t) if len(w) > 3 and not w.isdigit() and "'" not in w]
            grams = [w for w in toks if w not in generic]
            grams += [f"{x} {y}" for x, y in zip(toks, toks[1:]) if x != y and x not in generic and y not in generic]
            tf.update(grams)
            df.update(set(grams))
        n = max(1, len(texts))
        def phrase(g):   # a real phrase, not two words that happen to meet: it carries a good part of its words
            x, y = g.split()
            return tf[g] >= 0.2 * min(tf[x] or 1, tf[y] or 1)
        # domain words only: a term must also occur in the papers, but not in most of them ("exactly", "around")
        pdf = Counter()
        chunks = [d["text"] for d in (self.retriever.papers.docs if self.retriever.papers else [])]
        for t in chunks:
            toks = [norm(w) for w in tokens(t) if len(w) > 3 and "'" not in w]
            pdf.update(set(toks) | {f"{x} {y}" for x, y in zip(toks, toks[1:])})
        cap = max(20, 0.12 * len(chunks))
        npc = max(1, len(chunks))
        def domain(g):   # research vocabulary: about as common in the papers as in the talk (fillers aren't)
            if " " in g:
                return pdf[g] >= 1
            return 3 <= pdf[g] <= cap and (pdf[g] / npc) / (df[g] / n) >= 1.0
        score = {g: c * np.log(1 + n / df[g]) * (1.8 if " " in g else 1.0) for g, c in tf.items()
                 if df[g] >= 2 and (" " not in g or phrase(g)) and (not chunks or domain(g))}
        for g in [g for g in score if " " in g]:   # a word that mostly appears inside a phrase: keep the phrase
            for w in g.split():
                if w in score and tf[w] < 1.6 * tf[g]:
                    score[w] = 0.0
        top = sorted(((v, g) for g, v in score.items() if v > 0), reverse=True)[:48]
        hi = top[0][0] if top else 1.0
        Server._CLOUD = [{"term": g, "weight": round(float(w / hi), 3)} for w, g in top]
        return Server._CLOUD

    async def h_explore(self, request):
        q = request.query.get("q", "").strip()
        if not await self.context_ready():
            return web.json_response({"error": "context", "detail": self.retriever.error or "context not loaded"}, status=503)
        r = self.retriever
        counts = {"papers": len(r.papers.docs) if r.papers else 0, "meetings": len(r.meetings.docs) if r.meetings else 0,
                  "files": len(r.files.docs) if r.files else 0}
        if not q:
            cloud = await asyncio.get_running_loop().run_in_executor(None, self.cloud)
            return web.json_response({"cloud": cloud, "counts": counts, "items": []})
        docs = await asyncio.get_running_loop().run_in_executor(None, lambda: r.search(q, 8, 6, None, 4))
        items = [dict(as_ref(d, 400), title=d.get("title", ""), score=d.get("score")) for d in docs]
        return web.json_response({"items": items, "counts": counts})

    async def h_prep_context(self, request):
        """Add an earlier meeting or a found passage to what the agent knows for this (or the next) session."""
        b = await self.body(request)
        prep = self.editable_prep()
        if b.get("meeting"):
            mid = str(b["meeting"])
            if not SAFE.match(mid) or not (config.MEETINGS_DIR / mid / "meeting.json").exists():
                return web.json_response({"error": "meeting", "detail": "no such meeting"}, status=404)
            rec = await asyncio.get_running_loop().run_in_executor(None, self.meeting_record, config.MEETINGS_DIR / mid)
            body = f"# {rec['title']} ({rec['start'][:10]})\n\n"
            if rec["summary"]:
                body += rec["summary"].strip() + "\n\n## Transcript\n\n"
            body += "\n".join(f"[{clock_s(ln['t'])}] {ln['speaker'] + ': ' if ln['speaker'] else ''}{ln['en'] or ln['text']}"
                              for ln in rec["lines"])
            name = f"Meeting {rec['start'][:10]} {re.sub(r'[^A-Za-z0-9 ,.-]+', ' ', rec['title'])[:60].strip()}.md"
        elif isinstance(b.get("ref"), dict):
            ref = b["ref"]
            label = str(ref.get("label", "reference"))[:80]
            body = f"# {label}\n{ref.get('title') or ''}\n{('doi: ' + ref['doi']) if ref.get('doi') else ''}\n\n{ref.get('text', '')}"
            name = f"Ref {re.sub(r'[^A-Za-z0-9 ,.-]+', ' ', label)[:60].strip()}.md"
        else:
            return web.json_response({"error": "args", "detail": "give meeting or ref"}, status=400)
        f = await asyncio.get_running_loop().run_in_executor(None, prep.add_file, body.encode(), name)
        self.agent.spawn(self.file_corpus(prep))
        self.schedule_brief(prep)
        self.broadcast({"type": "prep", "prep": prep.to_json()})
        return web.json_response({"file": f, "prep": prep.to_json()})

    # ---------------------------------------------------------------- the user's coding-agent sessions (sessions.py)
    def _agent_index(self):
        from . import sessions as agent_sessions
        return agent_sessions.get_index(None, model=self.retriever.model if self.retriever.ready else None)

    async def h_agent_sessions_search(self, request):
        from . import sessions as agent_sessions
        q = request.query.get("q", "").strip()
        try:
            k = max(1, min(20, int(request.query.get("k", "5"))))
        except ValueError:
            k = 5
        if not q:
            return web.json_response({"hits": []})
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._agent_index)
        hits = await loop.run_in_executor(None, agent_sessions.search, q, k)
        return web.json_response({"hits": hits})

    async def h_agent_sessions_ask(self, request):
        from . import sessions as agent_sessions
        b = await self.body(request)
        sid, question = str(b.get("id", "")).strip(), str(b.get("question", "")).strip()
        mode = b.get("mode") if b.get("mode") in ("auto", "read", "resume") else "auto"
        if not sid or not question:
            return web.json_response({"error": "args", "detail": "id and question are required"}, status=400)
        await asyncio.get_running_loop().run_in_executor(None, self._agent_index)
        return web.json_response(await agent_sessions.ask(sid, question, mode=mode, llm=self.llm))

    async def h_agent_sessions_index(self, request):
        from . import sessions as agent_sessions
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._agent_index)
        return web.json_response(await loop.run_in_executor(None, agent_sessions.build))

    # ---------------------------------------------------------------- the dictionary
    async def h_lexicon(self, request):
        lex = await self.ensure_lexicon(self.current_prep())
        if lex is None:
            return web.json_response({"error": "lexicon", "detail": "the dictionary module isn't available"}, status=503)
        terms = await asyncio.get_running_loop().run_in_executor(None, lex.terms)
        self.lexicon_n = len(terms)
        custom = [t for t in terms if t.get("source") == "custom"]
        auto = [t for t in terms if t.get("source") != "custom"]
        return web.json_response({"custom": custom, "auto": len(auto), "sample": auto[:60]})

    async def h_lexicon_add(self, request):
        b = await self.body(request)
        term = re.sub(r"\s+", " ", str(b.get("term", ""))).strip()[:80]
        heard = [str(h).strip()[:80] for h in (b.get("heard") or []) if str(h).strip()][:8]
        lex = await self.ensure_lexicon(self.current_prep())
        if lex is None or not term:
            return web.json_response({"error": "args", "detail": "term is required"}, status=400)
        await asyncio.get_running_loop().run_in_executor(None, lambda: lex.add(term, heard))
        return await self.h_lexicon(request)

    async def h_lexicon_delete(self, request):
        lex = await self.ensure_lexicon(self.current_prep())
        if lex is None:
            return web.json_response({"error": "lexicon"}, status=503)
        await asyncio.get_running_loop().run_in_executor(None, lex.remove, urllib.parse.unquote(request.match_info["term"]))
        return await self.h_lexicon(request)

    async def h_prep(self, request):
        b = await self.body(request)
        prep = self.editable_prep()
        before = (prep.note, prep.kind)
        prep.update(**{k: str(b[k] or "") for k in ("note", "kind", "title") if k in b})
        changed = (prep.note, prep.kind) != before
        if changed or b.get("rebuild") or (prep.brief is None and (prep.note or prep.files) and prep.status != "thinking"):
            self.schedule_brief(prep, 0.3)
        self.broadcast({"type": "prep", "prep": prep.to_json()})
        return web.json_response({"prep": prep.to_json()})

    async def h_prep_file(self, request):
        data = await request.read()
        name = urllib.parse.unquote(request.headers.get("X-Filename", "") or "file.txt")
        name = Path(name).name[:120] or "file.txt"
        if not data:
            return web.json_response({"error": "empty", "detail": "send the file's bytes as the body"}, status=400)
        prep = self.editable_prep()
        prep.status = "reading"
        self.broadcast({"type": "prep", "prep": prep.to_json()})
        try:
            f = await asyncio.get_running_loop().run_in_executor(None, prep.add_file, data, name)
        except Exception as exc:
            prep.status = "error"
            prep.error = f"{name}: {str(exc)[:200]}"
            self.broadcast({"type": "prep", "prep": prep.to_json()})
            return web.json_response({"error": "file", "detail": prep.error}, status=400)
        if f.get("kind") == "image":
            self.agent.spawn(self.read_image_file(prep, f["id"]))
        else:
            self.agent.spawn(self.file_corpus(prep))   # embedding a paper takes ~10 s: start while the note is typed
            self.schedule_brief(prep)
        return web.json_response({"file": f, "prep": prep.to_json()})

    async def h_prep_file_delete(self, request):
        prep = self.current_prep()
        if prep is None:
            return web.json_response({"error": "prep"}, status=404)
        prep.remove_file(request.match_info["fid"])
        self.schedule_brief(prep)
        return web.json_response({"prep": prep.to_json()})

    async def h_speaker(self, request):
        b = await self.body(request)
        sess, tr = self.session, self.tracker
        spk, name = str(b.get("spk", "")).strip(), re.sub(r"\s+", " ", str(b.get("name", ""))).strip()[:60]
        if sess is None or tr is None:
            return web.json_response({"error": "speakers", "detail": "speaker recognition isn't running"}, status=409)
        if spk and "background" in b:   # other people talking nearby: their lines stay out of the agent's view
            bg = bool(b["background"])
            ids = await asyncio.get_running_loop().run_in_executor(self.spk_pool, tr.set_background, spk, bg)
            sess.speakers = tr.clusters()
            self.mark_bg(sess, list(ids or []) or [g["id"] for g in sess.segments if g.get("spk") == spk], bg)
            await asyncio.get_running_loop().run_in_executor(self.spk_pool, self.save_speakers, sess)
            self.broadcast({"type": "state"})
            return web.json_response({"changed": 0, "speakers": sess.speakers})
        if not spk or not name:
            return web.json_response({"error": "args", "detail": "spk and name are required"}, status=400)
        try:
            await asyncio.get_running_loop().run_in_executor(self.spk_pool, tr.name, spk, name)
        except (KeyError, ValueError) as exc:
            return web.json_response({"error": "speaker", "detail": str(exc)[:200]}, status=400)
        n = await self.relabel(sess)
        return web.json_response({"changed": n, "speakers": sess.speakers})

    async def h_speaker_forget(self, request):
        b = await self.body(request)
        name = str(b.get("name", "")).strip()
        if self.bank is None or not name:
            return web.json_response({"error": "args"}, status=400)
        loop = asyncio.get_running_loop()
        if self.tracker is not None and self.session is not None:
            labels = await loop.run_in_executor(self.spk_pool, self.tracker.forget, name)
            n = await self.relabel(self.session, labels)
        else:
            await loop.run_in_executor(self.spk_pool, self.bank.remove, name)
            n = 0
        self.broadcast({"type": "state"})
        return web.json_response({"changed": n})

    # ---------------------------------------------------------------- the stage demo
    async def h_demo_start(self, request):
        b = await self.body(request)
        s = self.session
        if s is not None and s.live and not s.demo:
            if not b.get("force"):
                return web.json_response({"error": "recording", "detail": "A session is recording. Stop it first."},
                                         status=409)
            await self.stop_session()
        try:
            sess = await self.demo.start()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": "pack", "detail": f"stage/pack.json: {str(exc)[:300]}"}, status=500)
        return web.json_response({"session": sess.to_json(), "demo": self.demo.info()})

    async def h_demo_reset(self, request):
        s = self.session
        if s is not None and s.live and not s.demo:
            return web.json_response({"error": "recording", "detail": "A session is recording; the demo isn't running."},
                                     status=409)
        await self.demo.reset()
        return web.json_response({"demo": self.demo.info()})

    async def h_demo(self, request):
        return web.json_response(self.demo.info())

    async def h_demo_photo(self, request):
        """The stage fallback (P key): the phone's photo didn't make it, so use the stored photo of the slide."""
        sess = self.session
        f = STAGE_DIR / "backup-photo.jpg"
        if sess is None or not sess.demo or not sess.live or not f.is_file():
            return web.json_response({"error": "demo", "detail": "no demo running, or no stage/backup-photo.jpg"}, status=409)
        photo = sess.add_photo(f.read_bytes(), time.time(), "phone")
        self.demo.log("backup_photo")
        self.demo.on_photo(sess, photo["id"])
        return web.json_response({"photo": photo})

    async def h_demo_next(self, request):
        return web.json_response({"next": self.demo.next(), "demo": self.demo.info()})

    async def h_demo_me(self, request):
        """stage/ear.py: what the presenter says at the cue (partial or a finished sentence)."""
        body = await request.json()
        return web.json_response({"ok": self.demo.me(str(body.get("text") or ""), bool(body.get("final")))})

    async def h_stage_file(self, request):
        """The demo's slides (stage/slide-*.html) and their pictures, so any screen can open them."""
        name = request.match_info["file"]
        f = STAGE_DIR / name
        if not SAFE.match(name) or name.startswith(".") or f.suffix.lower() not in (
                ".html", ".png", ".jpg", ".jpeg", ".svg", ".css", ".woff2", ".mp3", ".wav", ".ogg") or not f.is_file():
            raise web.HTTPNotFound()
        audio = f.suffix.lower() in (".mp3", ".wav", ".ogg")   # voice clips: cached, so they start at once
        return web.FileResponse(f, headers={"Cache-Control": "max-age=600" if audio else "no-store"})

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
