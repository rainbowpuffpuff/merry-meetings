"""One live session = one meeting folder that the Meetings app reads (layout in CONTRACT.md). Everything happens on
the server's event loop thread, except the WAV writers, which have their own lock."""
from __future__ import annotations

import difflib
import re
import time
from datetime import datetime
from pathlib import Path

from . import config
from .translate import detect_lang
from .util import GrowingWav, clock, read_json, touch, write_json


KINDS = ("auto", "talk", "meeting", "explain", "chat", "lecture")
KIND_NAMES = {"auto": "Session", "talk": "Talk", "meeting": "Meeting", "explain": "Explanation", "chat": "Conversation",
              "lecture": "Lecture"}


class Session:
    def __init__(self, folder: Path, title: str, kind: str, started_at: float):
        self.folder, self.id = folder, folder.name
        self.title, self.kind, self.started_at = title, kind, started_at
        self.live = True
        self.audio_name = "laptop.wav"
        self.segments: list = []   # public Segment dicts (with edits)
        self.machine: list = []    # what Parakeet heard, with tokens and times (transcript_parakeet.json)
        self.photos: list = []
        self.cards: list = []
        self.listeners: list = []
        self.dirty = False
        self.wavs: dict = {"laptop": GrowingWav(folder / "laptop.wav")}   # one WAV per audio stream
        self.notes = ""            # the agent's running notes
        self.speakers: dict = {}   # cluster id -> {"name", "known", "score", "n"} (speakers.SpeakerTracker fills it)
        self.prep: dict | None = None   # the brief prepared before the session (prep.py), if any
        self.demo = False          # a stage demo (server.StageDemo): scripted lines, no microphone, prepared fallbacks

    # ---------------------------------------------------------------- create / meta
    @classmethod
    def create(cls, title: str | None = None, kind: str = "auto", root: Path | None = None) -> "Session":
        """root: the folder the session goes into (default config.MEETINGS_DIR; the stage demo keeps its own)."""
        now = datetime.now()
        base = now.strftime("%Y-%m-%d-%H%M")
        root = Path(root) if root is not None else config.MEETINGS_DIR
        folder, n = root / base, 2
        while folder.exists():
            folder, n = root / f"{base}-{n}", n + 1
        (folder / "live").mkdir(parents=True)
        (folder / "photos").mkdir()
        kind = kind if kind in KINDS else "auto"
        title = (title or "").strip() or f"{KIND_NAMES[kind]}, {now.day} {now:%b} {now:%H:%M}"
        s = cls(folder, title, kind, time.time())
        s.write_meta()
        s.dirty = True
        s.flush()
        return s

    def write_meta(self) -> None:
        write_json(self.folder / "meeting.json", {
            "title": self.title, "start": datetime.fromtimestamp(self.started_at).strftime("%Y-%m-%dT%H:%M:%S"),
            "live": self.live, "source": "meetings-live", "kind": self.kind, "audio": self.audio_name}
            | ({"demo": True} if self.demo else {}))

    def to_json(self) -> dict:
        return ({"id": self.id, "folder": str(self.folder), "title": self.title, "kind": self.kind,
                "started_at": self.started_at, "elapsed": round(self.elapsed, 1), "live": self.live}
                | ({"demo": True} if self.demo else {}))

    @property
    def elapsed(self) -> float:
        return (time.time() - self.started_at) if self.live else (self.segments[-1]["end"] if self.segments else 0.0)

    def t_of(self, epoch: float) -> float:
        return round(max(0.0, epoch - self.started_at), 2)

    def set_title(self, title: str) -> None:
        self.title = title.strip() or self.title
        self.write_meta()
        self.emit({"type": "state"})

    # ---------------------------------------------------------------- events / saving
    def emit(self, event: dict) -> None:
        for cb in list(self.listeners):
            try:
                cb(event)
            except Exception:
                pass

    def changed(self) -> None:
        self.dirty = True

    def flush(self) -> None:
        if not self.dirty:
            return
        self.dirty = False
        hidden = {g["id"] for g in self.segments if g.get("hidden")}
        machine = sorted((m for m in self.machine if m["id"] not in hidden), key=lambda m: m["start"])
        write_json(self.folder / "transcript_parakeet.json", {"model": str(config.PARAKEET_DIR), "segments": machine})
        write_json(self.folder / "live" / "segments.json", self.segments)
        write_json(self.folder / "live" / "photos.json", self.photos)
        write_json(self.folder / "live" / "cards.json", self.cards)
        touch(self.folder / "live" / "changed")

    # ---------------------------------------------------------------- audio
    def laptop_audio(self, pcm: bytes) -> int:
        """Append laptop audio; returns the sample index of its first sample."""
        wav = self.wavs["laptop"]
        start = wav.n
        wav.append(pcm)
        return start

    def stream_audio(self, name: str, sample: int, pcm: bytes) -> None:
        """Audio of another stream (the phone, a second phone…) placed at its session time."""
        if name not in self.wavs:
            self.wavs[name] = GrowingWav(self.folder / f"{name}.wav")
        self.wavs[name].write_at(sample, pcm)

    def refresh_audio(self) -> None:
        for w in list(self.wavs.values()):
            w.refresh()

    # ---------------------------------------------------------------- transcript
    def add_segment(self, raw: dict, source: str) -> dict:
        sid = f"s{len(self.segments) + 1:04d}"
        self.machine.append(dict(raw, id=sid, source=source))
        lp = raw.get("logp") or []
        seg = {"id": sid, "start": raw["start"], "end": raw["end"], "text": raw["text"], "orig": raw["text"],
               "edited": False, "source": source, "lang": detect_lang(raw["text"]), "en": "", "en_by": "",
               "conf": round(sum(lp) / len(lp), 3) if lp else None, "hidden": False, "dup_of": None,
               "spk": raw.get("spk") or "", "speaker": raw.get("speaker") or "",
               "db": raw.get("db"), "faint": bool(raw.get("faint")), "bg": False}
        self.segments.append(seg)
        loser = self.dedupe(seg)
        self.changed()
        self.emit({"type": "segment", "segment": seg})
        if loser is not None and loser is not seg:
            self.emit({"type": "segment", "segment": loser})
        return seg

    def dedupe(self, seg: dict) -> dict | None:
        """Two microphones often hear the same speech. When a line overlaps in time with a line from another stream
        and says much the same, keep the clearer one (higher mean token log-probability) and hide the other.
        Different people near different devices say different things, so both of those stay."""
        for o in reversed(self.segments[-60:]):
            if o is seg or o["source"] == seg["source"] or o.get("hidden"):
                continue
            ov = min(o["end"], seg["end"]) - max(o["start"], seg["start"])
            short = min(o["end"] - o["start"], seg["end"] - seg["start"])
            if ov <= 0 or short <= 0 or ov < 0.4 * short:
                continue
            sim = similar(o["text"], seg["text"])
            if sim >= 0.45 or (ov >= 0.7 * short and sim >= 0.3):
                def score(x):
                    return (x["conf"] if x["conf"] is not None else -9.0, len(x["text"]))
                loser = seg if score(seg) < score(o) else o
                winner = o if loser is seg else seg
                loser["hidden"], loser["dup_of"] = True, winner["id"]
                return loser
        return None

    def segment(self, sid: str) -> dict | None:
        return next((s for s in self.segments if s["id"] == sid), None)

    def edit_segment(self, sid: str, text: str) -> dict | None:
        seg = self.segment(sid)
        if seg is None:
            return None
        seg["text"] = re.sub(r"\s+", " ", text).strip() or seg["orig"]
        seg["edited"] = seg["text"] != seg["orig"]
        seg["lang"] = detect_lang(seg["text"])
        if seg["lang"] != "cs":
            seg["en"], seg["en_by"] = "", ""
        self.changed()
        self.emit({"type": "segment", "segment": seg})
        return seg

    def autofix_segment(self, sid: str, fixes: list) -> dict | None:
        """Apply dictionary fixes (TermFixer) to a line: [{"from", "to"}]. The line keeps "orig" (what was heard) and
        "autofix" (what was changed); it is not marked as edited by the user."""
        seg = self.segment(sid)
        if seg is None:
            return None
        text, done = seg["text"], []
        for f in fixes:
            new = replace_phrase(text, f["from"], f["to"])
            if new != text:
                text = new
                done.append({"from": f["from"], "to": f["to"]})
        if not done:
            return seg
        edited = seg.get("edited", False)
        self.edit_segment(sid, text)
        seg["edited"] = edited                     # a user edit stays one; a machine fix is shown as autofix
        seg["autofix"] = (seg.get("autofix") or []) + done
        self.changed()
        self.emit({"type": "segment", "segment": seg})
        return seg

    def set_translation(self, sid: str, en: str, engine: str) -> None:
        seg = self.segment(sid)
        if seg is None or not en.strip():
            return
        seg["en"], seg["en_by"] = en.strip(), engine
        self.changed()
        self.emit({"type": "segment", "segment": seg})

    def window(self, end_t: float | None = None, seconds: float = 240, max_words: int = 1600) -> list:
        """The segments of the last `seconds` before end_t, trimmed to about max_words from the end."""
        end_t = self.segments[-1]["end"] if end_t is None and self.segments else (end_t or 0.0)
        segs = [s for s in self.segments if end_t - seconds <= s["end"] <= end_t + 1 and not s.get("hidden")
                and not s.get("bg")]
        out, words = [], 0
        for s in reversed(segs):
            words += len(s["text"].split())
            if words > max_words and out:
                break
            out.append(s)
        return list(reversed(out))

    @staticmethod
    def english(s: dict) -> str:
        """What the agent reads: the English translation of a Czech line (marked), else the line."""
        if s.get("lang") == "cs":
            return f"(translated from Czech) {s['en']}" if s.get("en") else f"(Czech, not yet translated) {s['text']}"
        return s["text"]

    @classmethod
    def render(cls, segs: list, ids: bool = True) -> str:
        return "\n".join(f"[{clock(s['start'])}] {s['id'] + ': ' if ids else ''}{cls.english(s)}" for s in segs)

    # ---------------------------------------------------------------- photos
    def add_photo(self, jpeg: bytes, taken_at: float, source: str) -> dict:
        n = len(self.photos) + 1
        name = f"p{n:03d}-{datetime.fromtimestamp(taken_at):%H%M%S}.jpg"
        (self.folder / "photos" / name).write_bytes(jpeg)
        photo = {"id": f"p{n:03d}", "file": f"photos/{name}", "url": f"/photos/{self.id}/{name}",
                 "t": self.t_of(taken_at), "taken_at": taken_at, "source": source, "status": "new",
                 "slide_text": "", "explanation": "", "questions": [], "clarify": [], "refs": [], "error": ""}
        self.photos.append(photo)
        self.changed()
        self.emit({"type": "photo", "photo": photo})
        return photo

    def photo(self, pid: str) -> dict | None:
        return next((p for p in self.photos if p["id"] == pid), None)

    def update_photo(self, pid: str, **fields) -> dict | None:
        p = self.photo(pid)
        if p is None:
            return None
        p.update(fields)
        self.changed()
        self.emit({"type": "photo", "photo": p})
        return p

    def photo_bytes(self, pid: str) -> bytes:
        return (self.folder / self.photo(pid)["file"]).read_bytes()

    # ---------------------------------------------------------------- cards
    def add_card(self, kind: str, title: str, detail: str = "", t: float | None = None, refs: list | None = None,
                 segment_ids: list | None = None, fix: dict | None = None, photo_id: str | None = None,
                 **extra) -> dict:
        card = {"id": f"c{len(self.cards) + 1:04d}", "kind": kind,
                "t": round(t if t is not None else self.elapsed, 1), "title": title.strip(), "detail": detail.strip(),
                "refs": refs or [], "segment_ids": segment_ids or [], "fix": fix, "photo_id": photo_id,
                "status": "new", "created_at": time.time(), **extra}
        self.cards.append(card)
        self.changed()
        self.emit({"type": "card", "card": card})
        return card

    def update_card(self, cid: str, **fields) -> dict | None:
        """Change a card in place (e.g. an answer that is still streaming) and send it again."""
        c = self.card(cid)
        if c is None:
            return None
        c.update(fields)
        self.changed()
        self.emit({"type": "card", "card": c})
        return c

    def set_segment_speaker(self, sid: str, spk: str, name: str) -> dict | None:
        seg = self.segment(sid)
        if seg is None or (seg.get("spk") == spk and seg.get("speaker") == name):
            return seg
        seg["spk"], seg["speaker"] = spk, name
        self.changed()
        self.emit({"type": "segment", "segment": seg})
        return seg

    def card(self, cid: str) -> dict | None:
        return next((c for c in self.cards if c["id"] == cid), None)

    def set_card_status(self, cid: str, status: str) -> dict | None:
        c = self.card(cid)
        if c is None:
            return None
        if status == "accepted" and c["kind"] == "fix" and c.get("fix") and c["status"] != "accepted":
            for sid in c["segment_ids"]:
                seg = self.segment(sid)
                if seg:
                    new = replace_phrase(seg["text"], c["fix"]["from"], c["fix"]["to"])
                    if new != seg["text"]:
                        self.edit_segment(sid, new)
        c["status"] = status
        self.changed()
        self.emit({"type": "card", "card": c})
        return c

    # ---------------------------------------------------------------- stop
    def stop(self) -> None:
        self.live = False
        for w in self.wavs.values():
            w.close()
        self.write_meta()
        self.dirty = True
        self.flush()


def similar(a: str, b: str) -> float:
    """Word-level similarity of two transcript lines, 0-1."""
    wa, wb = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    if not wa or not wb:
        return 0.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def replace_phrase(text: str, old: str, new: str) -> str:
    """Replace a phrase case-insensitively at word boundaries (keeps the rest of the line as it is)."""
    old = old.strip()
    if not old:
        return text
    pat = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)", re.I)
    return pat.sub(new.strip(), text)


def find_phrase(text: str, old: str) -> bool:
    return bool(old.strip()) and re.search(r"(?<!\w)" + re.escape(old.strip()) + r"(?!\w)", text, re.I) is not None


def load_finished(folder: Path) -> dict:
    """For tools: the live files of a finished session."""
    return {"meta": read_json(folder / "meeting.json", {}), "segments": read_json(folder / "live" / "segments.json", []),
            "photos": read_json(folder / "live" / "photos.json", []), "cards": read_json(folder / "live" / "cards.json", [])}
