"""The agent: listens along, searches the local context, and writes cards.

- Every ~75 s of new speech (or on demand): running notes, deep questions, clarifying questions, transcript fixes and
  the topic, from the recent transcript, the slides so far, and excerpts from the group's papers and earlier meetings.
  The deep model of the active service (config.PROVIDERS).
- Each photo: the fast model reads it (it takes images), then explains it in context and asks about it.
- A prompt typed by the user: an answer card.
- At the end: notes/summary.md.
What is sent to the model service: the transcript, the photos and excerpts of the local context (the user approved
this for MetaCentrum and Aurum)."""
from __future__ import annotations

import asyncio
import re
import time
import traceback

from . import config
from .context import Retriever, as_ref
from .llm import LLM, LLMError, image_part, parse_json
from .session import Session, find_phrase
from .util import clock

PERSONA = config.PERSONA or """You are a sharp research companion sitting next to a researcher. During a live talk,
lecture or meeting you read the machine transcript (it has recognition errors: misheard terms, names and numbers), the
slides photographed so far, and excerpts that a search found in the researcher's papers, notes and earlier meetings."""

DIGEST_RULES = """Your job this round:
1. notes: rewrite the running notes: what this is about, the key claims, numbers, methods and open points so far
   (at most 150 words, plain sentences).
2. questions: deep questions the researcher could ask out loud, specific to what was just said and showing real
   command of the topic: probe an assumption, a mechanism, a limitation, a missing control or validation, a
   comparison with known results (cite an excerpt when one supports it), or what it means for the group's own work.
   Never generic ("can you elaborate?"). One sentence, at most 30 words, natural to say.
3. clarify: questions about details that were skipped or unclear: a number, unit, parameter, setting, system size,
   sampling length, definition, condition, data source.
4. fixes: probable recognition errors in the transcript (a misheard technical term, name or unit), only when the
   context, slides or excerpts make the right word clear. Give the segment id, the exact wrong words as they appear,
   and the correction.
5. topic: the current topic, only if it changed since the last round (else null).

Rules: use only the transcript, slides and excerpts given; never invent facts, numbers or references. A ref must be an
excerpt label exactly as given. Don't repeat or rephrase earlier questions. Fewer, better: 0-2 questions and 0-2
clarifying questions per round; none at all is fine when nothing new was said (small talk, logistics). Write in
English. Answer with one JSON object only."""

DIGEST_SCHEMA = """{"notes": "...",
 "topic": {"title": "short", "detail": "one sentence"} or null,
 "questions": [{"q": "...", "why": "what it tests or why it matters, one sentence", "refs": ["label"], "at": "mm:ss"}],
 "clarify": [{"q": "...", "why": "...", "at": "mm:ss"}],
 "fixes": [{"segment": "s0012", "from": "wrong words", "to": "correct words", "why": "..."}]}"""

SLIDE_READ = """This photo was taken during a scientific talk. It probably shows a slide (maybe at an angle, partly
cut off, or with glare), or a poster or whiteboard. Read it carefully.

TEXT: every piece of text exactly as written (title, bullets, labels, axis titles, legends, equations as plain text or
LaTeX, table contents, citations).
FIGURES: for each plot or diagram: what is plotted against what, units, the trend or comparison, key values.
KEY TERMS: comma-separated technical terms on the slide.

If it isn't a slide, say what it shows instead. Don't add anything that isn't visible."""

PHOTO_RULES = """Explain the slide so the researcher understands it in context: what it shows, the key result or
claim, how it connects to what the speaker said and to the group's own work (cite excerpt labels where they apply),
and anything that looks surprising, questionable or underspecified. Then: 1-3 deep questions about this slide (what a
domain expert would ask), and 0-2 clarifying questions about details the slide or speaker leaves open. Each question
one sentence, at most 30 words. If the slide doesn't match what was being said, just note it in one sentence.
Use only what is given; never invent numbers or references. Answer with one JSON object only:
{"explanation": "markdown, at most 180 words", "questions": [{"q": "...", "why": "...", "refs": ["label"]}],
 "clarify": [{"q": "...", "why": "..."}], "refs": ["label"]}"""


def parse_clock(s, default: float) -> float:
    m = re.fullmatch(r"\s*(?:(\d+):)?(\d+):(\d{2})\s*", str(s or ""))
    if not m:
        return default
    return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3])


class Agent:
    def __init__(self, llm: LLM, retriever: Retriever, settings: callable):
        self.llm, self.retriever, self.settings = llm, retriever, settings
        self.session: Session | None = None
        self.note = ""
        self.new_speech = 0.0
        self.last_digest = 0.0
        self._digest_task: asyncio.Task | None = None
        self._tasks: set = set()
        self.topic = ""

    # ---------------------------------------------------------------- lifecycle
    def attach(self, session: Session) -> None:
        self.session, self.new_speech, self.last_digest, self.topic = session, 0.0, time.time(), ""

    def spawn(self, coro) -> asyncio.Task:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    async def ready(self) -> bool:
        if not await self.llm.check():
            self.note = "no model service answers (" + ", ".join(p["name"] for p in self.llm.providers) + ")"
            return False
        self.note = ""
        return True

    async def search(self, query: str, k_papers: int = 5, k_meetings: int = 3) -> list:
        if not self.retriever.ready:
            return []
        loop = asyncio.get_running_loop()
        exclude = self.session.id if self.session else None
        docs = await loop.run_in_executor(None, lambda: self.retriever.search(query, k_papers, k_meetings, exclude))
        return docs

    @staticmethod
    def excerpts(docs: list) -> str:
        if not docs:
            return "(none found)"
        return "\n".join(f"[{d['label']}] {as_ref(d, 500)['text']}" for d in docs)

    @staticmethod
    def refs_for(labels, docs: list) -> list:
        by = {d["label"]: d for d in docs}
        out = []
        for lab in labels or []:
            d = by.get(str(lab).strip().strip("[]"))
            if d and as_ref(d) not in out:
                out.append(as_ref(d))
        return out

    def slides_text(self, limit: int = 3, max_chars: int = 900) -> str:
        done = [p for p in self.session.photos if p.get("slide_text")][-limit:]
        if not done:
            return "(none)"
        return "\n\n".join(f"[{clock(p['t'])}] {p['slide_text'][:max_chars]}" for p in done)

    def earlier_questions(self, n: int = 30) -> str:
        qs = [c["title"] for c in self.session.cards if c["kind"] in ("question", "clarify")][-n:]
        return "\n".join(f"- {q}" for q in qs) or "(none)"

    # ---------------------------------------------------------------- live questions
    def on_segment(self, seg: dict) -> None:
        self.new_speech += max(0.0, seg["end"] - seg["start"])
        s = self.settings()
        if (s.get("auto_questions") and self.new_speech >= float(s.get("question_every_s", 75))
                and time.time() - self.last_digest > 40 and not self.digest_running):
            self.start_digest()

    @property
    def digest_running(self) -> bool:
        return self._digest_task is not None and not self._digest_task.done()

    def start_digest(self) -> None:
        if not self.digest_running and self.session:
            self._digest_task = self.spawn(self.digest())

    async def digest(self) -> None:
        sess = self.session
        if not sess or not sess.segments or not await self.ready():
            return
        self.new_speech, self.last_digest = 0.0, time.time()
        window = sess.window(seconds=240)
        recent = " ".join(s.get("en") or s["text"] for s in sess.window(seconds=100, max_words=400))
        docs = await self.search(f"{self.topic}. {recent}" if self.topic else recent)
        user = (f"Session: {sess.title} ({sess.kind}), {clock(sess.elapsed)} in.\n\n"
                f"Running notes so far:\n{sess.notes or '(none yet)'}\n\n"
                f"Slides photographed (most recent last):\n{self.slides_text()}\n\n"
                f"Transcript, last ~4 minutes (machine transcription; segment ids for fixes):\n{sess.render(window)}\n\n"
                f"Excerpts a search found for this passage (label, then text):\n{self.excerpts(docs)}\n\n"
                f"Earlier questions (don't repeat):\n{self.earlier_questions()}\n\n"
                f"{DIGEST_RULES}\n\nJSON shape:\n{DIGEST_SCHEMA}")
        try:
            s = self.settings()
            effort = s.get("digest_effort", "low")
            out = parse_json(await self.llm.chat([{"role": "system", "content": PERSONA}, {"role": "user", "content": user}],
                                                 model=s.get("digest_model", "deep"), effort=effort, max_tokens=9000,
                                                 think={"low": 1200, "medium": 4000, "high": 7000}.get(effort, 4000)))
        except (LLMError, ValueError) as exc:
            self.note = f"questions failed: {str(exc)[:160]}"
            return
        except Exception:
            self.note = "questions failed: " + traceback.format_exc(limit=1)[-160:]
            return
        self.apply_digest(out, window, docs)

    def apply_digest(self, out: dict, window: list, docs: list) -> None:
        sess = self.session
        end_t = window[-1]["end"] if window else sess.elapsed
        if isinstance(out.get("notes"), str) and out["notes"].strip():
            sess.notes = out["notes"].strip()
        topic = out.get("topic")
        if isinstance(topic, dict) and topic.get("title") and topic["title"].strip().lower() != self.topic.lower():
            self.topic = topic["title"].strip()
            sess.add_card("topic", self.topic, topic.get("detail", ""), t=window[0]["start"] if window else end_t)
        for q in out.get("questions") or []:
            if isinstance(q, dict) and q.get("q"):
                sess.add_card("question", q["q"], q.get("why", ""), t=parse_clock(q.get("at"), end_t),
                              refs=self.refs_for(q.get("refs"), docs))
        for q in out.get("clarify") or []:
            if isinstance(q, dict) and q.get("q"):
                sess.add_card("clarify", q["q"], q.get("why", ""), t=parse_clock(q.get("at"), end_t))
        ids = {s["id"] for s in window}
        for f in out.get("fixes") or []:
            if not isinstance(f, dict) or not f.get("from") or not f.get("to") or f["from"].strip() == f["to"].strip():
                continue
            seg = sess.segment(str(f.get("segment", "")))
            if seg is None or seg["id"] not in ids or not find_phrase(seg["text"], f["from"]):
                seg = next((s for s in reversed(window) if find_phrase(s["text"], f["from"])), None)
            if seg is None:   # the model quoted words that aren't there: drop it
                continue
            sess.add_card("fix", f"{f['from'].strip()} → {f['to'].strip()}", f.get("why", ""), t=seg["start"],
                          segment_ids=[seg["id"]], fix={"from": f["from"].strip(), "to": f["to"].strip()})
        sess.changed()

    # ---------------------------------------------------------------- photos
    def explain_photo(self, pid: str) -> None:
        self.spawn(self._explain_photo(pid))

    async def _explain_photo(self, pid: str) -> None:
        sess = self.session
        photo = sess.photo(pid) if sess else None
        if photo is None:
            return
        if not await self.ready():
            sess.update_photo(pid, status="error", error=self.note)
            return
        try:
            if not photo.get("slide_text"):
                sess.update_photo(pid, status="reading", error="")
                read = await self.llm.chat([{"role": "user", "content": [{"type": "text", "text": SLIDE_READ},
                                                                          image_part(sess.photo_bytes(pid))]}],
                                           model="fast", effort="low", max_tokens=4000, think=800, timeout=300)
                sess.update_photo(pid, slide_text=read.strip())
            sess.update_photo(pid, status="explaining")
            around = [s for s in sess.segments if photo["t"] - 150 <= s["end"] and s["start"] <= photo["t"] + 60]
            slide = sess.photo(pid)["slide_text"]
            docs = await self.search(slide[:1500] + " " + " ".join(s.get("en") or s["text"] for s in around)[-1200:], 5, 3)
            user = (f"Session: {sess.title} ({sess.kind}). A slide was photographed at {clock(photo['t'])}.\n\n"
                    f"What the photo shows (read by a vision model):\n{slide}\n\n"
                    f"What was said around it (machine transcript):\n{sess.render(around, ids=False) or '(nothing yet)'}\n\n"
                    f"Running notes:\n{sess.notes or '(none yet)'}\n\n"
                    f"Excerpts from the group's papers and earlier meetings (label, then text):\n{self.excerpts(docs)}\n\n"
                    f"Earlier questions (don't repeat):\n{self.earlier_questions()}\n\n{PHOTO_RULES}")
            out = parse_json(await self.llm.chat([{"role": "system", "content": PERSONA}, {"role": "user", "content": user}],
                                                 model=self.photo_model(), effort=self.settings().get("photo_effort", "low"),
                                                 max_tokens=8000, think=3500))
        except (LLMError, ValueError, OSError) as exc:
            sess.update_photo(pid, status="error", error=str(exc)[:200])
            return
        qs = [q for q in out.get("questions") or [] if isinstance(q, dict) and q.get("q")]
        cl = [q for q in out.get("clarify") or [] if isinstance(q, dict) and q.get("q")]
        refs = self.refs_for(out.get("refs"), docs)
        sess.update_photo(pid, status="done", explanation=str(out.get("explanation", "")).strip(),
                          questions=[q["q"] for q in qs], clarify=[q["q"] for q in cl], refs=refs, error="")
        for q in qs:
            sess.add_card("question", q["q"], q.get("why", ""), t=photo["t"], refs=self.refs_for(q.get("refs"), docs),
                          photo_id=pid)
        for q in cl:
            sess.add_card("clarify", q["q"], q.get("why", ""), t=photo["t"], photo_id=pid)

    def photo_model(self) -> str:
        return "deep" if self.settings().get("photo_model") == "deep" else "fast"

    # ---------------------------------------------------------------- the user's own question
    def ask(self, prompt: str) -> None:
        self.spawn(self._ask(prompt))

    async def _ask(self, prompt: str) -> None:
        sess = self.session
        if not sess or not await self.ready():
            if sess:
                sess.add_card("answer", prompt, f"Can't answer now: {self.note}")
            return
        window = sess.window(seconds=200, max_words=1200)
        docs = await self.search(prompt + " " + " ".join(s.get("en") or s["text"] for s in window[-8:]), 6, 4)
        user = (f"Session: {sess.title} ({sess.kind}), {clock(sess.elapsed)} in.\n\n"
                f"Running notes:\n{sess.notes or '(none yet)'}\n\nSlides:\n{self.slides_text()}\n\n"
                f"Recent transcript:\n{sess.render(window, ids=False) or '(nothing yet)'}\n\n"
                f"Excerpts (label, then text):\n{self.excerpts(docs)}\n\n"
                f"The researcher asks: {prompt}\n\n"
                "Answer directly and concretely, grounded in the context above; say plainly what the context doesn't "
                "settle. At most 200 words, markdown. Cite excerpt labels where they support a point. JSON only: "
                '{"answer": "...", "refs": ["label"]}')
        try:
            out = parse_json(await self.llm.chat([{"role": "system", "content": PERSONA}, {"role": "user", "content": user}],
                                                 model="deep", effort="medium", max_tokens=8000, think=3500))
            sess.add_card("answer", prompt, str(out.get("answer", "")), refs=self.refs_for(out.get("refs"), docs))
        except (LLMError, ValueError) as exc:
            sess.add_card("answer", prompt, f"Failed: {str(exc)[:200]}")

    # ---------------------------------------------------------------- the end
    async def summary(self, sess: Session) -> None:
        """notes/summary.md, from the whole (edited) transcript, the slides and the cards."""
        if not sess.segments or not await self.llm.check(force=True):
            return
        slides = "\n\n".join(f"[{clock(p['t'])}] {p.get('slide_text', '')[:1200]}" for p in sess.photos if p.get("slide_text"))
        kept = [c for c in sess.cards if c["kind"] in ("question", "clarify") and c["status"] != "dismissed"]
        user = (f"Write the notes for this session: {sess.title} ({sess.kind}), "
                f"{time.strftime('%d %b %Y %H:%M', time.localtime(sess.started_at))}.\n\n"
                f"Transcript (machine, partly corrected):\n{sess.render(sess.segments, ids=False)}\n\n"
                f"Slides photographed:\n{slides or '(none)'}\n\n"
                "Questions the agent raised (pinned ones first):\n"
                + "\n".join(f"- [{clock(c['t'])}] {c['title']}" for c in sorted(kept, key=lambda c: c['status'] != 'pinned'))
                + "\n\nWrite markdown: a title line, then '## Summary' (5-10 bullets: what it was about, the key claims, "
                "numbers and methods, with [mm:ss] times), '## Slides' (one line each, if any), '## Questions worth "
                "following up' (the best 5-8, rewritten crisply), and '## For our work' (2-4 concrete follow-ups for the "
                "group, only if grounded in what was said). Never invent facts. Markdown only, no JSON.")
        try:
            md = await self.llm.chat([{"role": "system", "content": PERSONA}, {"role": "user", "content": user}],
                                     model="deep", effort="medium", max_tokens=12000, think=4000, timeout=1500)
        except LLMError as exc:
            self.note = f"summary failed: {str(exc)[:160]}"
            return
        (sess.folder / "notes").mkdir(exist_ok=True)
        (sess.folder / "notes" / "summary.md").write_text(md.strip() + "\n")
