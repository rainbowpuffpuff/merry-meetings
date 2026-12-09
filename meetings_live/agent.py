"""The agent: listens along, uses what was prepared for the session, searches the local context, and writes cards.

Three tiers, so that something useful appears within seconds:
1. instant (no model): the brief's "watch" questions (prep.py) are matched against the last ~45 s at every new line,
   by embedding cosine. A match becomes a "question" card with tier "prepared".
2. fast (~1-2 s): the fast model (glm-5.3-flash, low effort, small thinking budget), streamed. It runs after ~18 s of
   new speech, and at once when a line looks like a question to the user. It writes at most one question or clarify
   card, and a "reply" card (a suggested answer) when someone asked the user something.
3. deep (~15 s): every ~90 s of speech the deep model rewrites the running notes and the topic, proposes transcript
   fixes and deeper questions, and says what kind of session this is.
Plus: photos (slides, or the board in a 1:1), the user's typed questions (the answer streams in), and the summary.

The setting (talk | meeting | explain | chat) decides what is worth asking. It is Session.kind when the user chose one;
for "auto" it comes from the brief, then the deep model's reading of the transcript, then cheap cues (the speakers'
shares of the speech, introductions). Background speech: lines marked faint (much quieter than the stream) or bg (a
speaker the user marked as not part of the conversation) trigger nothing; faint lines are shown to the model marked
as probably background.
What is sent to the model service: the transcript, the photos, the brief and excerpts of the local context (the user
approved this for MetaCentrum and Aurum)."""
from __future__ import annotations

import asyncio
import re
import time
import traceback

import numpy as np

from . import config
from .context import Retriever, as_ref
from .llm import LLM, LLMError, image_part, parse_json
from .session import Session, find_phrase
from .util import clock

SETTINGS = ("talk", "meeting", "explain", "chat")

# tier timing (settings can override the *_s values)
FAST_EVERY_S = 18      # new speech between two fast rounds
FAST_GAP_S = 8         # wall-clock seconds between two fast rounds at least
FAST_WINDOW_S = 90     # transcript the fast model reads
FAST_THINK = 300       # its thinking budget (tokens); at effort "low" it uses ~20-100 of them (notes/agent/bench_fast.py)
FIRST_TIMEOUT_S = 5    # a fast call that gets no chunk at all within this is sent again (service stalls of 20-40 s)
REFINE_EFFORT = "medium"   # a reply is written again at this effort (~5-8 s) and replaces the fast draft
DEEP_EVERY_S = 90      # new speech between two deep rounds
DEEP_FIRST_S = 45      # ... the first one comes sooner (notes, topic and the setting early)
# The instant tier, calibrated on the scripted scenarios (notes/agent/calib_refine.py; 22 cue moments): the last ~20 s
# match an item when the cosine to its "q + when" vector is >= 0.76 and >= 0.10 above that item's own running mean in
# this session (the whole session is on topic, so the absolute cosine alone barely separates: AUC 0.70 for 45 s
# windows). 16 of 22 cues hit, 1 false; with a 30 s gap instead of 20 s, 11 hit and 5 fired late.
INSTANT_WINDOW_S = 20  # transcript matched against the watch list
INSTANT_GAP_S = 20     # session seconds between two prepared questions at least
INSTANT_MIN = 0.76     # cosine of the window to the item's "q + when"
INSTANT_MARGIN = 0.10  # ... and this far above the item's running mean (the items' median for the first 4 lines)
REPEAT_COS = 0.85      # a new question this close to an earlier one is dropped
# seconds between two question cards from the fast tier (after any question card): a talk's questions wait for the
# Q&A; a 1:1 moves fastest. The scenario runs gave ~20 question cards in 5 min without it.
QUESTION_GAP_S = {"talk": 45, "meeting": 30, "chat": 30, "explain": 25, "auto": 30}
ME_NAMES = {"me", "já", "ja", "myself"}

PERSONA = config.PERSONA or """You are a sharp research companion sitting next to a researcher. During a live talk,
lecture or meeting you read the machine transcript (it has recognition errors: misheard terms, names and numbers), the
slides photographed so far, and excerpts that a search found in the researcher's papers, notes and earlier meetings."""

SETTING_RULES = {
    "talk": """SETTING: a talk or lecture: one main speaker presents to an audience that includes the researcher.
Worth asking (at the Q&A or with a raised hand): expert questions that show command of the topic: probe an
assumption, a mechanism, a limitation, a missing control or validation, a comparison with known results (cite an
excerpt) or with the group's own work. Clarify: a skipped number, unit, parameter, system size, sampling length,
definition, data source. Questions the speaker asks are almost always rhetorical; a reply is needed only when the
speaker or the chair asks the audience directly.""",
    "meeting": """SETTING: a working meeting of several people, the researcher among them. What helps is what moves
the meeting forward: decisions, who does what by when, open points, risks. Worth asking: pin down a decision
("So we go with X for the abstract?"), an owner or a date ("Who runs the 1 µs test, and by when?"), a number or input
needed to decide, a conflict with what an earlier meeting decided (the brief's threads), a risk or dependency nobody
named. Not lecture-style expert questions. People ask the researcher about their own work: draft the reply from the
brief, the files and earlier meetings (status, numbers, what is blocked, what is next).""",
    "explain": """SETTING: a 1:1 in which someone explains something to the researcher, often at a board. The
researcher is the learner and wants to follow closely and show it. Worth asking: what a student who follows every step
would ask: a check-understanding paraphrase ("So if X, then Y?"), the missing step in a derivation, a concrete example
or number, the limits (when does it break?), how it applies to the researcher's own system. Short and natural to say.
The explainer checks on the researcher ("does that make sense?", "what would you use as the reference?", "how would you
check convergence?"): then draft what the researcher could say back: the correct answer with its reasoning, built from
what was just explained, the brief and the excerpts; for "does that make sense?" a one-sentence paraphrase of the key
point plus the one thing still unclear. Such a check question almost always tests the point the explainer made in
the last few sentences: the expected answer follows from those sentences, so build the reply on them and never
contradict them.""",
    "chat": """SETTING: an informal conversation: the researcher chats with one or a few people, e.g. at a hackathon,
a conference coffee break or networking. What helps is context: who the people are (name, where they work, their
role), what they work on, ideas that come up (especially links to the researcher's own work), tools, papers, contacts
or links mentioned, and follow-ups ("send me the paper", "let's meet at the demo"). Worth asking: questions that keep
the conversation going and draw out useful information: what they are building and with what, a concrete detail of
their method or data, whether it could help the researcher's work (or the other way round), who else to talk to, how
to stay in touch. Friendly and natural, never an interrogation or a lecture-style expert question. When they ask the
researcher something (what they work on, whether they'd try something), draft a short, friendly, concrete answer from
what the brief and excerpts say about the researcher's work; never make up links, handles or results.""",
    "auto": """SETTING: not clear yet: it could be a talk, a working meeting, a 1:1 explanation or an informal chat.
Judge from the transcript (turn-taking, whether people decide things, explain, or chat) and ask what fits it.""",
}

BACKGROUND = """BACKGROUND SPEECH: lines marked "(faint)" were much quieter than the conversation: probably other people
nearby. Ignore them, and any other talk that doesn't belong to the conversation (chatter at the next table,
announcements), unless it clearly continues the conversation. Czech is a normal language of the conversation too: a
Czech line is background only when it is faint or clearly off-topic."""

FAST_RULES = """YOUR TASK: you react within seconds to the live transcript. Each round you get the newest transcript;
answer in exactly this plain-text format (no markdown, no JSON), keys in this order:
HEARD: <the question someone just asked the researcher, cleaned of recognition errors> or none
BY: <who asked it, as named in the transcript>
REPLY: <what the researcher could say back: first person, spoken, 1-3 sentences, at most 60 words>
REFS: <excerpt labels the reply relies on, separated by ";", or none>
ASK: <one question or clarifying question worth saying now> or none
TYPE: question or clarify
WHY: <why it matters now, at most 15 words>
ASK_REFS: <excerpt labels, separated by ";", or none>
ANSWERED: <ids of questions on screen that the transcript has since answered, separated by ";", or none>
Rules:
- HEARD: only a question in the newest lines that is addressed to the researcher (or to the room, when the researcher
  could answer it) and still waits for an answer. Not a rhetorical question the speaker answers themselves, not a
  question to someone else by name, not one the researcher already answered, not one in "Replies already drafted".
  With several people: a question that follows directly on what another person just said is usually for that person
  ("What's the difference?" after Eduardo's point is for Eduardo); count it as the researcher's only when it names
  them, follows their own line, or is about their own work. Otherwise write "HEARD: none" and leave out BY, REPLY and
  REFS.
- REPLY: the best answer the researcher could actually give: correct, specific, in the researcher's voice, built on
  what was said, the brief and the excerpts. For a question about the subject being discussed, answer it properly.
  For a question about the researcher's own work or plans, state only what the brief, the earlier meetings or the
  transcript say, and put anything they don't settle in square brackets for the researcher to fill in, e.g.
  "[say when the runs finish]". Never invent numbers, results, links or names.
- REPLY is required whenever HEARD is not none (for "any questions?", the question the researcher could ask back).
- ASK: "ASK: none" is the usual answer, and always when you wrote a REPLY. Write one only when it is clearly worth
  saying now: about the last ~30 s, specific (a term, number, step or claim that was just said), not answered anywhere
  in the transcript, and not a rephrase of a question in "Questions already on screen". At most 25 words, natural to
  say out loud. Then TYPE, WHY, ASK_REFS.
- ANSWERED: a question on screen (its id in brackets) that someone has now clearly answered in the transcript, so
  asking it would be redundant.
- Write in English. Excerpt labels exactly as given."""

DIGEST_RULES = """YOUR TASK this round (the deep pass; a faster pass already reacts to single lines):
1. notes: rewrite the running notes (at most 150 words, plain sentences). Talk: what it is about, the key claims,
   numbers, methods and open points. Meeting: decisions, owners and dates, open points. Explanation: the steps of the
   argument so far, the key definitions and numbers, what the researcher should remember. Conversation: one line
   each: "People:" (name, where they work, what they do), "Ideas:", "Mentioned:" (tools, papers, contacts, links, as
   said), "Follow-ups:". Leave background speech out.
2. questions: 0-1 deeper question the researcher could ask out loud, fitting the SETTING above, specific to what was
   said (cite an excerpt when one supports it). Never generic ("can you elaborate?"), never one the transcript already
   answers, never a rephrase of an earlier question. One sentence, at most 30 words, natural to say.
3. clarify: 0-1 question about a detail that was skipped or unclear (a number, unit, parameter, setting, definition,
   condition, data source; in a meeting: an owner or a date).
4. fixes: probable recognition errors in the transcript (a misheard technical term, name or unit), only when the
   context, slides or excerpts make the right word clear. Give the segment id, the exact wrong words as they appear,
   and the correction. Only what the recognizer misheard: never change what the speaker actually said (their units,
   numbers or wording), and never a fix already listed under "Fixes already proposed".
5. topic: the current topic, only if it changed since the last round (else null).
6. names: for an unnamed speaker ("Speaker N") who said their own name or was clearly addressed by it, that name;
   else an empty list.
7. setting: what kind of session this is, judged from the turn-taking and what is said (ignore background speech):
   "talk" (one person presents to an audience), "meeting" (people work through an agenda: discuss, decide, assign
   work), "explain" (one person explains something to the researcher and checks whether they follow), "chat" (an
   informal conversation: introductions, what each one works on, ideas, swapping contacts).
Rules: use only the transcript, slides and excerpts given; never invent facts, numbers or references. A ref must be an
excerpt label exactly as given. Fewer, better: none at all is fine when nothing new was said (small talk, logistics).
Questions must still fit the last minute: the conversation moves on while you think. Write in English. Answer with one
JSON object only."""

DIGEST_SCHEMA = """{"notes": "...",
 "topic": {"title": "short", "detail": "one sentence"} or null,
 "setting": "talk" | "meeting" | "explain" | "chat",
 "names": [{"speaker": "Speaker 2", "name": "Ana"}],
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

BOARD_READ = """This photo was taken during a 1:1 explanation. It probably shows a whiteboard, blackboard or a sheet
of paper with handwriting (maybe at an angle, with glare or half-erased parts), possibly a screen. Read it carefully.

TEXT: every equation, symbol and label as written (equations in LaTeX; keep subscripts, primes and arrows), in
reading order; mark what you can't read as [?].
DRAWINGS: each sketch or diagram: what is drawn (axes and their labels, curves, boxes and arrows, a thermodynamic
cycle, a molecule, a simulation box), and how the parts connect.
STEPS: if it is a derivation or a sequence, the steps in order.
KEY TERMS: comma-separated technical terms.

If it isn't a board, say what it shows instead. Don't add anything that isn't visible."""

SCREEN_READ = """This photo was taken during a working meeting. It probably shows a shared screen or projected
slide (a plot, a table, a document, a plan) or a whiteboard. Read it carefully.

TEXT: every piece of text as written (titles, bullets, table cells, dates, names, numbers, equations in LaTeX).
FIGURES: each plot or diagram: what is plotted against what, units, the trend or comparison, key values.
KEY TERMS: comma-separated technical terms and names.

Don't add anything that isn't visible."""

READ_PROMPTS = {"talk": SLIDE_READ, "explain": BOARD_READ, "meeting": SCREEN_READ, "chat": SCREEN_READ,
                "auto": SLIDE_READ}

PHOTO_RULES = """Explain the slide so the researcher understands it in context: what it shows, the key result or
claim, how it connects to what the speaker said and to the group's own work (cite excerpt labels where they apply),
and anything that looks surprising, questionable or underspecified. Then: 1-3 deep questions about this slide (what a
domain expert would ask), and 0-2 clarifying questions about details the slide or speaker leaves open. Each question
one sentence, at most 30 words. If the slide doesn't match what was being said, just note it in one sentence.
Use only what is given; never invent numbers or references. Answer with one JSON object only:
{"explanation": "markdown, at most 180 words", "questions": [{"q": "...", "why": "...", "refs": ["label"]}],
 "clarify": [{"q": "...", "why": "..."}], "refs": ["label"]}"""

BOARD_RULES = """Explain the board so the researcher can follow it: reconstruct the argument step by step (what each
symbol means, where each step comes from, what was said while it was drawn), point out a step that was skipped or a
convention that matters (signs, units, reference states), and connect it to the researcher's own work where the brief
or excerpts allow (cite excerpt labels). Then: 1-3 questions a student who follows closely would ask about it (a
check-understanding paraphrase, the missing step, an example, the limits), and 0-2 clarifying questions about what is
unreadable or ambiguous on the board. Each question one sentence, at most 30 words. Use only what is given; never
invent numbers or references. Answer with one JSON object only:
{"explanation": "markdown, at most 180 words", "questions": [{"q": "...", "why": "...", "refs": ["label"]}],
 "clarify": [{"q": "...", "why": "..."}], "refs": ["label"]}"""

SCREEN_RULES = """Explain what was shown so the researcher can use it in the meeting: what it shows, the decision or
open point it bears on, numbers or dates that matter, and how it relates to earlier meetings or the group's work (cite
excerpt labels). Then: 0-2 questions that would move the meeting forward (a decision, an owner, a missing number), and
0-2 clarifying questions about what is unclear on it. Each question one sentence, at most 30 words. Use only what is
given; never invent numbers or references. Answer with one JSON object only:
{"explanation": "markdown, at most 150 words", "questions": [{"q": "...", "why": "...", "refs": ["label"]}],
 "clarify": [{"q": "...", "why": "..."}], "refs": ["label"]}"""

CHAT_PHOTO_RULES = """Explain what the photo shows so the researcher can use it in the conversation: what it is (a
screen, a demo, a poster, a sketch, a badge or card), names, projects, tools, links or contacts on it exactly as
visible, and how it connects to the researcher's work (cite excerpt labels). Then 0-2 questions that would keep the
conversation going and draw out something useful, and 0-1 clarifying question. Each question one sentence, at most 25
words. Use only what is given; never invent names or links. Answer with one JSON object only:
{"explanation": "markdown, at most 120 words", "questions": [{"q": "...", "why": "...", "refs": ["label"]}],
 "clarify": [{"q": "...", "why": "..."}], "refs": ["label"]}"""

EXPLAIN_PROMPTS = {"talk": PHOTO_RULES, "explain": BOARD_RULES, "meeting": SCREEN_RULES, "chat": CHAT_PHOTO_RULES,
                   "auto": PHOTO_RULES}

SUMMARY_SECTIONS = {
    "talk": "'## Summary' (5-10 bullets: what it was about, the key claims, numbers and methods, with [mm:ss] times), "
            "'## Slides' (one line each, if any), '## Questions worth following up' (the best 5-8, rewritten crisply), "
            "and '## For our work' (2-4 concrete follow-ups for the group, only if grounded in what was said)",
    "meeting": "'## Summary' (3-6 bullets with [mm:ss] times), '## Decisions' (each with its [mm:ss]), '## Action items' "
               "(owner, what, by when if said), '## Open points' and '## Questions worth following up' (the best 3-6)",
    "explain": "'## What was explained' (the argument step by step, with [mm:ss] times), '## Key equations and "
               "definitions', '## Board' (one line per photo, if any), '## What I should check or read next' (2-5 "
               "concrete items) and '## Open questions' (the best 3-6, rewritten crisply)",
    "chat": "'## People' (each person: name, where they work, what they work on, as said), '## Ideas' (especially "
            "links to my work), '## Mentioned' (tools, papers, contacts, links, exactly as said), '## Follow-ups' "
            "(who does what) and '## Summary' (3-5 bullets with [mm:ss] times). Leave out background speech",
}
SUMMARY_SECTIONS["auto"] = SUMMARY_SECTIONS["talk"]

# introductions and small talk of an informal conversation (a cue for the chat setting)
CHAT_CUES = re.compile(
    r"\b(nice to meet you|what are you working on|what do you work on|what do you do|where are you from|what brings you|"
    r"i'?m from|i work (at|for|on)|our team|my team|hackathon|startup|linked ?in|github|discord|slack|e-?mail me|"
    r"let'?s (connect|stay in touch|grab)|business card|těší mě|na čem děláš|odkud jsi)", re.I)

# a line that asks the listener something (English or Czech)
ASK_YOU = re.compile(
    r"\b(does (that|this|it) make sense|makes? sense\?|is (that|this|it) clear|what would you|how would you|which "
    r"(one )?would you|why would you|what do you (think|use|mean|expect|get|say)|how do you|do you (know|have|see|agree|"
    r"want|think|remember|use|understand|follow|mean)|have you|would you|could you|can you|did you|are you|were you|will "
    r"you|any (questions|thoughts|ideas|comments)|what'?s your|what about you|and you\b|your (take|view|opinion|plan|"
    r"status)|(dává|dava) to smysl|rozumíš|rozumis|chápeš|chapes|co (si )?myslíš|co (si )?myslis|jak bys|co bys|kter[ýé] "
    r"bys|použil[a]? bys|zkusil[a]? bys|udělal[a]? bys|máš|víš|znáš|umíš|jak jsi na tom|a ty\b)", re.I)

FIELD = re.compile(r"^[\s*#>_-]*(HEARD|BY|REPLY|REFS|ASK_REFS|ASK|TYPE|WHY|ANSWERED)[\s*_]*:[\s*_]*(.*)$", re.I)


def parse_clock(s, default: float) -> float:
    m = re.fullmatch(r"\s*(?:(\d+):)?(\d+):(\d{2})\s*", str(s or ""))
    if not m:
        return default
    return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3])


def parse_fields(text: str) -> tuple[dict, set]:
    """The fast round's "KEY: value" lines (a value may go on over several lines). Returns the values and the keys
    that are complete (another key follows them)."""
    out, order, key = {}, [], None
    for line in text.split("\n"):
        m = FIELD.match(line)
        if m:
            key = m[1].upper()
            out[key] = m[2]
            order.append(key)
        elif key:
            out[key] += "\n" + line
    return {k: v.strip().strip("*_ ").strip() for k, v in out.items()}, set(order[:-1])


def fix_key(text: str) -> str:
    """A fix's words for comparing two fixes ("the Leonard Jones" and "Leonard Jones" are the same fix)."""
    return re.sub(r"^(the|a|an)\s+", "", re.sub(r"\s+", " ", text.strip().lower()))


def is_none(v) -> bool:
    return str(v or "").strip().strip(" .\"'<>").lower() in ("", "none", "null", "n/a", "-", "no", "nothing")


def labels_of(v: str) -> list:
    return [x.strip().strip("[]") for x in re.split(r";|\n", v or "") if not is_none(x)]


class Agent:
    def __init__(self, llm: LLM, retriever: Retriever, settings: callable):
        self.llm, self.retriever, self.settings = llm, retriever, settings
        self.session: Session | None = None
        self.note = ""
        self.topic = ""
        self.brief: dict | None = None
        self.timings: list = []        # per card: {"tier", "kind", "segment", "lat", "first", "model_s", "t"}
        self._tasks: set = set()
        self._reset()

    def _reset(self) -> None:
        self.new_speech = 0.0          # speech since the last deep round
        self.fast_speech = 0.0         # speech since the last fast round
        self.last_digest = time.time()
        self.last_fast = 0.0
        self.last_prepared_t = -1e9    # session time of the last prepared question
        self.detected = ""             # the deep model's reading of the setting
        self.name_hints: dict = {}     # spk -> a name the conversation gave an unnamed speaker ("I'm Ana")
        self.deep_rounds = 0
        self.arrived: dict = {}        # segment id -> time.monotonic() when on_segment got it
        self.watch: list = []          # [{"item", "vec", "qvec", "used"}] from the brief
        self._watch_m: np.ndarray | None = None
        self._watch_sum: np.ndarray | None = None   # running sum and count of the items' scores (the baseline)
        self._watch_n = 0
        self._qpool: list = []         # (text, unit vector) of every question/clarify shown
        self._rpool: list = []         # (text, unit vector) of every question heard and replied to
        self._digest_task = self._fast_task = self._reply_task = None
        self._pending_reply: dict | None = None
        self._instant_busy, self._instant_next = False, None
        # how each "someone asked you" round ended, by the line's id: pending | card | none (not a question for the
        # user) | failed (no model service, or the call failed). The stage demo's fallback reads it.
        self.reply_watch: dict = {}
        self.claimed_replies: set = set()   # line ids whose reply card exists already (the demo's prepared one)

    # ---------------------------------------------------------------- lifecycle
    def attach(self, session: Session) -> None:
        self.session, self.topic, self.brief = session, "", None
        self._reset()
        if session.prep:
            self.set_prep(session.prep)

    def set_prep(self, brief: dict | None) -> None:
        """The brief prepared for this session (prep.build_brief), or None to drop it. Call it after attach() (attach
        takes session.prep itself), and again whenever the brief is rebuilt. In a meeting or 1:1 the brief's opening
        questions become prepared cards at once; its watch questions wait for their moment (tier 1)."""
        self.brief = brief if isinstance(brief, dict) and brief else None
        shown = {c["title"].strip().lower() for c in self.session.cards} if self.session else set()
        self.watch, self._watch_m, self._watch_sum, self._watch_n = [], None, None, 0
        for w in (self.brief or {}).get("watch") or []:
            if isinstance(w, dict) and str(w.get("q", "")).strip():
                vec = np.asarray(w["vec"], dtype=np.float32) if w.get("vec") is not None else None
                self.watch.append({"item": w, "vec": vec, "qvec": None,
                                   "used": w["q"].strip().lower() in shown})
        if self.session and self.brief and self.setting in ("meeting", "explain", "chat"):
            for o in self.brief.get("opening") or []:
                if isinstance(o, dict) and str(o.get("q", "")).strip() and o["q"].strip().lower() not in shown:
                    self.session.add_card("question", o["q"], o.get("why", ""), t=self.session.elapsed,
                                          refs=self.brief_refs(o.get("refs")), tier="prepared", opening=True)
        if self.watch and all(w["vec"] is not None for w in self.watch):
            self._watch_m = np.stack([w["vec"] / (np.linalg.norm(w["vec"]) or 1.0) for w in self.watch])
        if self.brief:
            self.spawn(self._embed_brief())

    async def _embed_brief(self) -> None:
        """Vectors the brief doesn't carry: the watch items' q + when (for matching) and every prepared question's
        text (for the no-repeat check)."""
        for _ in range(240):   # the embedding model loads with the context at session start
            if self.retriever.ready and self.retriever.model is not None:
                break
            await asyncio.sleep(0.5)
        else:
            return
        loop = asyncio.get_running_loop()
        watch = self.watch
        missing = [w for w in watch if w["vec"] is None]
        if missing:
            texts = [f"{w['item']['q']} {w['item'].get('when', '')}".strip() for w in missing]
            vecs = await loop.run_in_executor(None, self.retriever.embed_many, texts)
            for w, v in zip(missing, vecs):
                w["vec"] = v
        if watch is not self.watch:   # a newer brief arrived meanwhile
            return
        self._watch_m = np.stack([w["vec"] / (np.linalg.norm(w["vec"]) or 1.0) for w in watch]) if watch else None
        qs = [w["item"]["q"] for w in watch]
        if self.session:
            qs += [c["title"] for c in self.session.cards if c.get("opening")]
        if qs:
            vecs = await loop.run_in_executor(None, self.retriever.embed_many, qs)
            for w, v in zip(watch, vecs):
                w["qvec"] = v
            for q, v in zip(qs[len(watch):], vecs[len(watch):]):
                self._qpool.append((q, v))
            for w in watch:
                if w["used"]:
                    self._qpool.append((w["item"]["q"], w["qvec"]))

    def spawn(self, coro) -> asyncio.Task:
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    def cancel(self, keep: set = frozenset()) -> int:
        """Cancel the running tasks except those in keep (the stage demo's reset: nothing of the old session may
        write into the next one). Returns how many were cancelled."""
        n = 0
        for t in list(self._tasks):
            if t not in keep and not t.done():
                t.cancel()
                n += 1
        return n

    async def ready(self) -> bool:
        if not await self.llm.check():
            self.note = "no model service answers (" + ", ".join(p["name"] for p in self.llm.providers) + ")"
            return False
        if self.note.startswith("no model service"):
            self.note = ""
        return True

    async def search(self, query: str, k_papers: int = 5, k_meetings: int = 3, k_files: int = 3) -> list:
        if not self.retriever.ready:
            return []
        loop = asyncio.get_running_loop()
        exclude = self.session.id if self.session else None
        return await loop.run_in_executor(
            None, lambda: self.retriever.search(query, k_papers, k_meetings, exclude, k_files=k_files))

    async def embed(self, text: str) -> np.ndarray | None:
        if not self.retriever.ready or self.retriever.model is None:
            return None
        return await asyncio.get_running_loop().run_in_executor(None, self.retriever.embed, text)

    # ---------------------------------------------------------------- the setting
    @property
    def setting(self) -> str:
        """talk | meeting | explain | chat: what the agent assumes it is listening to ("auto" until it can tell)."""
        return self.setting_info()[0]

    @property
    def setting_source(self) -> str:
        """Why: chosen (Session.kind), brief, transcript (the deep model), speakers (their shares), default."""
        return self.setting_info()[1]

    def setting_info(self) -> tuple[str, str]:
        kind = self.session.kind if self.session else "auto"
        if kind in ("talk", "lecture"):
            return "talk", "chosen"
        if kind in ("meeting", "explain", "chat"):
            return kind, "chosen"
        b = (self.brief or {}).get("setting")
        if b in SETTINGS:
            return b, "brief"
        if self.detected in SETTINGS:
            return self.detected, "transcript"
        h = self.speaker_setting()
        return (h, "speakers") if h else ("auto", "default")

    def speaker_shares(self, seconds: float = 300) -> list:
        """[(label, share of the speech)] over the last `seconds`, largest first (lines with a speaker only)."""
        sess = self.session
        if not sess or not sess.segments:
            return []
        end = sess.segments[-1]["end"]
        nums, names = self.speaker_numbers(), self.me_names()
        dur: dict = {}
        for s in sess.segments:
            if (s["end"] >= end - seconds and not (s.get("hidden") or s.get("bg") or s.get("faint"))
                    and (s.get("spk") or s.get("speaker"))):
                who = self.who(s, nums, names)
                dur[who] = dur.get(who, 0.0) + max(0.0, s["end"] - s["start"])
        total = sum(dur.values())
        if total <= 0:
            return []
        return sorted(((k, v / total, v) for k, v in dur.items()), key=lambda x: -x[1])

    def speaker_setting(self) -> str:
        """A first guess before the deep model has read the transcript. Introductions and small talk -> chat. One
        voice holding >= 60% of the speech -> explain when the user answers it or it keeps checking on the listener
        ("does that make sense?"), else talk (the user listens silently). Three or more voices -> meeting; two
        balanced ones -> chat with small-talk cues, else meeting."""
        sess = self.session
        if not sess:
            return ""
        end = sess.segments[-1]["end"] if sess.segments else 0.0
        lines = [s for s in sess.segments[-120:] if s["end"] >= end - 300
                 and not (s.get("hidden") or s.get("bg") or s.get("faint"))]
        cues = sum(1 for s in lines if CHAT_CUES.search(s.get("en") or s["text"]))
        shares = self.speaker_shares()
        if cues >= 2 and len(shares) != 1:
            return "chat"
        if sum(x[2] for x in shares) < 40:
            return ""
        major = [x for x in shares if x[1] >= 0.12]
        if len(major) >= 3:
            return "meeting"
        if shares[0][1] >= 0.6:
            names, nums = self.me_names(), self.speaker_numbers()
            mine = sum(1 for s in lines if self.is_me(s, names))
            checks = sum(1 for s in lines if self.who(s, nums, names) == shares[0][0] and ASK_YOU.search(s["text"]))
            return "explain" if mine >= 2 or checks >= 2 else "talk"
        return "chat" if cues else "meeting"

    # ---------------------------------------------------------------- the transcript as the model reads it
    def speaker_numbers(self) -> dict:
        """Unnamed speaker clusters are "Speaker 1", "Speaker 2"... in the order they first spoke."""
        nums: dict = {}
        for s in self.session.segments if self.session else []:
            spk = s.get("spk") or ""
            if spk and spk not in nums and not s.get("speaker"):
                nums[spk] = len(nums) + 1
        return nums

    def me_names(self) -> set:
        """Speaker names that mean the user ("Me", or settings["my_name"])."""
        mine = str(self.settings().get("my_name") or "").strip().lower()
        return ME_NAMES | ({mine} if mine else set())

    def is_me(self, seg: dict, names: set | None = None) -> bool:
        name = (seg.get("speaker") or "").strip().lower()
        return bool(name) and name in (names if names is not None else self.me_names())

    def who(self, s: dict, nums: dict | None = None, names: set | None = None) -> str:
        name = (s.get("speaker") or "").strip()
        if name:
            return "Me" if self.is_me(s, names) else name
        spk = s.get("spk") or ""
        if not spk:
            return ""
        nums = nums if nums is not None else self.speaker_numbers()
        hint = self.name_hints.get(spk)
        return f"Speaker {nums.get(spk, len(nums) + 1)}" + (f" (probably {hint})" if hint else "")

    def render(self, segs: list, ids: bool = True) -> str:
        nums, names = self.speaker_numbers(), self.me_names()
        out = []
        for s in segs:
            if s.get("bg"):
                continue
            who = self.who(s, nums, names)
            out.append(f"[{clock(s['start'])}] {s['id'] + ' ' if ids else ''}{'(faint) ' if s.get('faint') else ''}"
                       f"{who + ': ' if who else ''}{Session.english(s)}")
        return "\n".join(out)

    def header(self) -> str:
        sess = self.session
        shares = self.speaker_shares()
        who = ", ".join(f"{k} {round(100 * v)}%" for k, v, _ in shares[:6])
        mine, names = str(self.settings().get("my_name") or "").strip(), self.me_names()
        me = (f"Lines by \"Me\"{' (' + mine + ')' if mine else ''} are the researcher's own."
              if any(self.is_me(s, names) for s in sess.segments[-200:]) else
              "The researcher's own lines may appear under their name or as an unnamed speaker.")
        return (f"Session: \"{sess.title}\", {clock(sess.elapsed)} in. Setting: {self.setting}. "
                f"Speakers (share of the last 5 min of speech): {who or 'not known'}. {me}")

    def brief_text(self) -> str:
        b = self.brief
        if not b:
            return "BRIEF: none was prepared for this session."
        out = ["BRIEF prepared before the session (from the researcher's note, files and earlier meetings):"]
        if b.get("title"):
            out.append(f"Title: {b['title']}")
        if b.get("summary"):
            out.append(f"What it will likely be about: {b['summary']}")
        if b.get("people"):
            out.append("People: " + "; ".join(map(str, b["people"])))
        if b.get("know"):
            out.append("Have in mind:\n" + "\n".join(f"- {k}" for k in b["know"]))
        threads = [t for t in b.get("threads") or [] if isinstance(t, dict) and t.get("text")]
        if threads:
            out.append("Open threads from earlier meetings:\n" + "\n".join(
                f"- {t['text']}" + (f" [{'; '.join(self.ref_label(r) for r in t.get('refs') or [])}]"
                                    if t.get("refs") else "") for t in threads))
        if b.get("terms"):
            out.append("Terms likely to come up: " + ", ".join(map(str, b["terms"])))
        return "\n".join(out)

    @staticmethod
    def ref_label(r) -> str:
        return r.get("label", "") if isinstance(r, dict) else str(r)

    @staticmethod
    def brief_refs(refs) -> list:
        """The brief's refs are ref dicts already (prep.py); plain labels are kept as minimal refs."""
        out = []
        for r in refs or []:
            if isinstance(r, dict) and r.get("label"):
                out.append(r)
            elif isinstance(r, str) and r.strip():
                out.append({"kind": "file", "label": r.strip(), "text": "", "meeting": None, "t": None, "doi": None})
        return out

    def system(self, task: str) -> str:
        """Stable for a session (persona, setting, brief, then the task's rules), so the service can reuse its prefix."""
        return f"{PERSONA}\n\n{SETTING_RULES[self.setting]}\n\n{BACKGROUND}\n\n{self.brief_text()}\n\n{task}"

    @staticmethod
    def excerpts(docs: list, limit: int = 500) -> str:
        if not docs:
            return "(none found)"
        return "\n".join(f"[{d['label']}] {as_ref(d, limit)['text']}" for d in docs)

    @staticmethod
    def refs_for(labels, docs: list) -> list:
        """The excerpts the model cited, by label (also when it dropped the label's ", p. 3" or ", 1:47" tail)."""
        by = {d["label"]: d for d in docs}
        out = []
        for lab in labels or []:
            for one in str(lab).split(";"):
                one = one.strip().strip("[]").strip()
                d = by.get(one)
                if d is None and len(one) >= 8:
                    d = next((x for x in docs if x["label"].startswith(one) or one.startswith(x["label"])), None)
                if d and as_ref(d) not in out:
                    out.append(as_ref(d))
        return out

    def slides_text(self, limit: int = 3, max_chars: int = 900) -> str:
        done = [p for p in self.session.photos if p.get("slide_text")][-limit:]
        if not done:
            return "(none)"
        return "\n\n".join(f"[{clock(p['t'])}] {p['slide_text'][:max_chars]}" for p in done)

    def earlier_questions(self, n: int = 30, ids: bool = False) -> str:
        cs = [c for c in self.session.cards if c["kind"] in ("question", "clarify")][-n:]
        if ids:
            return "\n".join(f"- [{c['id']}] {c['title']}" + (" (answered)" if c.get("answered") else "")
                             for c in cs) or "(none)"
        return "\n".join(f"- {c['title']}" for c in cs) or "(none)"

    def earlier_fixes(self) -> str:
        fx = [c["title"] for c in self.session.cards if c["kind"] == "fix"]
        return "\n".join(f"- {t}" for t in fx) or "(none)"

    def earlier_replies(self, n: int = 6) -> str:
        qs = [c["title"] for c in self.session.cards if c["kind"] == "reply"][-n:]
        return "\n".join(f"- {q}" for q in qs) or "(none)"

    # ---------------------------------------------------------------- cards
    async def novel(self, text: str, pool: list, thr: float = REPEAT_COS) -> np.ndarray | bool:
        """False when text repeats something in pool (cosine > thr, or the same words); else its vector (or True when
        the embedding model isn't loaded), which the caller adds to the pool once the card exists."""
        key = text.strip().lower()
        if any(t.strip().lower() == key for t, _ in pool):
            return False
        v = await self.embed(text)
        if v is None:
            return True
        if any(pv is not None and float(pv @ v) > thr for _, pv in pool):
            return False
        return v

    def remember(self, text: str, v, pool: list) -> None:
        pool.append((text, v if isinstance(v, np.ndarray) else None))
        if pool is self._qpool and isinstance(v, np.ndarray):   # a prepared question that was just asked is spent
            for w in self.watch:
                if not w["used"] and w["qvec"] is not None and float(w["qvec"] @ v) > REPEAT_COS:
                    w["used"] = True

    def card(self, kind: str, title: str, detail: str, trigger: dict | None, tier: str, **extra) -> dict:
        """add_card plus the latency from the triggering line's arrival."""
        lat = None
        if trigger is not None and trigger.get("id") in self.arrived:
            lat = round(time.monotonic() - self.arrived[trigger["id"]], 2)
        t = extra.pop("t", None)
        if t is None:
            t = trigger["end"] if trigger else None
        c = self.session.add_card(kind, title, detail, t=t, segment_ids=[trigger["id"]] if trigger else [],
                                  tier=tier, lat=lat, **extra)
        self.timings.append({"tier": tier, "kind": kind, "segment": trigger["id"] if trigger else None, "lat": lat,
                             "card": c["id"], "t": c["t"]})
        return c

    # ---------------------------------------------------------------- live
    def on_segment(self, seg: dict) -> None:
        """A new transcript line, on the event loop. Returns at once; the work runs in tasks."""
        if not self.session or seg.get("bg"):
            return
        self.arrived[seg["id"]] = time.monotonic()
        if seg.get("faint"):   # probably someone nearby: shown to the model (marked), triggers nothing
            return
        dur = max(0.0, seg["end"] - seg["start"])
        self.new_speech += dur
        self.fast_speech += dur
        s = self.settings()
        auto = bool(s.get("auto_questions", True))
        if auto and self.watch:
            self.instant(seg)
        if s.get("auto_replies", True) and self.asks_me(seg):
            self.start_fast(seg, heard=True)
        elif (auto and s.get("fast_questions", True) and self.fast_speech >= float(s.get("fast_every_s", FAST_EVERY_S))
              and time.monotonic() - self.last_fast >= FAST_GAP_S and not self.fast_running):
            self.start_fast(seg)
        every = float(s.get("deep_every_s", DEEP_EVERY_S))
        if (auto and self.new_speech >= (every if self.deep_rounds else min(every, DEEP_FIRST_S))
                and time.time() - self.last_digest > 40 and not self.digest_running):
            self.start_digest()

    def asks_me(self, seg: dict) -> bool:
        """Does this line look like a question to the user? Only in a meeting or 1:1 (or auto); in a talk only the
        explicit forms ("any questions?")."""
        if self.is_me(seg) or not self.session or seg.get("faint") or seg.get("bg"):
            return False
        kind = self.session.kind
        if kind in ("talk", "lecture"):
            return False
        text = (seg.get("text") or "").strip()
        direct = bool(ASK_YOU.search(text))
        if self.setting == "talk":
            return direct
        return direct or text.endswith("?")

    @property
    def fast_running(self) -> bool:
        return self._fast_task is not None and not self._fast_task.done()

    def start_fast(self, seg: dict, heard: bool = False) -> None:
        if not self.session:
            return
        if heard:   # its own slot, so a periodic round in flight doesn't delay the reply
            if self._reply_task is not None and not self._reply_task.done():
                self._pending_reply = seg
                return
            self._reply_task = self.spawn(self._fast(seg, heard=True))
        elif not self.fast_running:
            self._fast_task = self.spawn(self._fast(seg))

    # tier 1 ---------------------------------------------------------
    def instant(self, seg: dict) -> None:
        if self._instant_busy:   # one at a time; the newest line waits
            self._instant_next = seg
            return
        self._instant_busy = True
        self.spawn(self._instant(seg))

    def window_text(self, seg: dict, seconds: float = INSTANT_WINDOW_S) -> str:
        segs = [s for s in self.session.segments if seg["end"] - seconds <= s["end"] <= seg["end"]
                and not (s.get("hidden") or s.get("bg") or s.get("faint"))]
        return " ".join(s.get("en") or s["text"] for s in segs)

    async def _instant(self, seg: dict) -> None:
        try:
            while seg is not None:
                if self._watch_m is not None and any(not w["used"] for w in self.watch):
                    v = await self.embed(self.window_text(seg))
                    if v is not None:
                        await self.match_watch(v, seg)
                seg, self._instant_next = self._instant_next, None
        finally:
            self._instant_busy = False

    def watch_scores(self, v: np.ndarray) -> np.ndarray:
        return self._watch_m @ v

    async def match_watch(self, v: np.ndarray, seg: dict) -> None:
        if len(self.watch) != len(self._watch_m):
            return
        cos = self.watch_scores(v)
        base = self._watch_sum / self._watch_n if self._watch_n >= 4 else np.full(len(cos), float(np.median(cos)))
        self._watch_sum = cos.copy() if self._watch_sum is None else self._watch_sum + cos
        self._watch_n += 1
        live = [i for i, w in enumerate(self.watch) if not w["used"]]
        if not live or seg["end"] - self.last_prepared_t < INSTANT_GAP_S:
            return
        s = self.settings()
        lo, margin = float(s.get("instant_min", INSTANT_MIN)), float(s.get("instant_margin", INSTANT_MARGIN))
        cand = [i for i in live if cos[i] >= lo and cos[i] - base[i] >= margin]
        if not cand:
            return
        best = max(cand, key=lambda i: cos[i] - base[i])
        w = self.watch[best]
        w["used"] = True
        item = w["item"]
        if w["qvec"] is not None and (
                any(pv is not None and float(pv @ w["qvec"]) > REPEAT_COS for _, pv in self._qpool)
                or any(pv is not None and float(pv @ w["qvec"]) > 0.8 for _, pv in self._rpool[-4:])):
            return   # the fast or deep tier asked it already, or someone just asked the user the same
        self.last_prepared_t = seg["end"]
        self.card("question", item["q"], item.get("why", ""), seg, "prepared", refs=self.brief_refs(item.get("refs")),
                  score=round(float(cos[best]), 3), rise=round(float(cos[best] - base[best]), 3))
        self.remember(item["q"], w["qvec"], self._qpool)

    # tier 2 ---------------------------------------------------------
    def question_due(self) -> bool:
        """May the fast tier add a question card now? Not within QUESTION_GAP_S of the last one (any tier)."""
        gap = float(self.settings().get("question_gap_s") or QUESTION_GAP_S.get(self.setting, 30))
        last = max((c["created_at"] for c in self.session.cards
                    if c["kind"] in ("question", "clarify") and not c.get("opening")), default=0.0)
        return time.time() - last >= gap

    def fast_user(self, window: list, docs: list, seg: dict, heard: bool) -> str:
        sess = self.session
        who = self.who(seg) or "an unnamed speaker"
        if heard:
            ask = (f"The newest line ({seg['id']}, {who}) looks like a question: \"{Session.english(seg)}\". If it is "
                   "addressed to the researcher (or to the room) and waits for an answer, draft the reply."
                   + ("" if self.question_due() else " Write ASK: none this round."))
        else:
            ask = "Check the newest lines for a question to the researcher that still waits for an answer"
            ask += (", and whether one question is worth saying now." if self.question_due() else
                    ". A question was shown moments ago: write ASK: none this round.")
        return (f"{self.header()}\n\n"
                f"Running notes (from the last deep pass):\n{sess.notes or '(none yet)'}\n\n"
                f"Questions already on screen (don't repeat or rephrase):\n{self.earlier_questions(15, ids=True)}\n\n"
                f"Replies already drafted:\n{self.earlier_replies()}\n\n"
                f"Excerpts a search found for the last lines (label, then text):\n{self.excerpts(docs, 380)}\n\n"
                f"Transcript, last ~{FAST_WINDOW_S} s (machine transcription with recognition errors; \"Name:\" is the "
                f"speaker):\n{self.render(window, ids=False)}\n\n{ask}")

    async def fast_prompt(self, seg: dict, heard: bool) -> tuple[list, list]:
        """The fast round's messages (and the excerpts they quote): ~90 s of transcript up to the newest line, and
        3 excerpts found for the last few lines."""
        window = self.session.window(seconds=FAST_WINDOW_S, max_words=900)
        query = " ".join(Session.english(s) for s in [s for s in window if not s.get("faint")][-5:])
        if heard:
            query = f"{Session.english(seg)} {query}"
        if self.topic:
            query = f"{self.topic}. {query}"
        files = self.retriever.files is not None
        docs = await self.search(query, k_papers=1 if files else 2, k_meetings=1, k_files=1 if files else 0)
        return [{"role": "system", "content": self.system(FAST_RULES)},
                {"role": "user", "content": self.fast_user(window, docs, seg, heard)}], docs

    async def _fast(self, seg: dict, heard: bool = False) -> None:
        sess = self.session
        if heard:
            self.reply_watch[seg["id"]] = "pending"
        try:
            if not sess or not await self.ready():
                if heard:
                    self.reply_watch[seg["id"]] = "failed"
                return
            self.fast_speech, self.last_fast = 0.0, time.monotonic()
            msgs, docs = await self.fast_prompt(seg, heard)
            await self.run_fast(msgs, docs, seg, heard)
        except Exception:
            self.note = "fast round failed: " + traceback.format_exc(limit=1)[-160:]
            if heard and self.reply_watch.get(seg["id"]) == "pending":
                self.reply_watch[seg["id"]] = "failed"
        finally:
            if heard and self.reply_watch.get(seg["id"]) == "pending":
                self.reply_watch[seg["id"]] = "none"
            if heard and self._pending_reply is not None:
                nxt, self._pending_reply = self._pending_reply, None
                self._reply_task = self.spawn(self._fast(nxt, heard=True))

    async def run_fast(self, msgs: list, docs: list, seg: dict, heard: bool) -> None:
        sess = self.session
        s = self.settings()
        stats: dict = {}
        buf, reply, last_up, hv = "", None, 0.0, None
        drop_reply = False

        def reply_fields(f: dict) -> tuple[str, str, str]:
            return f.get("HEARD", ""), f.get("BY", ""), f.get("REPLY", "")

        def asker(by: str) -> str:   # the line's own speaker name when it has one, else the model's reading
            if heard and seg.get("speaker"):
                return self.who(seg)
            return by if not is_none(by) else self.who(seg)

        try:
            async for d in self.llm.stream(msgs, model="fast", effort="low", max_tokens=1500,
                                           think=int(s.get("fast_think", FAST_THINK)), timeout=45, stats=stats,
                                           first_timeout=FIRST_TIMEOUT_S):
                buf += d
                f, done = parse_fields(buf)
                q, by, text = reply_fields(f)
                if drop_reply or "HEARD" not in done or is_none(q):
                    continue
                if hv is None:   # is it a question we already replied to?
                    hv = await self.novel(q, self._rpool, 0.88)
                    if hv is False:
                        drop_reply = True
                        continue
                if seg["id"] in self.claimed_replies and reply is None:   # the demo's prepared reply is shown
                    drop_reply = True
                    continue
                if reply is None and len(text.split()) >= 4:
                    reply = self.card("reply", q, text, seg, "fast", asked_by=asker(by), asked_spk=seg.get("spk", ""),
                                      streaming=True)
                    self.reply_watch[seg["id"]] = "card"
                    self.remember(q, hv, self._rpool)
                    last_up = time.monotonic()
                elif reply is not None and time.monotonic() - last_up > 0.25:
                    sess.update_card(reply["id"], detail=text)
                    last_up = time.monotonic()
        except LLMError as exc:
            self.note = f"fast round failed: {str(exc)[:160]}"
            if reply is not None:
                sess.update_card(reply["id"], streaming=False)
            elif heard:
                self.reply_watch[seg["id"]] = "failed"
            return
        f, _ = parse_fields(buf)
        q, by, text = reply_fields(f)
        if not drop_reply and not is_none(q) and (not text or is_none(text)) and reply is None:
            # heard, but the draft is missing (it happens at low effort): show the question now, the check writes it
            hv = hv if hv is not None else await self.novel(q, self._rpool, 0.88)
            if hv is not False and seg["id"] not in self.claimed_replies:
                reply = self.card("reply", q, "", seg, "fast", asked_by=asker(by), asked_spk=seg.get("spk", ""),
                                  streaming=False)
                self.reply_watch[seg["id"]] = "card"
                self.remember(q, hv, self._rpool)
                self.spawn(self._refine(reply["id"], msgs, docs, seg))
        elif not drop_reply and not is_none(q) and text and not is_none(text):
            if reply is None:
                hv = hv if hv is not None else await self.novel(q, self._rpool, 0.88)
                if hv is not False and seg["id"] not in self.claimed_replies:
                    reply = self.card("reply", q, text, seg, "fast", asked_by=asker(by), asked_spk=seg.get("spk", ""),
                                      streaming=False,
                                      refs=self.refs_for(labels_of(f.get("REFS", "")), docs))
                    self.reply_watch[seg["id"]] = "card"
                    self.remember(q, hv, self._rpool)
            else:
                sess.update_card(reply["id"], detail=text, streaming=False,
                                 refs=self.refs_for(labels_of(f.get("REFS", "")), docs))
            if reply is not None and s.get("refine_replies", True):
                self.spawn(self._refine(reply["id"], msgs, docs, seg))
        elif reply is not None:
            sess.update_card(reply["id"], streaming=False)
        ask = f.get("ASK", "")
        if not is_none(ask) and len(ask.split()) >= 4 and self.question_due():
            v = await self.novel(ask, self._qpool)
            if v is not False:
                kind = "clarify" if "clarif" in f.get("TYPE", "").lower() else "question"
                self.card(kind, ask, "" if is_none(f.get("WHY")) else f.get("WHY", ""), seg, "fast",
                          refs=self.refs_for(labels_of(f.get("ASK_REFS", "")), docs))
                self.remember(ask, v, self._qpool)
        for cid in re.findall(r"c\d{4}", f.get("ANSWERED", "")):
            c = sess.card(cid)
            if c and c["kind"] in ("question", "clarify") and not c.get("answered") and c["status"] in ("new", "pinned"):
                sess.update_card(cid, answered=True)
                self.timings.append({"tier": "answered", "card": cid, "segment": seg["id"], "t": seg["end"]})
        self.timings.append({"tier": "fast-call", "segment": seg["id"], "heard": heard, "first": stats.get("first"),
                             "model_s": stats.get("total"), "reasoning_chars": stats.get("reasoning_chars"),
                             "retried": stats.get("retried"), "lat": round(time.monotonic() - self.arrived.get(
                                 seg["id"], time.monotonic()), 2), "out": buf.strip()})

    async def _refine(self, cid: str, msgs: list, docs: list, seg: dict) -> None:
        """Write the reply again with more thinking (the fast draft gets hard questions wrong now and then: "what
        would you use as the reference state?" was answered against what the explainer had just said 3 times in 4)
        and replace the card's text. The card has checking=True meanwhile, then refined=True."""
        sess = self.session
        sess.update_card(cid, checking=True)
        stats, buf = {}, ""
        try:
            async for d in self.llm.stream(msgs, model="fast", effort=REFINE_EFFORT, max_tokens=3000, think=400,
                                           timeout=60, stats=stats, first_timeout=15):
                buf += d
        except LLMError as exc:
            self.note = f"reply check failed: {str(exc)[:160]}"
            sess.update_card(cid, checking=False)
            return
        f, _ = parse_fields(buf)
        text = f.get("REPLY", "")
        c = sess.card(cid)
        if c is None:
            return
        if is_none(f.get("HEARD")) or not text or is_none(text) or c.get("status") == "dismissed":
            if c.get("detail"):
                sess.update_card(cid, checking=False)
            else:   # no draft and nothing better: the question didn't need a reply after all
                sess.update_card(cid, checking=False, status="dismissed")
            return
        refs = self.refs_for(labels_of(f.get("REFS", "")), docs) or c.get("refs") or []
        lat = round(time.monotonic() - self.arrived.get(seg["id"], time.monotonic()), 2)
        sess.update_card(cid, detail=text, refs=refs, checking=False, refined=True, refine_lat=lat,
                         draft=c.get("detail", ""))
        self.timings.append({"tier": "refine", "kind": "reply", "segment": seg["id"], "lat": lat,
                             "first": stats.get("first"), "model_s": stats.get("total"), "card": cid})

    # tier 3 ---------------------------------------------------------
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
        self.deep_rounds += 1
        trigger = sess.segments[-1]
        window = sess.window(seconds=240)
        recent = " ".join(Session.english(s) for s in sess.window(seconds=100, max_words=400) if not s.get("faint"))
        docs = await self.search(f"{self.topic}. {recent}" if self.topic else recent)
        user = (f"{self.header()}\n\n"
                f"Running notes so far:\n{sess.notes or '(none yet)'}\n\n"
                f"Slides or board photographed (most recent last):\n{self.slides_text()}\n\n"
                f"Transcript, last ~4 minutes (machine transcription; segment ids for fixes; \"Name:\" is the "
                f"speaker):\n{self.render(window)}\n\n"
                f"Excerpts a search found for this passage (label, then text):\n{self.excerpts(docs)}\n\n"
                f"Questions already on screen (don't repeat or rephrase):\n{self.earlier_questions()}\n\n"
                f"Fixes already proposed:\n{self.earlier_fixes()}\n\n"
                f"JSON shape:\n{DIGEST_SCHEMA}")
        t0 = time.monotonic()
        try:
            s = self.settings()
            effort = s.get("digest_effort", "low")
            out = parse_json(await self.llm.chat(
                [{"role": "system", "content": self.system(DIGEST_RULES)}, {"role": "user", "content": user}],
                model=s.get("digest_model", "deep"), effort=effort, max_tokens=9000,
                think={"low": 1200, "medium": 4000, "high": 7000}.get(effort, 4000)))
        except (LLMError, ValueError) as exc:
            self.note = f"questions failed: {str(exc)[:160]}"
            return
        except Exception:
            self.note = "questions failed: " + traceback.format_exc(limit=1)[-160:]
            return
        if not isinstance(out, dict):
            return
        if out.get("setting") in SETTINGS:
            self.detected = out["setting"]
        by_label = {f"speaker {n}": spk for spk, n in self.speaker_numbers().items()}
        for h in out.get("names") or []:
            if isinstance(h, dict) and str(h.get("name", "")).strip():
                spk = by_label.get(str(h.get("speaker", "")).split("(")[0].strip().lower())
                if spk and not any(s.get("speaker") for s in sess.segments if s.get("spk") == spk):
                    self.name_hints[spk] = str(h["name"]).strip()[:40]
        keep = []
        for key in ("questions", "clarify"):
            for q in (out.get(key) or [])[:1]:
                if isinstance(q, dict) and str(q.get("q", "")).strip():
                    v = await self.novel(q["q"], self._qpool)
                    if v is not False:
                        self.remember(q["q"], v, self._qpool)
                        keep.append(q)
        out = dict(out, questions=[q for q in out.get("questions") or [] if q in keep],
                   clarify=[q for q in out.get("clarify") or [] if q in keep])
        self.apply_digest(out, window, docs, trigger=trigger, model_s=round(time.monotonic() - t0, 1))

    def apply_digest(self, out: dict, window: list, docs: list, trigger: dict | None = None,
                     model_s: float | None = None) -> None:
        sess = self.session
        end_t = window[-1]["end"] if window else sess.elapsed
        if isinstance(out.get("notes"), str) and out["notes"].strip():
            sess.notes = out["notes"].strip()
        topic = out.get("topic")
        if isinstance(topic, dict) and topic.get("title") and topic["title"].strip().lower() != self.topic.lower():
            self.topic = topic["title"].strip()
            sess.add_card("topic", self.topic, topic.get("detail", ""), t=window[0]["start"] if window else end_t,
                          tier="deep")
        for key in ("questions", "clarify"):
            for q in out.get(key) or []:
                if isinstance(q, dict) and q.get("q"):
                    self.card("question" if key == "questions" else "clarify", q["q"], q.get("why", ""), trigger,
                              "deep", t=parse_clock(q.get("at"), end_t),
                              refs=self.refs_for(q.get("refs"), docs) if key == "questions" else [], model_s=model_s)
        ids = {s["id"] for s in window}
        for f in out.get("fixes") or []:
            if (not isinstance(f, dict) or not f.get("from") or not f.get("to")
                    or f["from"].strip().lower() == f["to"].strip().lower()):   # case-only changes aren't worth a card
                continue
            seg = sess.segment(str(f.get("segment", "")))
            if seg is None or seg["id"] not in ids or not find_phrase(seg["text"], f["from"]):
                seg = next((s for s in reversed(window) if find_phrase(s["text"], f["from"])), None)
            if seg is None:   # the model quoted words that aren't there: drop it
                continue
            pair = (fix_key(f["from"]), fix_key(f["to"]))
            same = next((c for c in sess.cards if c["kind"] == "fix" and c.get("fix")
                         and (fix_key(c["fix"]["from"]), fix_key(c["fix"]["to"])) == pair), None)
            if same is not None and same["status"] == "dismissed":
                continue
            if same is not None and same["status"] in ("new", "pinned"):   # the same fix again: one card, more lines
                if seg["id"] not in same["segment_ids"]:
                    sess.update_card(same["id"], segment_ids=same["segment_ids"] + [seg["id"]])
                continue
            sess.add_card("fix", f"{f['from'].strip()} → {f['to'].strip()}", f.get("why", ""), t=seg["start"],
                          segment_ids=[seg["id"]], fix={"from": f["from"].strip(), "to": f["to"].strip()}, tier="deep")
        sess.changed()

    # ---------------------------------------------------------------- photos
    def explain_photo(self, pid: str, more: bool = False) -> asyncio.Task:
        return self.spawn(self._explain_photo(pid, more))

    async def _explain_photo(self, pid: str, more: bool = False) -> None:
        """more: the photo already shows a prepared explanation (the stage demo): the live one goes into its "more"
        fields (more, more_questions, more_refs; more_error when it fails) and adds no question cards."""
        sess = self.session
        photo = sess.photo(pid) if sess else None
        if photo is None:
            return
        if not await self.ready():
            if more:
                sess.update_photo(pid, status="done", more_error=self.note)
            else:
                sess.update_photo(pid, status="error", error=self.note)
            return
        setting = self.setting
        what = {"talk": "A slide", "explain": "The board", "meeting": "A screen or board", "chat": "Something",
                "auto": "A slide or board"}[setting]
        try:
            if not photo.get("slide_text"):
                sess.update_photo(pid, status="reading", error="")
                read = await self.llm.chat([{"role": "user", "content": [{"type": "text", "text": READ_PROMPTS[setting]},
                                                                          image_part(sess.photo_bytes(pid))]}],
                                           model="fast", effort="low", max_tokens=4000, think=800, timeout=300)
                sess.update_photo(pid, slide_text=read.strip())
            sess.update_photo(pid, status="explaining")
            around = [s for s in sess.segments if photo["t"] - 150 <= s["end"] and s["start"] <= photo["t"] + 60
                      and not s.get("hidden")]
            slide = sess.photo(pid)["slide_text"]
            docs = await self.search(slide[:1500] + " " + " ".join(Session.english(s) for s in around)[-1200:], 5, 3)
            user = (f"{self.header()}\n\n{what} was photographed at {clock(photo['t'])}.\n\n"
                    f"What the photo shows (read by a vision model):\n{slide}\n\n"
                    f"What was said around it (machine transcript):\n{self.render(around, ids=False) or '(nothing yet)'}\n\n"
                    f"Running notes:\n{sess.notes or '(none yet)'}\n\n"
                    f"Excerpts from the group's papers and earlier meetings (label, then text):\n{self.excerpts(docs)}\n\n"
                    f"Questions already on screen (don't repeat):\n{self.earlier_questions()}")
            out = parse_json(await self.llm.chat(
                [{"role": "system", "content": self.system(EXPLAIN_PROMPTS[setting])}, {"role": "user", "content": user}],
                model=self.photo_model(), effort=self.settings().get("photo_effort", "low"), max_tokens=8000,
                think=3500))
        except (LLMError, ValueError, OSError) as exc:
            if more:
                sess.update_photo(pid, status="done", more_error=str(exc)[:200])
            else:
                sess.update_photo(pid, status="error", error=str(exc)[:200])
            return
        qs = [q for q in out.get("questions") or [] if isinstance(q, dict) and q.get("q")]
        cl = [q for q in out.get("clarify") or [] if isinstance(q, dict) and q.get("q")]
        refs = self.refs_for(out.get("refs"), docs)
        if more:
            sess.update_photo(pid, status="done", more=str(out.get("explanation", "")).strip(),
                              more_questions=[q["q"] for q in qs + cl], more_refs=refs, more_error="")
            return
        sess.update_photo(pid, status="done", explanation=str(out.get("explanation", "")).strip(),
                          questions=[q["q"] for q in qs], clarify=[q["q"] for q in cl], refs=refs, error="")
        for kind, items in (("question", qs), ("clarify", cl)):
            for q in items:
                v = await self.novel(q["q"], self._qpool)
                if v is False:
                    continue
                sess.add_card(kind, q["q"], q.get("why", ""), t=photo["t"], photo_id=pid, tier="photo",
                              refs=self.refs_for(q.get("refs"), docs) if kind == "question" else [])
                self.remember(q["q"], v, self._qpool)

    def photo_model(self) -> str:
        return "deep" if self.settings().get("photo_model") == "deep" else "fast"

    # ---------------------------------------------------------------- the user's own question
    def ask(self, prompt: str, deep: bool = False) -> None:
        """An answer card whose detail streams in (streaming=True until it is complete). deep: the deep model (GLM 5.3,
        ~20-40 s; at medium effort it took 93 s) instead of the fast one (first words in about a second)."""
        if self.session:
            self.spawn(self._ask(prompt, deep))

    async def _ask(self, prompt: str, deep: bool = False) -> None:
        sess = self.session
        t0 = time.monotonic()
        card = sess.add_card("answer", prompt, "", streaming=True, tier="deep" if deep else "fast")
        if not await self.ready():
            sess.update_card(card["id"], detail=f"Can't answer now: {self.note}", streaming=False)
            return
        window = sess.window(seconds=200, max_words=1200)
        docs = await self.search(prompt + " " + " ".join(Session.english(s) for s in window[-8:]), 5, 3, k_files=3)
        user = (f"{self.header()}\n\nRunning notes:\n{sess.notes or '(none yet)'}\n\n"
                f"Slides or board:\n{self.slides_text()}\n\n"
                f"Recent transcript:\n{self.render(window, ids=False) or '(nothing yet)'}\n\n"
                f"Excerpts (label, then text):\n{self.excerpts(docs)}\n\n"
                f"The researcher asks you: {prompt}")
        rules = ("YOUR TASK: answer the researcher's question directly and concretely, grounded in the brief, the "
                 "transcript and the excerpts; add what you know well from the field where it helps, and say plainly "
                 "what the context doesn't settle. Start with the answer itself, no preamble. At most 200 words, "
                 "markdown. Cite excerpts by their label in square brackets, e.g. [label]. Never invent numbers or "
                 "references.")
        msgs = [{"role": "system", "content": self.system(rules)}, {"role": "user", "content": user}]
        text, last, stats = "", 0.0, {}
        try:
            async for d in self.llm.stream(msgs, model="deep" if deep else "fast", effort="low",
                                           max_tokens=7000 if deep else 2500, think=2500 if deep else 400,
                                           timeout=600 if deep else 90, stats=stats):
                text += d
                if time.monotonic() - last > 0.2:
                    sess.update_card(card["id"], detail=text)
                    last = time.monotonic()
        except LLMError as exc:
            sess.update_card(card["id"], detail=(text + f"\n\n(Failed: {str(exc)[:200]})").strip(), streaming=False)
            return
        refs = self.refs_for(re.findall(r"\[([^\]]+)\]", text), docs)
        sess.update_card(card["id"], detail=text.strip(), refs=refs, streaming=False, first_s=stats.get("first"),
                         lat=round(time.monotonic() - t0, 2))
        self.timings.append({"tier": "ask-deep" if deep else "ask", "kind": "answer", "first": stats.get("first"),
                             "lat": round(time.monotonic() - t0, 2), "card": card["id"]})

    # ---------------------------------------------------------------- the end
    async def summary(self, sess: Session) -> None:
        """notes/summary.md, from the whole (edited) transcript, the slides and the cards."""
        if not sess.segments or not await self.llm.check(force=True):
            return
        setting = self.setting if sess is self.session else ("talk" if sess.kind in ("talk", "lecture", "auto")
                                                             else sess.kind)
        slides = "\n\n".join(f"[{clock(p['t'])}] {p.get('slide_text', '')[:1200]}" for p in sess.photos if p.get("slide_text"))
        kept = [c for c in sess.cards if c["kind"] in ("question", "clarify") and c["status"] != "dismissed"]
        replies = [c for c in sess.cards if c["kind"] == "reply" and c["status"] != "dismissed"]
        render = self.render if sess is self.session else (lambda segs, ids=False: Session.render(segs, ids))
        user = (f"Write the notes for this session: {sess.title} ({setting}), "
                f"{time.strftime('%d %b %Y %H:%M', time.localtime(sess.started_at))}.\n\n"
                f"Transcript (machine, partly corrected; \"Name:\" is the speaker):\n"
                f"{render([s for s in sess.segments if not s.get('hidden')], ids=False)}\n\n"
                f"Slides or board photographed:\n{slides or '(none)'}\n\n"
                "Questions the agent raised (pinned ones first):\n"
                + "\n".join(f"- [{clock(c['t'])}] {c['title']}" for c in sorted(kept, key=lambda c: c['status'] != 'pinned'))
                + ("\n\nQuestions the researcher was asked:\n" + "\n".join(f"- [{clock(c['t'])}] {c['title']}"
                                                                           for c in replies) if replies else "")
                + f"\n\nWrite markdown: a title line, then {SUMMARY_SECTIONS[setting]}. Never invent facts. "
                "Markdown only, no JSON.")
        try:
            md = await self.llm.chat([{"role": "system", "content": f"{PERSONA}\n\n{SETTING_RULES[setting]}\n\n{BACKGROUND}"},
                                      {"role": "user", "content": user}],
                                     model="deep", effort="medium", max_tokens=12000, think=4000, timeout=1500)
        except LLMError as exc:
            self.note = f"summary failed: {str(exc)[:160]}"
            return
        (sess.folder / "notes").mkdir(exist_ok=True)
        (sess.folder / "notes" / "summary.md").write_text(md.strip() + "\n")
