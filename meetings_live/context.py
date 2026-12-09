"""Local context the agent searches while it listens: the group's papers (local-macrae's index) and every earlier
meeting (the Meetings app's similarity index). Both are bge-small embeddings, so one query vector searches both.
Hybrid ranking: cosine similarity and BM25, fused by reciprocal rank (k = 60), per source."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .util import clock, read_json

WORD = re.compile(r"[a-z0-9][a-z0-9\-']*")
STOP = frozenset("""a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our
out over own same she should so some such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yeah okay ok uh um mm like
so right know think mean actually really thing things going get got one two""".split())


def tokens(text: str) -> list:
    return [w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs: list, k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        self.inv = defaultdict(list)
        for i, c in enumerate(self.tf):
            for w in c:
                self.inv[w].append(i)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - len(ix) + 0.5) / (len(ix) + 0.5)) for w, ix in self.inv.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        for w in set(tokens(query)):
            for i in self.inv.get(w, ()):
                f = self.tf[i][w]
                out[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


def _first_author(authors: str) -> str:
    first = (authors or "").split(";")[0].strip()
    if "," in first:
        return first.split(",")[0].strip()
    return first.split()[-1] if first.split() else "?"


class Corpus:
    def __init__(self, name: str, docs: list, emb: np.ndarray):
        self.name, self.docs, self.emb = name, docs, emb
        self.bm25 = BM25([d["text"] for d in docs])

    def search(self, qv: np.ndarray, query: str, k: int, skip=lambda d: False) -> list:
        if not self.docs:
            return []
        cos = self.emb @ qv
        bm = self.bm25.scores(query)
        r_cos = np.empty(len(cos), dtype=np.int64)
        r_cos[np.argsort(-cos)] = np.arange(len(cos))
        r_bm = np.empty(len(bm), dtype=np.int64)
        r_bm[np.argsort(-bm)] = np.arange(len(bm))
        fused = 1.0 / (60 + r_cos) + np.where(bm > 0, 1.0 / (60 + r_bm), 0.0)
        out = []
        for i in np.argsort(-fused):
            d = self.docs[int(i)]
            if skip(d):
                continue
            out.append(dict(d, score=round(float(fused[i]), 5), cos=round(float(cos[i]), 3)))
            if len(out) >= k:
                break
        return out


class Retriever:
    def __init__(self):
        self.model = None
        self.papers: Corpus | None = None
        self.meetings: Corpus | None = None
        self.files: Corpus | None = None     # the files given for this session (prep.py), searched first
        self.ready = False
        self.error = ""

    def load(self) -> None:
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=config.EMBED_MODEL, cache_dir=str(config.EMBED_CACHE), threads=2)
        try:
            self.papers = self._load_macrae(config.MACRAE_INDEX)
        except Exception as exc:
            self.error += f"papers index: {exc}. "
        try:
            self.meetings = self._load_meetings(config.MEETINGS_INDEX)
        except Exception as exc:
            self.error += f"meetings index: {exc}. "
        self.ready = True

    @staticmethod
    def _load_macrae(root: Path) -> Corpus:
        man = json.loads((root / "manifest.json").read_text())
        papers = json.loads((root / man["files"]["papers"]).read_text())
        emb = np.load(root / man["files"]["embeddings"]).astype(np.float32)
        docs = []
        for line in open(root / man["files"]["chunks"]):
            c = json.loads(line)
            p = papers[c["paper"]]
            page = c.get("page")
            docs.append({"kind": "paper", "text": c["text"], "doi": p.get("doi"), "title": p.get("title", ""),
                         "label": f"{_first_author(p.get('authors', ''))} {p.get('year', '')}"
                                  + (f", p. {page}" if page else ""),
                         "meeting": None, "t": None})
        return Corpus("papers", docs, emb)

    @staticmethod
    def _load_meetings(root: Path) -> Corpus:
        data = json.loads((root / "items.json").read_text())
        emb = np.load(root / "emb.npy").astype(np.float32)
        titles = {}
        for item in data["items"]:
            mid = item["meeting"]
            if mid not in titles:
                meta = read_json(config.MEETINGS_CONTEXT_DIR / mid.split("/")[0] / "meeting.json", {}) or {}
                day = ""
                m = re.match(r"(\d{4}-\d{2}-\d{2})", mid)
                if m:
                    d = datetime.strptime(m[1], "%Y-%m-%d")
                    day = f"{d.day} {d:%b}"
                titles[mid] = (meta.get("title") or mid, day)
        docs = []
        for item in data["items"]:
            title, day = titles[item["meeting"]]
            t = float(item.get("t") or 0)
            what = "task: " if item["type"] == "task" else ""
            docs.append({"kind": "meeting", "text": what + (item.get("text") or ""), "meeting": item["meeting"], "t": t,
                         "doi": None, "title": title,
                         "label": f"{title[:60]}{'…' if len(title) > 60 else ''} ({day}), {clock(t)}"})
        return Corpus("meetings", docs, emb[: len(docs)])

    def embed(self, text: str) -> np.ndarray:
        v = np.asarray(next(iter(self.model.embed([text[:2000]]))), dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    def embed_many(self, texts: list) -> np.ndarray:
        v = np.asarray(list(self.model.embed([t[:2000] for t in texts], batch_size=1)), dtype=np.float32)   # ~3x faster here
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def search(self, query: str, k_papers: int = 5, k_meetings: int = 4, exclude_meeting: str | None = None,
               k_files: int = 3) -> list:
        if not self.ready or not query.strip():
            return []
        qv = self.embed(query)
        out = []
        if self.files and k_files:
            out += self.files.search(qv, query, k_files)
        if self.papers:
            out += self.papers.search(qv, query, k_papers)
        if self.meetings:
            out += self.meetings.search(qv, query, k_meetings,
                                        skip=lambda d: exclude_meeting is not None and d["meeting"] == exclude_meeting)
        return out


def as_ref(doc: dict, limit: int = 300) -> dict:
    text = re.sub(r"\s+", " ", doc.get("text", "")).strip()
    return {"kind": doc["kind"], "label": doc["label"], "text": text[:limit] + ("…" if len(text) > limit else ""),
            "meeting": doc.get("meeting"), "t": doc.get("t"), "doi": doc.get("doi")}
