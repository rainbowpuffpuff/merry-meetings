"""Preparing a session before it starts: the files the user picked (PDF, DOCX, PPTX, TXT, MD) and a one-line note
become a brief: what the session will likely be about, what to have in mind, open threads from earlier meetings,
opening questions, and "watch" questions with the moment they would fit. Each watch item carries the embedding of
its question and moment, so the agent can match it against the live transcript without a model call.

Text extraction adds no packages: pdftotext (poppler) for PDF, the zipped XML for DOCX and PPTX, UTF-8 for text.
The files are also chunked (~900 characters, never across a page or slide) and embedded, so the agent can search
them during the session (Prep.corpus -> Retriever.files).

What is sent to the model service: the note, the file texts trimmed to ~42k characters in all (~11k tokens: the
beginning of each file plus the parts most relevant to the note), and excerpts of earlier meetings and the group's
papers that a local search found (approved for MetaCentrum and Aurum, as for the agent)."""
from __future__ import annotations

import asyncio
import difflib
import hashlib
import inspect
import io
import posixpath
import re
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from . import config
from .context import Corpus, as_ref
from .llm import LLMError, parse_json
from .util import read_json, write_json

KINDS = ("auto", "talk", "meeting", "explain", "chat")
SETTINGS = ("talk", "meeting", "explain", "chat")
CHUNK_CHARS = 900        # one search chunk; chunks never cross a page or slide
FILE_BUDGET = 42000      # characters of file text in the brief prompt, all files together (~11k tokens)
HEAD_SHARE = 0.35        # of a long file's share: its beginning (title, abstract, introduction or the first slides)
MAX_CHUNKS = 800         # chunks embedded per file (~150 pages); later ones can be read but not searched
CONTEXT_FLOOR = 0.60     # excerpts of earlier meetings and papers below this cosine to every query are left out

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".bmp", ".tif", ".tiff"}

PERSONA = """You are a sharp research companion who helps a researcher prepare for talks, meetings and 1:1
explanations, and then sits next to them during the session."""

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"


# ---------------------------------------------------------------------------------------------------- extraction
def extract_text(data: bytes, filename: str) -> dict:
    """{"name", "kind": "pdf|docx|pptx|text|image|other", "text", "pages": [(page_no, text)], "chars", "error"}.
    pages holds only pages with text; a PPTX "page" is a slide (with its speaker notes). Never raises."""
    name = Path(filename or "file").name or "file"
    kind = _kind(data, name)
    out = {"name": name, "kind": kind, "text": "", "pages": [], "chars": 0, "error": ""}
    try:
        if kind == "pdf":
            pages = _pdf_pages(data)
        elif kind == "docx":
            pages = _docx_pages(data)
        elif kind == "pptx":
            pages = _pptx_pages(data)
        elif kind == "text":
            pages = [(1, _clean(_decode(data)))]
        else:
            pages = []
            if kind == "other":
                out["error"] = "unsupported file type (use PDF, DOCX, PPTX, TXT or MD)"
    except Exception as exc:   # a broken file must not break the prep
        pages, out["error"] = [], f"could not read it: {type(exc).__name__}: {exc}"[:300]
    out["pages"] = [(n, t) for n, t in pages if t.strip()]
    out["text"] = "\n\n".join(t for _, t in out["pages"])
    out["chars"] = len(out["text"])
    if kind in ("pdf", "docx", "pptx", "text") and not out["text"] and not out["error"]:
        out["error"] = "no text found" + (" (a scanned PDF? photograph the pages instead)" if kind == "pdf" else "")
    return out


def _kind(data: bytes, name: str) -> str:
    ext = Path(name).suffix.lower()
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            return "other"
        if "word/document.xml" in names:
            return "docx"
        if "ppt/presentation.xml" in names or any(n.startswith("ppt/slides/slide") for n in names):
            return "pptx"
        return "other"
    if (ext in IMAGE_EXT or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"
            or data[:4] == b"GIF8" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")):
        return "image"
    if ext == ".pdf":
        return "pdf"           # pdftotext will say what is wrong with it
    if b"\x00" in data[:8192]:
        return "other"
    return "text"


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1250"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode("latin-1")


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("­", "").replace("�", " ")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text.replace("\t", " "))
    text = re.sub(r"[    ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _pdf_pages(data: bytes) -> list:
    # Reading order (pdftotext's default), not -layout: -layout interleaves the two columns of a paper line by line.
    r = subprocess.run(["pdftotext", "-enc", "UTF-8", "-", "-"], input=data, capture_output=True, timeout=180)
    raw = r.stdout.decode("utf-8", "replace")
    if r.returncode != 0 and not raw.strip():
        raise ValueError(r.stderr.decode("utf-8", "replace").strip()[:200] or f"pdftotext exit {r.returncode}")
    pages = raw.split("\f")
    if len(pages) > 1 and not pages[-1].strip():
        pages.pop()
    pages = _drop_running_lines([_clean(p) for p in pages])
    return [(i + 1, p) for i, p in enumerate(pages)]


def _drop_running_lines(pages: list) -> list:
    """Remove running heads and feet: short lines that repeat (numbers aside) on at least half of the pages."""
    if len(pages) < 3:
        return pages

    def norm(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    seen = Counter()
    for p in pages:
        seen.update({norm(x) for x in p.split("\n") if x.strip() and len(x) < 200})
    rep = {k for k, c in seen.items() if c >= max(3, len(pages) // 2)}
    if not rep:
        return pages
    return [_clean("\n".join(x for x in p.split("\n") if norm(x) not in rep)) for p in pages]


def _docx_pages(data: bytes) -> list:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    # Word records where it broke the pages when it last laid the document out; use those when present, else the
    # explicit page breaks (both together would count a manual break twice).
    rendered = next(root.iter(W + "lastRenderedPageBreak"), None) is not None

    def runs(p) -> str:
        parts = []
        for el in p.iter():
            if el.tag == W + "t":
                parts.append(el.text or "")
            elif el.tag in (W + "tab", W + "ptab"):
                parts.append(" ")
            elif el.tag in (W + "br", W + "cr"):
                parts.append("\f" if el.get(W + "type") == "page" and not rendered else "\n")
            elif el.tag == W + "lastRenderedPageBreak":
                parts.append("\f")
        return "".join(parts)

    def para(p) -> str:
        text = runs(p)
        body = text.lstrip("\f")
        lead = text[: len(text) - len(body)]
        if not body.strip():
            return lead
        style = p.find(f"{W}pPr/{W}pStyle")
        sval = (style.get(W + "val", "") if style is not None else "").lower()
        if sval.startswith(("heading", "title", "subtitle")):
            body = "## " + body
        elif p.find(f"{W}pPr/{W}numPr") is not None:
            body = "- " + body
        return lead + body

    def table(tbl) -> str:
        rows = []
        for tr in tbl.findall(W + "tr"):
            cells = [" ".join(para(p).replace("\f", "") for p in tc.iter(W + "p")).strip() for tc in tr.findall(W + "tc")]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)

    out = []

    def walk(el) -> None:
        for ch in el:
            if ch.tag == W + "p":
                out.append(para(ch))
            elif ch.tag == W + "tbl":
                out.append(table(ch))
            elif ch.tag in (W + "sdt", W + "sdtContent", W + "customXml", W + "smartTag"):
                walk(ch)

    body = root.find(W + "body")
    walk(body if body is not None else root)
    return [(i + 1, _clean(p)) for i, p in enumerate("\n".join(out).split("\f"))]


def _rels(z: zipfile.ZipFile, part: str) -> dict:
    """{rId: (type, target part)} of a part in an OOXML package."""
    folder, base = posixpath.split(part)
    path = posixpath.join(folder, "_rels", base + ".rels")
    try:
        root = ET.fromstring(z.read(path))
    except KeyError:
        return {}
    out = {}
    for r in root.iter(PKG + "Relationship"):
        tgt = r.get("Target", "")
        if r.get("TargetMode") == "External" or not tgt:
            continue
        tgt = tgt.lstrip("/") if tgt.startswith("/") else posixpath.normpath(posixpath.join(folder, tgt))
        out[r.get("Id")] = (r.get("Type", ""), tgt)
    return out


def _shape_text(root) -> tuple:
    """(title lines, other lines) of a slide or notes page: text boxes and placeholders, then tables."""
    title, body = [], []
    for sp in root.iter(P + "sp"):
        ph = sp.find(f"{P}nvSpPr/{P}nvPr/{P}ph")
        typ = ph.get("type", "") if ph is not None else ""
        if typ in ("sldNum", "dt", "ftr", "hdr", "sldImg"):
            continue
        for p in sp.iter(A + "p"):
            t = "".join((x.text or "") if x.tag == A + "t" else "\n" for x in p.iter() if x.tag in (A + "t", A + "br"))
            if t.strip():
                (title if typ in ("title", "ctrTitle") else body).append(t.strip())
    for tbl in root.iter(A + "tbl"):
        for tr in tbl.findall(A + "tr"):
            cells = [" ".join("".join(t.text or "" for t in tc.iter(A + "t")).split()) for tc in tr.findall(A + "tc")]
            if any(cells):
                body.append(" | ".join(cells))
    return title, body


def _pptx_pages(data: bytes) -> list:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        order = []
        if "ppt/presentation.xml" in names:      # the deck's own order (slideN numbers need not follow it)
            rels = _rels(z, "ppt/presentation.xml")
            for s in ET.fromstring(z.read("ppt/presentation.xml")).iter(P + "sldId"):
                rid = s.get(R + "id")
                if rid in rels and rels[rid][1] in names:
                    order.append(rels[rid][1])
        if not order:
            order = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                           key=lambda n: int(re.search(r"(\d+)\.xml$", n)[1]))
        pages = []
        for i, part in enumerate(order, 1):
            root = ET.fromstring(z.read(part))
            title, body = _shape_text(root)
            lines = ([" ".join(title)] if title else []) + body
            for typ, tgt in _rels(z, part).values():
                if typ.endswith("/notesSlide") and tgt in names:
                    notes = " ".join(_shape_text(ET.fromstring(z.read(tgt)))[1]).strip()
                    if notes:
                        lines.append("Speaker notes: " + notes)
            if lines and root.get("show") == "0":
                lines.insert(0, "(hidden slide)")
            pages.append((i, _clean("\n".join(lines))))
    return pages


# ---------------------------------------------------------------------------------------------------- chunks
def split_text(text: str, size: int = CHUNK_CHARS) -> list:
    """Chunks of at most ~size characters, cut at paragraph, then line, then sentence boundaries."""
    units = []   # (piece, separator before it)
    for para in re.split(r"\n{2,}", text):
        lines = [x for x in para.split("\n") if x.strip()]
        for j, line in enumerate(lines):
            sep = "\n\n" if j == 0 else "\n"
            if len(line) <= size:
                units.append((line, sep))
                continue
            for k, sent in enumerate(re.split(r"(?<=[.!?;])\s+", line)):
                s_sep = sep if k == 0 else " "
                while len(sent) > size:
                    cut = sent.rfind(" ", 0, size)
                    cut = cut if cut > size // 2 else size
                    units.append((sent[:cut], s_sep))
                    sent, s_sep = sent[cut:].lstrip(), " "
                if sent:
                    units.append((sent, s_sep))
    chunks, buf = [], ""
    for piece, sep in units:
        if buf and len(buf) + len(sep) + len(piece) > size:
            chunks.append(buf)
            buf = piece
        else:
            buf = buf + sep + piece if buf else piece
    if buf:
        chunks.append(buf)
    if len(chunks) > 1 and len(chunks[-1]) < size // 4 and len(chunks[-2]) + len(chunks[-1]) < size * 1.3:
        chunks[-2] += "\n" + chunks.pop()
    return chunks


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)[-80:] or "file"


# ---------------------------------------------------------------------------------------------------- Prep
class Prep:
    """The files and note for one session. Thread-safe enough for the server: add_file and corpus are CPU-bound
    (pdftotext; bge-small at ~80 ms a chunk), so call them in an executor."""

    def __init__(self, note: str = "", kind: str = "auto", title: str = ""):
        self.files: list = []
        self.note, self.title = note, title
        self.kind = _setting(kind) or "auto"
        self.status, self.error = "idle", ""
        self.brief: dict | None = None
        self.timing: dict = {}
        self.built_at = 0.0
        self.version = 0           # bumped by every change of the files, note, kind or title
        self.built_version = -1    # the version the brief was built from
        self.raw = ""              # the model's last answer, for debugging (not saved, not shown)
        self._lock = threading.RLock()
        self._embed_lock = threading.Lock()

    # ------------------------------------------------------------ files
    def add_file(self, data: bytes, filename: str) -> dict:
        digest = hashlib.sha1(data).hexdigest()
        with self._lock:
            for f in self.files:
                if f.get("sha1") == digest:      # the same file again
                    return self.file_json(f)
        ex = extract_text(data, filename)
        f = {"id": uuid.uuid4().hex[:8], "name": ex["name"], "kind": ex["kind"], "pages": ex["pages"],
             "chars": ex["chars"], "error": ex["error"], "sha1": digest, "size": len(data), "added": time.time(),
             "data": data, "emb": None}
        with self._lock:
            f["short"] = self._short_name(f["name"])
            f["chunks"] = self._chunks(f)
            self.files.append(f)
            self.version += 1
        return self.file_json(f)

    def remove_file(self, fid: str) -> None:
        with self._lock:
            n = len(self.files)
            self.files = [f for f in self.files if f["id"] != fid]
            if len(self.files) != n:
                self.version += 1

    def file(self, fid: str) -> dict | None:
        return next((f for f in self.files if f["id"] == fid), None)

    def file_bytes(self, fid: str) -> bytes | None:
        """The original file (for images, which the lead sends to the vision model)."""
        f = self.file(fid)
        if f is None:
            return None
        if f.get("data") is None and f.get("path"):
            try:
                f["data"] = Path(f["path"]).read_bytes()
            except OSError:
                return None
        return f.get("data")

    def set_text(self, fid: str, text: str) -> dict | None:
        """Text for a file that had none (an image read by the vision model): it is then chunked and searched."""
        with self._lock:
            f = self.file(fid)
            if f is None:
                return None
            text = _clean(text or "")
            f.update(pages=[(1, text)] if text else [], chars=len(text), error="", emb=None)
            f["chunks"] = self._chunks(f)
            self.version += 1
            return self.file_json(f)

    def update(self, note: str | None = None, kind: str | None = None, title: str | None = None) -> None:
        with self._lock:
            if note is not None and note.strip() != self.note:
                self.note, self.version = note.strip(), self.version + 1
            if kind is not None and (_setting(kind) or "auto") != self.kind:
                self.kind, self.version = _setting(kind) or "auto", self.version + 1
            if title is not None and title.strip() != self.title:
                self.title, self.version = title.strip(), self.version + 1

    def _short_name(self, name: str) -> str:
        stem, ext = posixpath.splitext(name)
        short = (stem if len(stem) <= 36 else stem[:34].rstrip() + "…") + ext
        taken, n, base = {f.get("short") for f in self.files}, 2, short
        while short in taken:
            short, n = f"{posixpath.splitext(base)[0]} ({n}){ext}", n + 1
        return short

    @staticmethod
    def _chunks(f: dict) -> list:
        pieces = [(no, c) for no, text in f["pages"] for c in split_text(text)]
        paged = f["kind"] in ("pdf", "pptx") or (f["kind"] == "docx" and len(f["pages"]) > 1)
        unit = "slide" if f["kind"] == "pptx" else "p."
        out = []
        for i, (no, text) in enumerate(pieces):
            if paged:
                label = f"{f['short']}, {unit} {no}"
            else:
                label = f"{f['short']}, part {i + 1}" if len(pieces) > 1 else f["short"]
            out.append({"kind": "file", "text": text, "label": label, "page": no, "file": f["id"],
                        "title": f["name"], "doi": None, "meeting": None, "t": None})
        return out

    # ------------------------------------------------------------ search
    def embed(self, retriever) -> None:
        """Embeds the chunks of files that have none yet. One chunk per call: with fastembed on 2 threads that is
        ~80 ms a chunk, 3x faster than its default batches (they pad every text to the longest)."""
        with self._embed_lock:
            for f in list(self.files):
                if f.get("emb") is None and f["chunks"]:
                    vecs = [retriever.embed(c["text"]) for c in f["chunks"][:MAX_CHUNKS]]
                    f["emb"] = np.stack(vecs).astype(np.float32)

    def corpus(self, retriever) -> Corpus | None:
        """The file chunks as a context.Corpus (kind "file", labels like "brief.pdf, p. 3") for Retriever.files."""
        self.embed(retriever)
        with self._lock:
            docs, embs = [], []
            for f in self.files:
                if f.get("emb") is not None:
                    docs += f["chunks"][: len(f["emb"])]
                    embs.append(f["emb"])
        return Corpus("files", docs, np.vstack(embs)) if docs else None

    # ------------------------------------------------------------ state
    @staticmethod
    def file_json(f: dict) -> dict:
        status = "error" if f.get("error") else "image" if f["kind"] == "image" and not f["chunks"] else "ready"
        return {"id": f["id"], "name": f["name"], "label": f.get("short", f["name"]), "kind": f["kind"],
                "chars": f["chars"], "pages": len(f["pages"]), "chunks": len(f["chunks"]), "size": f.get("size", 0),
                "status": status, "error": f.get("error", ""), "searchable": f.get("emb") is not None}

    def to_json(self) -> dict:
        """What the page shows: no full texts, no vectors."""
        with self._lock:
            return {"note": self.note, "kind": self.kind, "title": self.title, "status": self.status,
                    "error": self.error, "files": [self.file_json(f) for f in self.files],
                    "brief": public_brief(self.brief), "timing": self.timing, "built_at": self.built_at,
                    "stale": self.brief is not None and self.built_version != self.version}

    def save(self, folder: Path) -> None:
        """Into folder (the session's prep/ folder): prep.json (texts, brief with watch vectors), emb.npz (chunk
        vectors) and files/ (the originals)."""
        folder = Path(folder)
        (folder / "files").mkdir(parents=True, exist_ok=True)
        with self._lock:
            files, embs = [], {}
            for f in self.files:
                stored = f"{f['id']}-{_safe_name(f['name'])}"
                path = folder / "files" / stored
                if not path.exists() and f.get("data") is not None:
                    path.write_bytes(f["data"])
                files.append({k: v for k, v in f.items() if k not in ("data", "emb", "chunks", "path")} | {"stored": stored})
                if f.get("emb") is not None:
                    embs["f_" + f["id"]] = f["emb"]
            keep = {x["stored"] for x in files}
            for p in (folder / "files").iterdir():          # files removed from the prep since the last save
                if p.name not in keep and re.match(r"[0-9a-f]{8}-", p.name):
                    p.unlink()
            write_json(folder / "prep.json", {"format": 1, "note": self.note, "kind": self.kind, "title": self.title,
                                              "status": self.status, "error": self.error, "brief": self.brief,
                                              "timing": self.timing, "built_at": self.built_at,
                                              "stale": self.brief is not None and self.built_version != self.version,
                                              "files": files})
            if embs:
                tmp = folder / ".emb.tmp.npz"
                np.savez(tmp, **embs)
                tmp.replace(folder / "emb.npz")
            elif (folder / "emb.npz").exists():
                (folder / "emb.npz").unlink()

    @classmethod
    def load(cls, folder: Path) -> "Prep":
        folder = Path(folder)
        d = read_json(folder / "prep.json", {}) or {}
        p = cls(d.get("note", ""), d.get("kind", "auto"), d.get("title", ""))
        p.brief, p.timing, p.built_at = d.get("brief"), d.get("timing") or {}, d.get("built_at") or 0.0
        p.error = d.get("error", "")
        p.status = "error" if d.get("status") == "error" else "ready" if p.brief else "idle"
        try:
            embs = dict(np.load(folder / "emb.npz"))
        except (OSError, ValueError):
            embs = {}
        for fd in d.get("files") or []:
            f = dict(fd, pages=[tuple(x) for x in fd.get("pages") or []], data=None)
            f["path"] = str(folder / "files" / fd.get("stored", ""))
            f["chunks"] = cls._chunks(f)
            emb = embs.get("f_" + f["id"])
            f["emb"] = emb if emb is not None and len(emb) == min(len(f["chunks"]), MAX_CHUNKS) else None
            p.files.append(f)
        p.built_version = p.version if not d.get("stale") else -1
        return p


def public_brief(brief: dict | None) -> dict | None:
    """The brief without the watch vectors."""
    if not brief:
        return brief
    return dict(brief, watch=[{k: v for k, v in w.items() if k != "vec"} for w in brief.get("watch") or []])


def watch_vectors(brief: dict | None) -> tuple:
    """(ids, unit vectors as an (n, 384) array) of the brief's watch items, for live matching."""
    items = [w for w in (brief or {}).get("watch") or [] if w.get("vec")]
    if not items:
        return [], np.zeros((0, 384), dtype=np.float32)
    return [w["id"] for w in items], np.asarray([w["vec"] for w in items], dtype=np.float32)


def brief_text(brief: dict | None) -> str:
    """The brief as compact text for the agent's prompts (it doesn't change during a session: put it early in the
    prompt, so the provider's prefix cache helps)."""
    if not brief:
        return "(no brief)"
    out = [f"Setting: {brief.get('setting', '?')}. {brief.get('title', '')}", brief.get("summary", "")]
    if brief.get("people"):
        out.append("People: " + "; ".join(brief["people"]))
    if brief.get("know"):
        out.append("Know:\n" + "\n".join(f"- {k}" for k in brief["know"]))
    if brief.get("threads"):
        out.append("Open threads from earlier meetings:\n" + "\n".join(f"- {t['text']}" for t in brief["threads"]))
    if brief.get("opening") or brief.get("watch"):
        out.append("Prepared questions:\n" + "\n".join(f"- {q['q']}" for q in (brief.get("opening") or []) + (brief.get("watch") or [])))
    if brief.get("terms"):
        out.append("Terms: " + ", ".join(brief["terms"]))
    return "\n".join(x for x in out if x)


# ---------------------------------------------------------------------------------------------------- the brief
PART_RULES = {
    "setting": """- setting: "talk" (one person presents to an audience), "meeting" (several people discuss, decide and plan),
  "explain" (a 1:1 where someone explains something to the researcher, often at a board) or "chat" (an informal
  conversation: networking, joining a team at a hackathon, a hallway chat).""",
    "title": "- title: a short title (keep the given one if there is one).",
    "summary": "- summary: 2-3 sentences: what the session will likely be about and what the researcher should get out of it.",
    "people": """- people: who will likely be there: names only when the note or earlier meetings name them for this kind
  of session, else roles ("supervisor"). Never guess a name (the authors of a file are not necessarily present).""",
    "know": """- know: 3-6 facts to have in mind, from the files and earlier meetings. One sentence each, at most 30 words,
  concrete: numbers, names, definitions, decisions.""",
    "threads": """- threads: open points from earlier meetings that may come up again or need a follow-up (unresolved
  questions, agreed tasks, disagreements), each with the label of its excerpt. [] if none.""",
    "opening": "- opening: 2-3 questions for the start of the session; why: at most 15 words.",
    "watch": """- watch: 6-12 questions to keep ready for specific moments later in the session, spread over its likely
  course (method or argument, results, limits, what comes next). For each:
  q: the question as the researcher would say it out loud, one sentence, at most 25 words, specific (names,
     numbers, mechanisms), never generic.
  why: what it tests or why it matters, at most 15 words.
  when: the moment it fits, written as what the speaker would be saying then, in their likely words, with the
     specific terms (style example from another field: "the free-energy profile has a barrier of about 20 kJ/mol
     at the transition state"). Not a description like "when they discuss X". At most 25 words. Each item needs a
     different moment.""",
    "terms": "- terms: 10-20 technical terms, names, acronyms and numbers likely to be said (to catch misheard words).",
}

SETTING_RULES = {
    "talk": """- talk: expert questions: assumptions, controls, validation, comparison with known results, limits, what it
  means for the group's own work.""",
    "meeting": """- meeting: decisions, owners, deadlines, open points; questions that move the meeting forward; follow-ups
  on what earlier meetings left open.""",
    "explain": """- explain: questions that check understanding by paraphrase ("So if X, then Y?"), ask for the missing step,
  an example or a limiting case, probe where the idea stops working, and connect it to the researcher's own work.
  The moments follow the steps the explainer will likely go through at the board.""",
    "chat": """- chat: an informal conversation. people: who might be there and what they work on, only as far as the note
  or excerpts say. know: what the researcher wants to get out of it and what is known about the people, the event
  or the idea. opening: friendly conversation openers. watch: questions that keep the conversation going and draw
  out useful information: what they are building and why, who it is for, how it works, what is hard or missing,
  what they need (help, data, people), contacts, links and next steps, and where it meets the researcher's own
  work. Light and curious, not an exam. Earlier meetings and papers matter only where they connect.""",
}


def setting_rules(kind: str) -> str:
    keys = [kind] if kind in SETTING_RULES else list(SETTING_RULES)
    return "For this setting:\n" + "\n".join(SETTING_RULES[k] for k in keys)


COMMON_RULES = """Rules: use only the note, the files and the excerpts, and of the excerpts only what bears on this
session; never invent facts, numbers or references. Don't assume anyone's gender. A ref is an excerpt label exactly
as given in square brackets, without the brackets; use [] when none applies. If the files and excerpts say little,
keep it short rather than padding it. Write in English. Answer with one JSON object only."""

PART_SCHEMA = {
    "setting": '"setting": "talk|meeting|explain"', "title": '"title": "..."', "summary": '"summary": "..."',
    "people": '"people": ["..."]', "know": '"know": ["..."]',
    "threads": '"threads": [{"text": "...", "refs": ["label"]}]',
    "opening": '"opening": [{"q": "...", "why": "...", "refs": ["label"]}]',
    "watch": '"watch": [{"q": "...", "why": "...", "when": "...", "refs": ["label"]}]',
    "terms": '"terms": ["..."]',
}
# The brief is written by two calls at once (the model's writing speed, not the prompt, sets the time): the overview
# and the watch list. Both share the same long prompt prefix (the provider may cache it).
CALLS = {"core": ("setting", "title", "summary", "people", "know", "threads", "opening", "terms"),
         "watch": ("setting", "watch")}
CALL_INTRO = {"core": "Write the overview part of a brief that prepares the researcher for this session (the watch "
                      "list is written separately). The parts:",
              "watch": "Write the watch list of a brief that prepares the researcher for this session (the questions "
                       "for the opening are written separately). The parts:"}

SETTING_LINES = {
    "auto": "not given: infer it from the note and the files",
    "talk": "talk (one person presents to an audience)",
    "meeting": "meeting (several people discuss, decide and plan)",
    "explain": "explain (a 1:1 where someone explains something to the researcher, often at a board)",
    "chat": "chat (an informal conversation: networking, joining a team at a hackathon, a hallway chat)",
}


def _setting(value) -> str:
    v = str(value or "").strip().lower()
    if v in ("talk", "lecture", "seminar", "presentation"):
        return "talk"
    if v in ("meeting", "group meeting", "group"):
        return "meeting"
    if v in ("explain", "explanation", "1:1", "board"):
        return "explain"
    if v in ("chat", "conversation", "networking", "hackathon", "hallway", "informal"):
        return "chat"
    return "auto" if v == "auto" else ""


def _water_fill(sizes: list, budget: int) -> list:
    """Shares of budget: equal, except that a file smaller than its share passes the rest on to the others."""
    alloc, left = [0] * len(sizes), budget
    for k, i in enumerate(sorted(range(len(sizes)), key=lambda i: sizes[i])):
        alloc[i] = min(sizes[i], left / (len(sizes) - k))
        left -= alloc[i]
    return alloc


REFS_HEAD = re.compile(r"^\W*(references|bibliography|literature cited|notes and references)\W*$", re.I | re.M)
CLOSING = re.compile(r"\b(conclusions?|concluding remarks|summary|outlook|take[- ]home|next steps)\b", re.I)


def _refs_start(chunks: list) -> int:
    """Index of the first chunk after a references heading in the second half of a document (else len)."""
    for i in range(len(chunks) * 2 // 5, len(chunks)):
        if REFS_HEAD.search(chunks[i]["text"]):
            return i + 1
    return len(chunks)


def _looks_like_refs(text: str) -> bool:
    return (len(re.findall(r"\b(?:19[5-9]\d|20[0-4]\d)\b", text)) >= 6
            or len(re.findall(r"\bdoi\b|https?://", text, re.I)) >= 3)


def select_file_text(prep: Prep, qv: np.ndarray | None, budget: int = FILE_BUDGET) -> tuple:
    """(prompt text, docs for refs). Short files whole; a long one: its beginning, then the chunks most relevant to
    the note (cosine, made diverse with MMR), skipping the reference list; shown in document order."""
    files = [f for f in prep.files if f["chunks"]]
    if not files:
        return "", []
    sizes = [sum(len(c["text"]) for c in f["chunks"]) for f in files]
    blocks, docs = [], []
    for n, (f, size, share) in enumerate(zip(files, sizes, _water_fill(sizes, budget)), 1):
        chunks = f["chunks"]
        if size <= share:
            keep, how = set(range(len(chunks))), "complete"
        else:
            keep, used = set(), 0
            head = max(min(share, 2500), share * HEAD_SHARE)
            for i, c in enumerate(chunks):
                if keep and used + len(c["text"]) > head:
                    break
                keep.add(i)
                used += len(c["text"])
            stop = _refs_start(chunks)
            cand = [i for i in range(len(chunks)) if i not in keep and i < stop and not _looks_like_refs(chunks[i]["text"])]
            emb = f.get("emb")
            if emb is not None:
                cand = [i for i in cand if i < len(emb)]
            if emb is not None and cand:
                q = qv if qv is not None else emb[sorted(keep)[:3]].mean(0)
                q = q / (np.linalg.norm(q) or 1.0)
                ce = emb[cand]
                rel = ce @ q + np.array([0.04 if CLOSING.search(chunks[i]["text"][:150]) else 0.0 for i in cand])
                head_ids = [i for i in keep if i < len(emb)]
                sim = (emb[head_ids] @ ce.T).max(0) if head_ids else np.zeros(len(cand))
                alive = np.ones(len(cand), dtype=bool)
                while alive.any() and used < share - 150:
                    j = int(np.argmax(np.where(alive, 0.7 * rel - 0.3 * sim, -np.inf)))
                    alive[j] = False
                    i = cand[j]
                    if used + len(chunks[i]["text"]) > share:
                        continue
                    keep.add(i)
                    used += len(chunks[i]["text"])
                    sim = np.maximum(sim, ce @ emb[i])
            elif emb is None:   # not embedded (the retriever isn't loaded): spread over the document
                step = max(1, len(cand) // max(1, int((share - used) // CHUNK_CHARS) or 1))
                for i in cand[::step]:
                    if used + len(chunks[i]["text"]) <= share:
                        keep.add(i)
                        used += len(chunks[i]["text"])
            how = "the beginning, then the parts most relevant to the note; […] marks a gap"
        what = {"pdf": "PDF", "docx": "Word document", "pptx": "slides", "text": "text", "image": "image text"}.get(f["kind"], f["kind"])
        units = f"{len(f['pages'])} {'slides' if f['kind'] == 'pptx' else 'pages'}, " if len(f["pages"]) > 1 else ""
        lines = [f"=== File {n}: {f['name']} ({what}, {units}{size // 1000 or 1}k characters; shown: {how}) ==="]
        prev, cur = -2, None
        for i in sorted(keep):
            c = chunks[i]
            if i != prev + 1 and prev >= 0:
                lines.append("[…]")
                cur = None
            if c["label"] != cur:
                lines.append(f"[{c['label']}]")
                cur = c["label"]
                docs.append(dict(c))
            else:
                docs[-1]["text"] += "\n" + c["text"]
            lines.append(c["text"])
            prev = i
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), docs


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def search_context(prep: Prep, retriever, qv: np.ndarray | None) -> tuple:
    """(meeting excerpts, paper excerpts): searches on the note and on each file's beginning (its main topic).
    Papers that are one of the files are skipped; so is anything below CONTEXT_FLOOR."""
    queries = []
    if qv is not None:
        queries.append((f"{prep.title}. {prep.note}".strip(". "), qv))
    for f in prep.files:
        if not f["chunks"]:
            continue
        head = " ".join(c["text"] for c in f["chunks"][:2])[:1800]
        emb = f.get("emb")
        v = emb[:2].mean(0) if emb is not None else retriever.embed(head)
        queries.append((head, v / (np.linalg.norm(v) or 1.0)))
    heads = _squash(" ".join(" ".join(t for _, t in f["pages"][:2]) for f in prep.files))

    def same_paper(d: dict) -> bool:
        t = _squash(d.get("title") or "")
        return len(t) > 25 and t[:80] in heads

    def gather(corpus, k: int, limit: int, skip=lambda d: False) -> list:
        if corpus is None or not queries:
            return []
        lists = [corpus.search(v, q, k, skip=skip) for q, v in queries]
        out, seen = [], set()
        for rank in range(k):                       # round robin over the queries, best first
            for res in lists:
                if rank < len(res) and res[rank]["cos"] >= CONTEXT_FLOOR and res[rank]["label"] not in seen:
                    seen.add(res[rank]["label"])
                    out.append(res[rank])
        return out[:limit]

    return gather(retriever.meetings, 6, 10), gather(retriever.papers, 5, 6, same_paper)


def _find_doc(key: str, docs: list) -> dict | None:
    """The excerpt a cited label means: exact, then ignoring case, then a unique prefix (a meeting label cited
    without its ", m:ss"), then the closest label."""
    k = key.strip().strip("[]").strip().lower()
    if not k:
        return None
    for d in docs:
        if d["label"].lower() == k:
            return d
    pre = [d for d in docs if d["label"].lower().startswith(k) and len(k) >= 12]
    if pre:
        return pre[0]
    close = difflib.get_close_matches(k, [d["label"].lower() for d in docs], n=1, cutoff=0.85)
    return next((d for d in docs if d["label"].lower() == close[0]), None) if close else None


def _refs_for(labels, docs: list) -> list:
    out = []
    for lab in labels if isinstance(labels, list) else [labels] if labels else []:
        lab = str(lab)
        d = _find_doc(lab, docs)
        found = [d] if d else [_find_doc(x, docs) for x in lab.split(";")] if ";" in lab else []
        for d in found:
            if d and as_ref(d) not in out:
                out.append(as_ref(d))
    return out


def _strip_labels(text: str, docs: list) -> str:
    """Drop bracketed citations of excerpt labels from a sentence ("... [Fan 2025, p. 1; notes.md]")."""
    def repl(m):
        parts = [x for x in m.group(1).split(";") if x.strip()]
        return "" if parts and all(_find_doc(x, docs) for x in parts) else m.group(0)
    return re.sub(r"\s*\[([^\[\]]{3,240})\]", repl, text).strip()


def _strs(xs, limit: int, n: int = 300) -> list:
    out = []
    for x in xs if isinstance(xs, list) else []:
        if isinstance(x, dict):
            x = x.get("text") or x.get("name") or ""
        x = " ".join(str(x).split())[:n]
        if x and x not in out:
            out.append(x)
    return out[:limit]


def clean_brief(out: dict, prep: Prep, docs: list) -> dict:
    setting = prep.kind if prep.kind in SETTINGS else _setting(out.get("setting"))
    if setting not in SETTINGS:
        setting = "meeting"

    def items(xs, keys, limit):
        res = []
        for x in xs if isinstance(xs, list) else []:
            if isinstance(x, str):
                x = {keys[0]: x}
            if not isinstance(x, dict) or not str(x.get(keys[0], "")).strip():
                continue
            item = {k: _strip_labels(" ".join(str(x.get(k) or "").split()), docs) for k in keys}
            item["refs"] = _refs_for(x.get("refs"), docs)
            res.append(item)
        return res[:limit]

    watch = items(out.get("watch"), ("q", "why", "when"), 12)
    for i, w in enumerate(watch, 1):
        w["id"] = f"w{i}"
    return {"setting": setting,
            "title": prep.title or " ".join(str(out.get("title") or "").split())[:120],
            "summary": _strip_labels(" ".join(str(out.get("summary") or "").split()), docs),
            "people": _strs(out.get("people"), 12, 120),
            "know": [_strip_labels(k, docs) for k in _strs(out.get("know"), 6, 500)],
            "threads": items(out.get("threads"), ("text",), 6),
            "opening": items(out.get("opening"), ("q", "why"), 3),
            "watch": watch,
            "terms": _strs(out.get("terms"), 25, 60)}


def brief_context(prep: Prep, file_text: str, meetings: list, papers: list) -> str:
    def excerpts(docs):
        return "\n".join(f"[{d['label']}] {as_ref(d, 700)['text']}" for d in docs) or "(none found)"

    return (f"Session title: {prep.title or '(none given)'}\n"
            f"The researcher's note: {prep.note or '(none)'}\n"
            f"Setting: {SETTING_LINES.get(prep.kind, SETTING_LINES['auto'])}\n\n"
            f"Files the researcher added (labels in square brackets):\n{file_text or '(no files)'}\n\n"
            f"Earlier meetings of the researcher that a search found (label, then text):\n{excerpts(meetings)}\n\n"
            f"The group's papers that a search found (label, then text):\n{excerpts(papers)}")


def brief_messages(context: str, parts: tuple, intro: str = CALL_INTRO["core"], kind: str = "auto") -> list:
    rules = "\n".join(PART_RULES[p] for p in parts)
    schema = "{" + ",\n ".join(PART_SCHEMA[p] for p in parts) + "}"
    user = f"{context}\n\n{intro}\n{rules}\n\n{setting_rules(kind)}\n\n{COMMON_RULES}\n\nJSON shape:\n{schema}"
    return [{"role": "system", "content": config.PERSONA or PERSONA}, {"role": "user", "content": user}]


async def _write(llm, messages: list, model: str, effort: str, think: int, timing: dict, tag: str) -> dict:
    """One model call, parsed; on failure (or an answer that isn't JSON) once more with the fast model."""
    for attempt, m in enumerate([model, "fast"] if model != "fast" else [model, model]):
        t = time.time()
        try:
            raw = await llm.chat(messages, model=m, effort=effort, max_tokens=5000, think=think,
                                 timeout=100 if attempt == 0 else 60)
            out = parse_json(raw)
            if isinstance(out, dict):
                timing[f"model_{tag}"] = round(time.time() - t, 2)
                timing[f"model_name_{tag}"] = f"{llm.name} {llm.model(m)}"
                out["_raw"] = raw
                return out
            raise ValueError("the answer is not a JSON object")
        except (LLMError, ValueError) as exc:
            timing.setdefault("failed", []).append(f"{tag} {m}: {str(exc)[:160]}")
    raise LLMError("; ".join(timing.get("failed", ["no answer"])))


async def build_brief(llm, retriever, prep: Prep, notify=None, model: str = "deep", effort: str = "low",
                      think: int = 600) -> dict | None:
    """Builds prep.brief and returns it (None on failure: prep.status is then "error" and prep.error says why).
    notify(prep), if given, is called (or awaited) at each status change, for the server's "prep" events.
    Cancel a running build before starting another one."""
    async def status(s: str, err: str = "") -> None:
        prep.status, prep.error = s, err
        if notify:
            r = notify(prep)
            if inspect.isawaitable(r):
                await r

    t0 = time.time()
    loop = asyncio.get_running_loop()
    version = prep.version
    timing: dict = {}
    if not prep.note.strip() and not prep.title.strip() and not any(f["chunks"] for f in prep.files):
        await status("error", "Add a note or a file first.")
        return None
    try:
        await status("reading")
        for _ in range(240):                              # the retriever loads in the background at start-up
            if retriever.ready:
                break
            await asyncio.sleep(0.5)
        can_embed = retriever.ready and retriever.model is not None
        if can_embed:
            await loop.run_in_executor(None, prep.embed, retriever)
        timing["embed"] = round(time.time() - t0, 2)
        t1 = time.time()
        query = f"{prep.title}. {prep.note}".strip(". ")
        qv = await loop.run_in_executor(None, retriever.embed, query) if can_embed and query else None
        file_text, file_docs = await loop.run_in_executor(None, select_file_text, prep, qv)
        meetings, papers = (await loop.run_in_executor(None, search_context, prep, retriever, qv)
                            if can_embed else ([], []))
        timing["select"] = round(time.time() - t1, 2)
        context = brief_context(prep, file_text, meetings, papers)
        timing.update(file_chars=len(file_text), prompt_chars=len(context) + 3500, meetings=len(meetings),
                      papers=len(papers))
        await status("thinking")
        t2 = time.time()
        core, watch = await asyncio.gather(
            *(_write(llm, brief_messages(context, CALLS[c], CALL_INTRO[c], prep.kind), model, effort, think, timing, c)
              for c in ("core", "watch")))
        timing["model"] = round(time.time() - t2, 2)
        prep.raw = core.pop("_raw") + "\n\n" + watch.pop("_raw")
        out = dict(core, watch=watch.get("watch"), setting=core.get("setting") or watch.get("setting"))
        brief = clean_brief(out, prep, file_docs + meetings + papers)
        if brief["watch"] and can_embed:
            texts = [f"{w['q']} {w['when']}" for w in brief["watch"]]
            vecs = await loop.run_in_executor(None, lambda: [retriever.embed(t) for t in texts])
            for w, v in zip(brief["watch"], vecs):
                w["vec"] = [round(float(x), 5) for x in v]
        timing["total"] = round(time.time() - t0, 2)
        prep.brief, prep.timing, prep.built_at, prep.built_version = brief, timing, time.time(), version
        await status("ready")
        return brief
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        prep.timing = dict(timing, total=round(time.time() - t0, 2))
        await status("error", f"{type(exc).__name__}: {exc}"[:300])
        return None
