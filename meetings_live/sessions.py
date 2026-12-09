"""Coding-agent sessions: find the session where a piece of work was done, and ask it about that work.

During a meeting a colleague asks about work the user did with a coding agent ("what's on the x axis of that plot?",
"how many runs did you do?"). This module indexes the user's sessions of four agents on this laptop and answers from
the right one:

  Claude Code  <config dir>/projects/<encoded cwd>/<session id>.jsonl for ~/.claude and ~/.claude-accounts/* (the
               projects folders may be links to one shared folder: each file is read once, and the record keeps the
               config dir (account) the session can be resumed from)
  Codex        ~/.codex/sessions/**/rollout-*.jsonl
  Cursor       IDE chats in ~/.config/Cursor/User/globalStorage/state.vscdb (older ones in workspaceStorage/*/
               state.vscdb; SQLite, opened read-only) and cursor-agent transcripts in ~/.cursor/projects/*/agent-transcripts
  Grok         ~/.grok/sessions/<url-encoded cwd>/<session id>/

Index: one record per session (tool, id, account, cwd, times, title = the first prompt, and a search text of the
user's prompts, the agent's last message of each turn, the files it touched and its commands), cached in
LOG_DIR/sessions-index/<scope>/ and rebuilt incrementally: a session is read again only when its file changed. Up to six
chunks of each search text get a bge-small vector; search fuses the best chunk's cosine and BM25 by reciprocal rank, as
context.py does. The setting session_roots (folders; empty = all) keeps only sessions that ran inside those folders, so a
demo never shows private projects; each set of roots has its own cache folder, and sessions outside are never parsed.

Ask: "read" sends the parts of the log that match the question (with the first prompt and the last messages) to the
model service and asks for an answer from the log only. "resume" asks the session itself, headless, read-only and in a
fork, so the original is never changed:
  Claude Code  claude -p --resume ID --fork-session --no-session-persistence, tools Read/Grep/Glob only
  Codex        codex exec fork ID --ephemeral, read-only sandbox
  Grok         grok -p --resume ID --fork-session --session-id NEW, plan mode, read-only tools; the fork is deleted after
  Cursor       cursor-agent can resume a chat only by appending to it (no fork), and IDE chats cannot be resumed
               headless at all: "read" only.
"auto" reads first and resumes only when the log does not hold the answer.

What leaves the laptop: in "read", excerpts of one session's log go to the configured model service (config.PROVIDERS);
in "resume", the question and the session go to that agent's own service, as when the user resumes the session."""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np

from . import config
from .context import BM25, tokens
from .llm import LLM, LLMError, parse_json
from .util import read_json, write_json

HOME = config.HOME
INDEX_ROOT = config.LOG_DIR / "sessions-index"
FORKS_FILE = INDEX_ROOT / "forks.json"          # ids of forks this module made: never indexed, even if one is left over
CLAUDE_HOME = HOME / ".claude"
CLAUDE_ACCOUNTS = HOME / ".claude-accounts"
CODEX_SESSIONS = HOME / ".codex" / "sessions"
CURSOR_PROJECTS = HOME / ".cursor" / "projects"
CURSOR_USER = HOME / ".config" / "Cursor" / "User"
CURSOR_GLOBAL_DB = CURSOR_USER / "globalStorage" / "state.vscdb"
GROK_SESSIONS = HOME / ".grok" / "sessions"


def _bin(name: str, env: str) -> str:
    # the binaries themselves: in an interactive shell `claude` is a function that picks an account
    return os.environ.get(env) or shutil.which(name) or str(HOME / ".local" / "bin" / name)


CLAUDE_BIN = _bin("claude", "MEETINGS_LIVE_CLAUDE_BIN")
CODEX_BIN = _bin("codex", "MEETINGS_LIVE_CODEX_BIN")
GROK_BIN = _bin("grok", "MEETINGS_LIVE_GROK_BIN")

TOOLS = ("claude", "codex", "cursor", "grok")
RESUMABLE = ("claude", "codex", "grok")   # tools that can answer from a fork that leaves the original untouched
MODES = ("auto", "read", "resume")

PROMPT_CHARS = 1200      # one prompt or last message in the search text
PROMPTS_BUDGET = 6000    # the user's prompts in one search text (the first and the last ones when there are more)
FINALS_BUDGET = 4500     # the agent's last message of each turn
REFS_BUDGET = 1500       # file paths, and again commands
CHUNK_CHARS = 1500       # one embedded chunk (bge-small reads ~512 tokens)
MAX_CHUNKS = 6           # embedded chunks per session
READ_CHARS = 36000       # log excerpt sent to the model in "read" (~9k tokens)
EVENT_CHARS = {"user": 2500, "note": 2000, "assistant": 3000, "call": 2500, "result": 2000}
ASK_TIMEOUT = 90.0       # seconds for ask(), both tiers together
RESUME_MIN = 20.0        # "auto" resumes only when at least this much time is left


# ---------------------------------------------------------------------------------------------------- small helpers
def _json(raw):
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _ts(v) -> float:
    """Epoch seconds from an ISO time, epoch milliseconds or seconds (numbers or strings); 0 when unknown."""
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)) or (isinstance(v, str) and v.strip().isdigit()):
        x = float(v)
        return x / 1000 if x > 1e11 else x
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M") if t else ""


def _short(path: str) -> str:
    home = str(HOME)
    return "~" + path[len(home):] if path == home or path.startswith(home + "/") else path


def _line(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:n] + ("…" if len(text) > n else "")


def _trim(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[: n - n // 4] + " … " + text[-(n // 4) + 3:]


def _flat(content) -> str:
    """Text of a tool result: a string, a list of text parts, or an object with "content"/"output"."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_flat(p.get("text") if isinstance(p, dict) and "text" in p else p) for p in content
                         if not (isinstance(p, dict) and p.get("type") in ("image", "input_image")))
    if isinstance(content, dict):
        for k in ("content", "output", "text", "result"):
            if k in content:
                return _flat(content[k])
    return json.dumps(content, ensure_ascii=False)


def _maybe_json(v):
    return _json(v) if isinstance(v, str) and v[:1] in "{[" else v


def _ro(db: Path) -> sqlite3.Connection:
    """A read-only connection: the editors' databases are never written."""
    return sqlite3.connect(f"file:{quote(str(db))}?mode=ro", uri=True, timeout=5)


def _dash(path: str) -> str:
    """Claude Code's folder name for a cwd: every character other than a letter or digit becomes '-'."""
    return re.sub(r"[^A-Za-z0-9]", "-", path)


def _dash1(path: str) -> str:
    """Cursor's folder name for a cwd: the same, with runs of '-' collapsed and no leading or trailing '-'."""
    return re.sub(r"-+", "-", _dash(path)).strip("-")


def _undash(name: str) -> str:
    """Back from a Cursor folder name to the folder, by walking the file system ('' when it no longer exists)."""
    parts = name.strip("-").split("-")

    def walk(base: str, i: int) -> str:
        if i == len(parts):
            return base
        try:
            entries = os.listdir(base)
        except OSError:
            return ""
        enc = {}
        for e in entries:
            enc.setdefault(_dash1(e), []).append(e)
        for j in range(len(parts), i, -1):     # the longest matching name first
            for e in enc.get("-".join(parts[i:j]), ()):
                p = os.path.join(base, e)
                if os.path.isdir(p):
                    found = walk(p, j)
                    if found:
                        return found
        return ""

    return walk("/", 0)


def _norm_roots(roots) -> list:
    return sorted({os.path.realpath(os.path.expanduser(str(r))) for r in roots or [] if str(r).strip()})


def _inside(cwd: str, roots: list) -> bool:
    if not roots:
        return True
    if not cwd:
        return False
    p = os.path.realpath(os.path.expanduser(cwd))
    return any(p == r or p.startswith(r.rstrip("/") + "/") for r in roots)


def _h(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:20]


def _forks() -> set:
    return set(read_json(FORKS_FILE, []) or [])


def _add_fork(fid: str) -> None:
    write_json(FORKS_FILE, sorted(_forks() | {fid}))


@contextmanager
def _flock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------------------------------- user text
QUERY = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.S)
WRAPPERS = re.compile(r"<(system-reminder|system_reminder|user_info|rules|timestamp|environment_context|"
                      r"attached_files|agent_skills|open_and_recently_viewed_files|image_files)>.*?</\1>", re.S)
NOT_PROMPTS = ("<command-", "<local-command", "Caveat: The messages below", "<task-notification", "[Request interrupted",
               "<bash-input", "<bash-stdout", "<user-prompt-submit-hook", "<environment_context", "<permissions",
               "<user_instructions", "# AGENTS.md", "<skills_instructions", "<turn_aborted", "<subagent_notification")
CONTINUED = ("This session is being continued from a previous conversation", "Summary of the earlier conversation")


def _user_text(text: str) -> tuple:
    """("user", text) for something the user wrote, ("note", text) for a summary the tool wrote when it compacted the
    conversation, ("", "") for the tool's own context (system reminders, slash-command echoes, environment blocks)."""
    m = QUERY.search(text or "")
    if m:
        text = m.group(1)
    text = WRAPPERS.sub("", text or "").strip()
    if not text or text.startswith(NOT_PROMPTS):
        return "", ""
    if text.startswith(CONTINUED):
        return "note", text
    return "user", text


def _ev(role: str, text: str = "", t: float = 0.0, name: str = "", args=None) -> dict:
    return {"role": role, "text": text, "t": t, "name": name, "args": args}


# ---------------------------------------------------------------------------------------------------- readers
# Each reader returns (meta, events). meta: id, cwd, started, name (the tool's own title) and tool-specific fields.
# events: dicts with role "user" | "note" | "assistant" | "call" (a tool call: name, args) | "result" (its output),
# text and t (epoch s, 0 when the log has no times). full=False skips the tools' outputs, which the index does not need.

def _claude_read(path: Path, full: bool) -> tuple:
    meta = {"id": path.stem, "cwd": "", "started": 0.0, "name": "", "owner": None}
    ev = []
    with open(path, "rb") as fh:
        for raw in fh:
            if raw.startswith(b'{"type":"'):
                # bookkeeping lines (copies of API requests, queue, cost); only titles and the owner matter
                if raw.startswith((b'{"type":"custom-title"', b'{"type":"ai-title"', b'{"type":"session-owner"',
                                   b'{"type":"summary"')):
                    d = _json(raw) or {}
                    if d.get("type") == "session-owner":
                        meta["owner"] = (d.get("accountUuid"), d.get("organizationUuid"))
                    elif d.get("customTitle"):
                        meta["name"] = d["customTitle"]
                    elif not meta["name"] and (d.get("aiTitle") or d.get("summary")):
                        meta["name"] = d.get("aiTitle") or d.get("summary")
                    continue
                if not raw.startswith((b'{"type":"user"', b'{"type":"assistant"')):
                    continue
            head = raw[:1500]
            if b'"attachment":{' in head[:300]:
                continue
            if not full and b'"tool_use_id"' in head and b'"role":"user"' in head:
                continue    # a tool's output
            d = _json(raw)
            if not isinstance(d, dict) or d.get("isSidechain") or d.get("type") not in ("user", "assistant"):
                continue
            t = _ts(d.get("timestamp"))
            if t and not meta["started"]:
                meta["started"] = t
            if not meta["cwd"] and d.get("cwd"):
                meta["cwd"] = d["cwd"]
            content = (d.get("message") or {}).get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if d["type"] == "user":
                texts = []
                for p in content or []:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") == "tool_result":
                        if full:
                            ev.append(_ev("result", _flat(p.get("content")), t))
                    elif p.get("type") == "text":
                        texts.append(p.get("text") or "")
                if texts and not d.get("isMeta"):
                    role, text = _user_text("\n".join(texts))
                    if role:
                        ev.append(_ev(role, text, t))
            else:
                for p in content or []:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") == "text" and (p.get("text") or "").strip():
                        ev.append(_ev("assistant", p["text"], t))
                    elif p.get("type") == "tool_use":
                        ev.append(_ev("call", "", t, p.get("name") or "", p.get("input")))
    return meta, ev


# Codex lines the index never needs (prompts and replies are also in the response items; reasoning is encrypted)
CODEX_SKIP = (b'"type":"event_msg"', b'"type":"token_usage_record"', b'"type":"world_state"',
              b'"payload":{"type":"reasoning"', b'"payload":{"type":"additional_tools"')
CODEX_OUTPUTS = (b'"payload":{"type":"function_call_output"', b'"payload":{"type":"custom_tool_call_output"')


def _codex_read(path: Path, full: bool) -> tuple:
    meta = {"id": "", "cwd": "", "started": 0.0, "name": "", "sub": False}
    ev = []
    with open(path, "rb") as fh:
        for raw in fh:
            head = raw[:200]
            if not head.startswith(b'{"timestamp"') or any(x in head for x in CODEX_SKIP) \
                    or (not full and any(x in head for x in CODEX_OUTPUTS)):
                continue
            d = _json(raw)
            if not isinstance(d, dict):
                continue
            typ, p = d.get("type"), d.get("payload") or {}
            t = _ts(d.get("timestamp"))
            if typ == "session_meta":
                meta.update(id=p.get("id") or p.get("session_id") or "", cwd=p.get("cwd") or "",
                            started=_ts(p.get("timestamp")) or t)
                meta["sub"] = isinstance(p.get("source"), dict) and "subagent" in p["source"]
                continue
            if typ != "response_item":
                continue
            pt = p.get("type")
            if pt == "message" and p.get("role") in ("user", "assistant"):
                text = "\n".join(c.get("text") or "" for c in p.get("content") or [] if isinstance(c, dict))
                if p["role"] == "user":
                    role, text = _user_text(text)
                    if role:
                        ev.append(_ev(role, text, t))
                elif text.strip():
                    ev.append(_ev("assistant", text, t))
            elif pt == "function_call":
                ev.append(_ev("call", "", t, p.get("name") or "", _maybe_json(p.get("arguments"))))
            elif pt in ("custom_tool_call", "local_shell_call"):
                ev.append(_ev("call", "", t, p.get("name") or pt, p.get("input") or p.get("action")))
            elif pt in ("function_call_output", "custom_tool_call_output") and full:
                ev.append(_ev("result", _flat(_maybe_json(p.get("output"))), t))
    return meta, ev


def _cursor_transcript_read(path: Path, full: bool) -> tuple:
    """cursor-agent (and IDE agent) transcripts: no times and no tool outputs, only messages and tool calls."""
    meta = {"id": path.stem, "cwd": "", "started": 0.0, "name": ""}
    ev = []
    with open(path, "rb") as fh:
        for raw in fh:
            d = _json(raw)
            if not isinstance(d, dict):
                continue
            parts = (d.get("message") or {}).get("content") or []
            if isinstance(parts, str):
                parts = [{"type": "text", "text": parts}]
            if d.get("role") == "user":
                text = "\n".join(p.get("text") or "" for p in parts if isinstance(p, dict) and p.get("type") == "text")
                m = re.search(r"Workspace Path: (.+)", text)
                if m and not meta["cwd"]:
                    meta["cwd"] = m.group(1).strip()
                role, text = _user_text(text)
                if role:
                    ev.append(_ev(role, text))
            elif d.get("role") == "assistant":
                for p in parts:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") == "text":
                        text = (p.get("text") or "").replace("[REDACTED]", "").strip()
                        if text:
                            ev.append(_ev("assistant", text))
                    elif p.get("type") == "tool_use":
                        ev.append(_ev("call", "", 0.0, p.get("name") or "", p.get("input")))
    return meta, ev


def _ws_folder(workspace_id: str) -> str:
    f = read_json(CURSOR_USER / "workspaceStorage" / str(workspace_id) / "workspace.json", {}) or {}
    uri = f.get("folder") or ""
    return unquote(uri[7:]) if uri.startswith("file://") else ""


def _cursor_bubbles(con: sqlite3.Connection, cid: str, data: dict, full: bool) -> list:
    """A composer's messages ("bubbles"): inline in older chats, else one row each in cursorDiskKV."""
    if data.get("conversation"):
        return data["conversation"]
    order = {h.get("bubbleId"): i for i, h in enumerate(data.get("fullConversationHeadersOnly") or [])}
    result = "json_extract(value, '$.toolFormerData.result')" if full else "NULL"
    rows = con.execute(
        "SELECT key, json_extract(value, '$.type'), json_extract(value, '$.text'), json_extract(value, '$.createdAt'), "
        "json_extract(value, '$.toolFormerData.name'), json_extract(value, '$.toolFormerData.params'), " + result +
        " FROM cursorDiskKV WHERE key >= ? AND key < ? AND json_valid(value)", (f"bubbleId:{cid}:", f"bubbleId:{cid};"))
    out = [{"bubbleId": k.rsplit(":", 1)[-1], "type": ty, "text": tx, "createdAt": ca,
            "toolFormerData": {"name": n, "params": pa, "result": res} if n else None}
           for k, ty, tx, ca, n, pa, res in rows]
    out.sort(key=lambda b: (order.get(b["bubbleId"], 1 << 30), str(b.get("createdAt") or "")))
    return out


def _cursor_db_read(db: Path, cid: str, full: bool) -> tuple:
    """A Cursor IDE chat ("composer"): globalStorage keeps one row per message; the workspaces' older databases keep
    the whole chat in the workspace's composer list."""
    con = _ro(db)
    try:
        if db == CURSOR_GLOBAL_DB:
            row = con.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (f"composerData:{cid}",)).fetchone()
            data = (_json(row[0]) if row else None) or {}
            wsid = data.get("workspaceIdentifier") or {}
            cwd = ((wsid.get("uri") or {}).get("fsPath") or _ws_folder(wsid.get("id"))) if isinstance(wsid, dict) else ""
        else:
            row = con.execute("SELECT value FROM ItemTable WHERE key = 'composer.composerData'").fetchone()
            comps = ((_json(row[0]) if row else None) or {}).get("allComposers") or []
            data = next((c for c in comps if c.get("composerId") == cid), {})
            cwd = _ws_folder(db.parent.name)
        bubbles = _cursor_bubbles(con, cid, data, full)
    finally:
        con.close()
    meta = {"id": cid, "cwd": cwd or "", "started": _ts(data.get("createdAt")), "name": data.get("name") or ""}
    ev = []
    for b in bubbles:
        t, text = _ts(b.get("createdAt")), b.get("text") or ""
        if str(b.get("type")) == "1":
            role, text = _user_text(text)
            if role:
                ev.append(_ev(role, text, t))
            continue
        if text.strip():
            ev.append(_ev("assistant", text, t))
        tf = b.get("toolFormerData") or {}
        if tf.get("name"):
            ev.append(_ev("call", "", t, tf["name"], _maybe_json(tf.get("params") or tf.get("rawArgs"))))
            if full and tf.get("result"):
                ev.append(_ev("result", _flat(_maybe_json(tf["result"])), t))
    return meta, ev


def _grok_read(sdir: Path, full: bool) -> tuple:
    summary = read_json(sdir / "summary.json", {}) or {}
    info = summary.get("info") or {}
    meta = {"id": info.get("id") or sdir.name, "cwd": info.get("cwd") or unquote(sdir.parent.name),
            "started": _ts(summary.get("created_at")), "updated": _ts(summary.get("updated_at")),
            "name": summary.get("generated_title") or summary.get("session_summary") or ""}
    ev = []
    with open(sdir / "chat_history.jsonl", "rb") as fh:
        for raw in fh:
            if raw.startswith((b'{"type":"system"', b'{"type":"reasoning"')):
                continue
            if not full and raw.startswith(b'{"type":"tool_result"'):
                continue
            d = _json(raw)
            if not isinstance(d, dict):
                continue
            typ, content = d.get("type"), d.get("content")
            if typ == "user" and "prompt_index" in d:     # what the user typed (the other user lines are context)
                text = content if isinstance(content, str) else "\n".join(
                    p.get("text") or "" for p in content or [] if isinstance(p, dict))
                role, text = _user_text(text)
                if role:
                    ev.append(_ev(role, text))
            elif typ == "assistant":
                text = content if isinstance(content, str) else _flat(content)
                if (text or "").strip():
                    ev.append(_ev("assistant", text))
                for c in d.get("tool_calls") or []:
                    ev.append(_ev("call", "", 0.0, c.get("name") or "", _maybe_json(c.get("arguments"))))
            elif typ == "tool_result" and full:
                ev.append(_ev("result", _flat(content)))
            elif typ == "backend_tool_call":
                kind = d.get("kind") or {}
                ev.append(_ev("call", "", 0.0, kind.get("tool_type") or "web", kind.get("action")))
    return meta, ev


# ---------------------------------------------------------------------------------------------------- records
PATH_KEYS = ("file_path", "path", "notebook_path", "target_file", "filePath", "relative_workspace_path",
             "target_directory", "file", "target_notebook")
CMD_KEYS = ("command", "cmd")
PATCH_FILE = re.compile(r"\*\*\* (?:Add|Update|Delete) File: ([^\n\\\"'`]+)")


def _refs(name: str, args) -> tuple:
    """(paths, commands) a tool call names."""
    paths, cmds = [], []
    if isinstance(args, dict):
        for k in PATH_KEYS:
            if isinstance(args.get(k), str) and args[k].strip():
                paths.append(args[k].strip())
        for k in CMD_KEYS:
            v = args.get(k)
            v = " ".join(map(str, v)) if isinstance(v, list) else v
            if isinstance(v, str) and v.strip():
                cmds.append(v.strip())
        for k in ("input", "patch"):
            if isinstance(args.get(k), str):
                paths += PATCH_FILE.findall(args[k])
    elif isinstance(args, str):
        paths += PATCH_FILE.findall(args)
        if name != "apply_patch":
            cmds.append(args)            # Codex code-mode "exec": a short script that runs the commands
    return [p.strip() for p in paths], cmds


def _fit(items: list, budget: int) -> list:
    """Items from both ends (the first prompts set the task, the last ones say where it ended) within budget chars."""
    if sum(len(x) + 3 for x in items) <= budget:
        return items
    head, tail, used, i, j = [], [], 0, 0, len(items) - 1
    while i <= j:
        if used + len(items[i]) > budget:
            break
        head.append(items[i])
        used, i = used + len(items[i]) + 3, i + 1
        if i > j or used + len(items[j]) > budget:
            break
        tail.append(items[j])
        used, j = used + len(items[j]) + 3, j - 1
    return head + (["…"] if i <= j else []) + tail[::-1]


def _chunks(body: str) -> list:
    """[start, end, hash] spans of the search text that get a vector: the first one (title, first prompts) and up to
    MAX_CHUNKS - 1 more spread over the rest, the last one included."""
    spans, s = [], 0
    while s < len(body):
        e = min(len(body), s + CHUNK_CHARS)
        if e < len(body):
            cut = body.rfind("\n", s + CHUNK_CHARS // 2, e)
            e = cut if cut > s else e
        spans.append((s, e))
        s = e
    if len(spans) > MAX_CHUNKS:
        pick = sorted({0, *np.linspace(1, len(spans) - 1, MAX_CHUNKS - 1).round().astype(int).tolist()})
        spans = [spans[i] for i in pick]
    return [[s, e, _h(body[s:e])] for s, e in spans if body[s:e].strip()]


def _record(src: dict, meta: dict, events: list) -> dict | None:
    """The index record of one session, or None when it holds no conversation."""
    prompts, finals, paths, cmds, last = [], [], {}, {}, ""
    for e in events:
        if e["role"] == "user":
            if last:
                finals.append(last)
            prompts.append(e["text"])
            last = ""
        elif e["role"] == "note":
            finals.append(e["text"])
        elif e["role"] == "assistant":
            last = e["text"]
        elif e["role"] == "call":
            ps, cs = _refs(e["name"], e["args"])
            paths.update(dict.fromkeys(ps))
            cmds.update(dict.fromkeys(_line(c, 200) for c in cs))
    if last:
        finals.append(last)
    if not prompts and not finals:
        return None
    cwd = meta.get("cwd") or src.get("cwd") or ""
    name = _line(meta.get("name") or src.get("name") or "", 160)
    title = _line(prompts[0], 160) if prompts else name
    head = "\n".join(x for x in (title, name if name != title else "", _short(cwd)) if x)
    body = head + "\n\nASKED\n" + "\n".join("- " + _trim(p, PROMPT_CHARS) for p in
                                            _fit([_trim(p, PROMPT_CHARS) for p in prompts], PROMPTS_BUDGET))
    body += "\n\nANSWERED\n" + "\n".join("- " + f for f in _fit([_trim(f, PROMPT_CHARS) for f in finals], FINALS_BUDGET))
    refs = "\n\nFILES\n" + "\n".join(_fit(list(paths), REFS_BUDGET)) + "\n\nCOMMANDS\n" + "\n".join(_fit(list(cmds), REFS_BUDGET))
    started = meta.get("started") or 0.0
    updated = max(src.get("updated") or 0.0, meta.get("updated") or 0.0, started)
    sid = meta.get("id") or src.get("id") or ""
    return {"key": f"{src['tool']}:{sid}", "tool": src["tool"], "kind": src["kind"], "id": sid, "cwd": cwd,
            "project": _short(cwd), "account": src.get("account", ""), "started": started, "updated": updated,
            "title": title, "name": name, "prompts": len(prompts), "sub": bool(meta.get("sub")),
            "text": body + refs, "chunks": _chunks(body), "where": src["where"], "src": src["src"],
            "stamp": src["stamp"]}


# ---------------------------------------------------------------------------------------------------- discovery
# Each source is a dict: src (cache key), tool, kind, stamp (changes when the session does), updated, where (how to
# read it again), cwd when known without reading the session, and read: (reader, args).

def _claude_dirs() -> list:
    """Claude Code config dirs that have a projects folder: ~/.claude and every account in ~/.claude-accounts."""
    dirs = [CLAUDE_HOME] if (CLAUDE_HOME / "projects").is_dir() else []
    if CLAUDE_ACCOUNTS.is_dir():
        dirs += sorted(d for d in CLAUDE_ACCOUNTS.iterdir() if (d / "projects").is_dir())
    return dirs


def _claude_owners(dirs: list) -> tuple:
    """({session id: config dir} from each account's prompt history, {(account uuid, org uuid): config dir})."""
    by_session, by_account = {}, {}
    for d in dirs:
        state = read_json(HOME / ".claude.json" if d == CLAUDE_HOME else d / ".claude.json", {}) or {}
        acct = state.get("oauthAccount") or {}
        if acct.get("accountUuid"):
            by_account.setdefault((acct["accountUuid"], acct.get("organizationUuid")), str(d))
        try:
            with open(d / "history.jsonl", "rb") as fh:
                for raw in fh:
                    m = re.search(rb'"sessionId":"([0-9a-f-]{36})"', raw)
                    if m:
                        by_session.setdefault(m.group(1).decode(), str(d))
        except OSError:
            pass
    return by_session, by_account


def _claude_account(meta: dict, accounts: list, owners: tuple) -> str:
    """The config dir to resume a session from: the account whose prompt history has it, else the account named in
    the session (newer Claude Code versions record it), else the first config dir that sees the session's folder."""
    by_session, by_account = owners
    if by_session.get(meta["id"]) in accounts:
        return by_session[meta["id"]]
    own = meta.get("owner")
    if own:
        exact = by_account.get(tuple(own))
        same = [d for (a, _org), d in by_account.items() if a == own[0]]
        for d in ([exact] if exact else []) + same:
            if d in accounts:
                return d
    return accounts[0]


def _claude_sources(roots: list):
    folders = {}
    for d in _claude_dirs():
        try:
            folders.setdefault((d / "projects").resolve(strict=True), []).append(d)
        except OSError:
            continue
    encs = [_dash(r) for r in roots]
    for real, dirs in folders.items():
        for proj in os.scandir(real):
            if not proj.is_dir() or (encs and not any(proj.name == e or proj.name.startswith(e + "-") for e in encs)):
                continue
            for f in os.scandir(proj.path):
                if f.name.endswith(".jsonl") and f.is_file():
                    st = f.stat()
                    yield {"src": f.path, "tool": "claude", "kind": "cli", "stamp": [st.st_mtime_ns, st.st_size],
                           "updated": st.st_mtime, "where": {"path": f.path}, "accounts": [str(x) for x in dirs],
                           "read": (_claude_read, Path(f.path))}


def _codex_sources(roots: list):
    for base, _dirs, files in os.walk(CODEX_SESSIONS):
        for name in files:
            if name.startswith("rollout-") and name.endswith(".jsonl"):
                p = os.path.join(base, name)
                st = os.stat(p)
                yield {"src": p, "tool": "codex", "kind": "cli", "stamp": [st.st_mtime_ns, st.st_size],
                       "updated": st.st_mtime, "where": {"path": p}, "read": (_codex_read, Path(p)),
                       "cwd_of": _codex_cwd}


def _codex_cwd(src: dict) -> str:
    with open(src["src"], "rb") as fh:
        d = _json(fh.readline()) or {}
    return (d.get("payload") or {}).get("cwd") or ""


def _cursor_sources(roots: list):
    seen = set()
    # IDE chats, newest store: one header row per chat (subagent chats are part of their parent's)
    if CURSOR_GLOBAL_DB.exists():
        try:
            con = _ro(CURSOR_GLOBAL_DB)
            rows = con.execute("SELECT composerId, workspaceId, lastUpdatedAt, isSubagent, value FROM composerHeaders").fetchall()
            con.close()
        except sqlite3.Error:
            rows = []
        for cid, wsid, updated, sub, value in rows:
            seen.add(cid)
            if sub:
                continue
            h = _json(value) or {}
            ws = h.get("workspaceIdentifier") or {}
            cwd = ((ws.get("uri") or {}).get("fsPath") if isinstance(ws, dict) else "") or _ws_folder(wsid)
            yield {"src": f"{CURSOR_GLOBAL_DB}#{cid}", "tool": "cursor", "kind": "ide", "id": cid, "cwd": cwd or "",
                   "name": h.get("name") or "", "stamp": [updated or 0, h.get("conversationCheckpointLastUpdatedAt") or 0],
                   "updated": _ts(updated), "where": {"db": str(CURSOR_GLOBAL_DB), "composer": cid},
                   "read": (_cursor_db_read, CURSOR_GLOBAL_DB, cid)}
    # older IDE chats, kept whole in each workspace's database
    wsroot = CURSOR_USER / "workspaceStorage"
    for ws in (os.scandir(wsroot) if wsroot.is_dir() else ()):
        db = Path(ws.path) / "state.vscdb"
        if not db.exists():
            continue
        try:
            con = _ro(db)
            row = con.execute("SELECT value FROM ItemTable WHERE key = 'composer.composerData'").fetchone()
            con.close()
        except sqlite3.Error:
            continue
        for c in ((_json(row[0]) if row else None) or {}).get("allComposers") or []:
            cid = c.get("composerId")
            if not cid or cid in seen or not c.get("conversation"):
                continue
            seen.add(cid)
            yield {"src": f"{db}#{cid}", "tool": "cursor", "kind": "ide", "id": cid, "cwd": _ws_folder(ws.name),
                   "name": c.get("name") or "", "stamp": [c.get("lastUpdatedAt") or 0, len(c["conversation"])],
                   "updated": _ts(c.get("lastUpdatedAt") or c.get("createdAt")),
                   "where": {"db": str(db), "composer": cid}, "read": (_cursor_db_read, db, cid)}
    # cursor-agent chats (and IDE chats that are not in the databases above): transcripts
    encs = [_dash1(r) for r in roots]
    for proj in (os.scandir(CURSOR_PROJECTS) if CURSOR_PROJECTS.is_dir() else ()):
        tdir = Path(proj.path) / "agent-transcripts"
        if not tdir.is_dir() or (encs and not any(proj.name == e or proj.name.startswith(e + "-") for e in encs)):
            continue
        for chat in os.scandir(tdir):
            f = Path(chat.path) / f"{chat.name}.jsonl"
            if chat.name in seen or not f.is_file():
                continue
            st = f.stat()
            yield {"src": str(f), "tool": "cursor", "kind": "agent", "id": chat.name, "stamp": [st.st_mtime_ns, st.st_size],
                   "updated": st.st_mtime, "where": {"path": str(f)}, "folder": proj.name,
                   "read": (_cursor_transcript_read, f)}


def _grok_sources(roots: list):
    for cdir in (os.scandir(GROK_SESSIONS) if GROK_SESSIONS.is_dir() else ()):
        if not cdir.is_dir():
            continue
        cwd = unquote(cdir.name)
        if not _inside(cwd, roots):
            continue
        for s in os.scandir(cdir.path):
            hist = Path(s.path) / "chat_history.jsonl"
            if not hist.is_file():
                continue
            st = hist.stat()
            yield {"src": s.path, "tool": "grok", "kind": "cli", "id": s.name, "cwd": cwd,
                   "stamp": [st.st_mtime_ns, st.st_size], "updated": st.st_mtime, "where": {"path": s.path},
                   "read": (_grok_read, Path(s.path))}


SOURCES = {"claude": _claude_sources, "codex": _codex_sources, "cursor": _cursor_sources, "grok": _grok_sources}


def _events(rec: dict, full: bool = True) -> list:
    """The events of an indexed session, read again from where it lives."""
    w, tool = rec["where"], rec["tool"]
    if tool == "claude":
        return _claude_read(Path(w["path"]), full)[1]
    if tool == "codex":
        return _codex_read(Path(w["path"]), full)[1]
    if tool == "grok":
        return _grok_read(Path(w["path"]), full)[1]
    if "db" in w:
        return _cursor_db_read(Path(w["db"]), w["composer"], full)[1]
    return _cursor_transcript_read(Path(w["path"]), full)[1]


# ---------------------------------------------------------------------------------------------------- the index
class SessionIndex:
    """The sessions of one scope (all, or those inside a set of roots): records, chunk vectors and BM25."""

    def __init__(self, roots=None, model=None):
        self.roots = _norm_roots(roots)
        scope = "roots-" + _h("\n".join(self.roots))[:10] if self.roots else "all"
        self.dir = INDEX_ROOT / scope
        self.model = model             # a fastembed TextEmbedding (e.g. the Retriever's); loaded when needed
        self.records: list = []
        self.emb: np.ndarray | None = None      # one row per chunk
        self.owner: np.ndarray | None = None    # the record each row belongs to
        self.bm25: BM25 | None = None
        self.loaded = 0.0
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- embeddings
    def _model(self):
        if self.model is None:
            from fastembed import TextEmbedding
            self.model = TextEmbedding(model_name=config.EMBED_MODEL, cache_dir=str(config.EMBED_CACHE), threads=2)
        return self.model

    def _embed(self, texts: list) -> np.ndarray:
        v = np.asarray(list(self._model().embed([t[:2000] for t in texts], batch_size=32)), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    # ---------------------------------------------------------------- build
    def build(self, progress=None) -> dict:
        """Read new and changed sessions, drop vanished ones, embed new chunks. Returns counts per tool. When nothing
        changed it only looks at the files' sizes and times (a few seconds) and rewrites nothing."""
        say = progress or (lambda msg: None)
        t0 = time.time()
        with _flock(self.dir / ".lock"):
            old = {r["src"]: r for r in (read_json(self.dir / "sessions.json", {}) or {}).get("sessions", [])}
            forks = _forks()
            stats = {t: Counter() for t in TOOLS}
            owners, out, changed = None, [], False
            for tool in TOOLS:
                for src in SOURCES[tool](self.roots):
                    st = stats[tool]
                    if src.get("id") in forks:
                        continue
                    prev = old.get(src["src"])
                    if prev and prev["stamp"] == src["stamp"]:
                        out.append(prev)
                        st["sessions" if "key" in prev else "skipped"] += 1
                        continue
                    changed = True
                    stub = {"src": src["src"], "stamp": src["stamp"]}     # read once, nothing to keep
                    if self.roots:
                        cwd = src.get("cwd")
                        if cwd is None and src.get("cwd_of"):
                            cwd = src["cwd_of"](src)
                        if cwd is not None and not _inside(cwd, self.roots):
                            out.append(stub)
                            st["skipped"] += 1
                            continue
                    try:
                        meta, events = src["read"][0](*src["read"][1:], False)
                    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
                        say(f"  {tool}: cannot read {src['src']}: {type(exc).__name__}: {exc}")
                        st["errors"] += 1
                        continue
                    if tool == "cursor" and src["kind"] == "agent" and not meta.get("cwd"):
                        meta["cwd"] = _undash(src["folder"])
                    if tool == "claude":
                        if owners is None:
                            owners = _claude_owners(_claude_dirs())
                        src["account"] = _claude_account(meta, src["accounts"], owners)
                    rec = _record(src, meta, events)
                    if rec is None or rec["id"] in forks or not _inside(rec["cwd"], self.roots):
                        out.append(stub)
                        st["skipped"] += 1
                        continue
                    if tool == "claude":
                        rec["accounts"] = src["accounts"]
                    out.append(rec)
                    st["sessions"] += 1
                    st["read"] += 1
                    if st["read"] % 200 == 0:
                        say(f"  {tool}: read {st['read']} sessions ({time.time() - t0:.0f} s)")
                say(f"{tool}: {dict(st)}")
            changed = changed or len(out) != len(old) or not (self.dir / "vectors.npy").exists()
            n_vec = 0
            if changed:
                n_vec = self._update_vectors([r for r in out if "key" in r], say)
                data = json.dumps({"version": 1, "roots": self.roots, "built": time.time(), "sessions": out},
                                  ensure_ascii=False, separators=(",", ":"))
                tmp = self.dir / ".sessions.json.tmp"
                tmp.write_text(data)
                os.replace(tmp, self.dir / "sessions.json")
        self.load(force=changed)
        out_stats = {t: dict(c) for t, c in stats.items()}
        out_stats["vectors_new"] = n_vec
        out_stats["seconds"] = round(time.time() - t0, 1)
        return out_stats

    def _update_vectors(self, recs: list, say) -> int:
        """Embed the chunks that have no vector yet; keep only the vectors still in use."""
        keys = (read_json(self.dir / "vectors.json", []) or [])
        try:
            vecs = np.load(self.dir / "vectors.npy")
        except (OSError, ValueError):
            vecs, keys = np.zeros((0, 384), np.float16), []
        have = {k: i for i, k in enumerate(keys[: len(vecs)])}
        need = {}
        for r in recs:
            for s, e, h in r["chunks"]:
                need.setdefault(h, r["text"][s:e])
        missing = [h for h in need if h not in have]
        new = np.zeros((0, vecs.shape[1] if len(vecs) else 384), np.float32)
        if missing:
            say(f"embedding {len(missing)} chunks")
            parts = []
            for i in range(0, len(missing), 256):
                parts.append(self._embed([need[h] for h in missing[i:i + 256]]))
                say(f"  {min(i + 256, len(missing))}/{len(missing)}")
            new = np.concatenate(parts)
        order = list(need)
        pos = {h: i for i, h in enumerate(missing)}
        dim = new.shape[1] if len(new) else vecs.shape[1] if len(vecs) else 384
        mat = np.zeros((len(order), dim), np.float16)
        for i, h in enumerate(order):
            mat[i] = vecs[have[h]] if h in have else new[pos[h]]
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / ".vectors.npy.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, mat)
        os.replace(tmp, self.dir / "vectors.npy")
        write_json(self.dir / "vectors.json", order)
        return len(missing)

    # ---------------------------------------------------------------- load and search
    def load(self, force: bool = False) -> bool:
        """Load the cached index (False when there is none yet)."""
        path = self.dir / "sessions.json"
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return False
        if not force and self.loaded >= mtime:
            return True
        data = read_json(path, {}) or {}
        recs = [r for r in data.get("sessions", []) if "key" in r]
        keys = read_json(self.dir / "vectors.json", []) or []
        try:
            vecs = np.load(self.dir / "vectors.npy").astype(np.float32)
        except (OSError, ValueError):
            vecs, keys = np.zeros((0, 384), np.float32), []
        row = {k: i for i, k in enumerate(keys[: len(vecs)])}
        rows, owner = [], []
        for i, r in enumerate(recs):
            for _s, _e, h in r["chunks"]:
                if h in row:
                    rows.append(row[h])
                    owner.append(i)
        bm25 = BM25([r["text"] for r in recs]) if recs else None
        with self._lock:
            self.records, self.bm25 = recs, bm25
            self.emb = vecs[rows] if rows else np.zeros((0, vecs.shape[1] if len(vecs) else 384), np.float32)
            self.owner = np.asarray(owner, dtype=np.int64)
            self.loaded = mtime
        return True

    def ensure(self) -> None:
        """Load the cached index, or build it the first time."""
        if not self.load():
            self.build()

    def get(self, ref: str) -> dict | None:
        """A record by key ("claude:<id>"), id, or a unique prefix of an id."""
        self.ensure()
        ref = (ref or "").strip()
        tool, _, rid = ref.partition(":") if ref.split(":", 1)[0] in TOOLS else ("", "", ref)
        cand = [r for r in self.records if (not tool or r["tool"] == tool) and r["id"].startswith(rid)]
        exact = [r for r in cand if r["id"] == rid]
        return (exact or cand)[0] if len(exact) == 1 or len(cand) == 1 else None

    def search(self, query: str, k: int = 5) -> list:
        """The k sessions that best match the query, best first, each with its score and the matching snippet."""
        self.ensure()
        with self._lock:
            recs, emb, owner, bm25 = self.records, self.emb, self.owner, self.bm25
        if not recs or not query.strip():
            return []
        qv = self._embed([query])[0]
        n = len(recs)
        cos = np.full(n, -1.0, dtype=np.float32)
        chunk_cos = emb @ qv if len(emb) else np.zeros(0, np.float32)
        if len(chunk_cos):
            np.maximum.at(cos, owner, chunk_cos)
        bm = bm25.scores(query)
        r_cos = np.empty(n, dtype=np.int64)
        r_cos[np.argsort(-cos)] = np.arange(n)
        r_bm = np.empty(n, dtype=np.int64)
        r_bm[np.argsort(-bm)] = np.arange(n)
        fused = 1.0 / (60 + r_cos) + np.where(bm > 0, 1.0 / (60 + r_bm), 0.0)
        out = []
        for i in np.argsort(-fused)[:k]:
            r = recs[int(i)]
            rows = np.flatnonzero(owner == i)
            best = r["chunks"][int(np.argmax(chunk_cos[rows]))] if len(rows) else None
            out.append(dict(hit(r), score=round(float(fused[i]), 5), cos=round(float(cos[i]), 3),
                            bm25=round(float(bm[i]), 2), snippet=_snippet(r["text"], query, best)))
        return out

    def stats(self) -> dict:
        self.ensure()
        c = Counter(r["tool"] for r in self.records)
        return {"dir": str(self.dir), "roots": self.roots, "sessions": dict(c), "chunks": int(len(self.emb))}


def hit(r: dict) -> dict:
    """What callers get for a session (search results, ask()'s source): no search text, readable times."""
    return {"key": r["key"], "tool": r["tool"], "kind": r["kind"], "id": r["id"], "title": r["title"],
            "name": r.get("name", ""), "project": r["project"], "cwd": r["cwd"], "account": r.get("account", ""),
            "started": _iso(r["started"]), "updated": _iso(r["updated"]), "updated_ts": r["updated"],
            "prompts": r.get("prompts", 0), "where": r["where"], "resume": _can_resume(r)[0]}


def _snippet(text: str, query: str, best, width: int = 300) -> str:
    """The part of the search text where most query words meet (else the best-matching chunk)."""
    low = text.lower()
    hits = sorted((m.start(), w) for w in set(tokens(query)) for m in re.finditer(r"\b" + re.escape(w), low))
    start, most = None, 0
    for i, (p, _w) in enumerate(hits):
        words = set()
        for q, w in hits[i:]:
            if q >= p + width:
                break
            words.add(w)
        if len(words) > most:
            start, most = p, len(words)
    if start is None:
        start = best[0] if best else 0
    s = max(0, start - 60)
    nl = text.rfind("\n", s, start)
    return _line(text[nl + 1 if nl >= 0 else s:][:width], width)


_INDEXES: dict = {}


def get_index(roots=None, model=None) -> SessionIndex:
    """The index of the given roots (None: the session_roots setting), shared by the module's callers."""
    roots = _norm_roots(config.settings().get("session_roots", []) if roots is None else roots)
    key = tuple(roots)
    if key not in _INDEXES:
        _INDEXES[key] = SessionIndex(roots, model)
    elif model is not None and _INDEXES[key].model is None:
        _INDEXES[key].model = model
    return _INDEXES[key]


def build(roots=None, progress=None) -> dict:
    return get_index(roots).build(progress=progress)


def search(query: str, k: int = 5, roots=None) -> list:
    """Sessions that match the query: dicts of hit() plus score, cos, bm25 and snippet."""
    return get_index(roots).search(query, k)


# ---------------------------------------------------------------------------------------------------- read
READ_SYSTEM = """You answer a colleague's question about work that was done in a coding-agent session, using ONLY the
session log you are given (the user's prompts, the agent's messages, its tool calls and their outputs). Never guess and
never use outside knowledge. Quote the log exactly in the evidence. Reply with JSON only."""

READ_USER = """Session: {tool} · "{title}" · project {project} · last active {updated}

LOG (excerpts in order; "…" marks skipped parts):
{log}

Question: {question}

Reply with JSON: {{"found": true or false, "answer": "one to three sentences with the exact numbers and units",
"evidence": ["up to three short exact quotes from the log"]}}
If the log does not contain the answer, reply {{"found": false, "answer": "not in this session", "evidence": []}}."""


def _render(e: dict, n: int) -> str:
    if e["role"] == "call":
        args = e["args"] if isinstance(e["args"], str) else json.dumps(e["args"], ensure_ascii=False)
        text = f"{e['name']}: {args}"
    else:
        text = e["text"]
    label = {"user": "USER", "note": "SUMMARY", "assistant": "AGENT", "call": "TOOL CALL", "result": "TOOL OUTPUT"}[e["role"]]
    when = f" {_iso(e['t'])}" if e.get("t") else ""
    return f"[{n}] {label}{when}: {_trim(text, EVENT_CHARS[e['role']])}"


def excerpt(events: list, question: str, budget: int = READ_CHARS) -> str:
    """The parts of a session log that matter for the question: the first prompt, the events that match it best
    (with a neighbour on each side), all prompts in short, and the agent's last messages; whole if the log is short."""
    lines = [_render(e, i) for i, e in enumerate(events)]
    if sum(len(x) + 1 for x in lines) <= budget:
        return "\n".join(lines)
    keep, used = set(), 0

    def take(i: int) -> bool:
        nonlocal used
        if i in keep or not 0 <= i < len(lines):
            return True
        if used + len(lines[i]) > budget:
            return False
        keep.add(i)
        used += len(lines[i]) + 1
        return True

    users = [i for i, e in enumerate(events) if e["role"] == "user"]
    agents = [i for i, e in enumerate(events) if e["role"] == "assistant"]
    for i in users[:1] + agents[-3:]:
        take(i)
    scores = BM25([lines[i] for i in range(len(lines))]).scores(question)
    for i in np.argsort(-scores):
        if scores[i] <= 0 or not take(int(i)):
            break
        take(int(i) - 1)
        take(int(i) + 1)
    out, prev = [], -1
    prompts = {i for i in users if i not in keep}
    for i in sorted(keep | prompts):
        if i in prompts:
            if used + 200 > budget:
                continue
            used += 200
            line = f"[{i}] USER: {_line(events[i]['text'], 180)}"
        else:
            line = lines[i]
        if i != prev + 1:
            out.append("…")
        out.append(line)
        prev = i
    if prev != len(lines) - 1:
        out.append("…")
    return "\n".join(out)


async def _read(rec: dict, question: str, llm: LLM, deadline: float, model: str) -> dict:
    try:
        events = await asyncio.to_thread(_events, rec, True)
    except (OSError, sqlite3.Error, ValueError) as exc:
        return {"answer": "", "found": False, "error": f"read: cannot read the session: {exc}"}
    log = excerpt(events, question)
    msg = READ_USER.format(tool=rec["tool"], title=rec["title"], project=rec["project"] or "?",
                           updated=_iso(rec["updated"]), log=log, question=question)
    try:
        text = await llm.chat([{"role": "system", "content": READ_SYSTEM}, {"role": "user", "content": msg}],
                              model=model, effort="low", max_tokens=1500, think=600,
                              timeout=max(5.0, deadline - time.monotonic()))
    except (LLMError, asyncio.TimeoutError) as exc:
        return {"answer": "", "found": False, "error": f"read: {exc}", "log_chars": len(log)}
    try:
        j = parse_json(text)
    except ValueError:
        j = {"answer": text.strip()}
    answer = str(j.get("answer") or "").strip()
    found = bool(j.get("found", True)) and bool(answer) and "not in this session" not in answer.lower()
    evidence = [_line(str(x), 300) for x in (j.get("evidence") or []) if str(x).strip()][:3]
    return {"answer": answer or "not in this session", "found": found, "evidence": evidence, "log_chars": len(log)}


# ---------------------------------------------------------------------------------------------------- resume
RESUME_PROMPT = """A colleague in a meeting asks about the work in this conversation: "{question}"
Answer from this conversation. If the answer is not in it, look at the files of this project, but only read them (with
your file tools, or with commands that only read, such as ls, cat or grep): do not create, change or delete anything and
do not run programs or scripts. Reply in at most three sentences with the exact
numbers and units. Then write a line "Evidence:" followed by up to three short exact quotes, each with its source (the
file path, or "conversation"). If you cannot find the answer, reply only "not found"."""


def _env() -> dict:
    """The environment for an agent run: without the variables of a Claude Code session this may run inside."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_PID",
                                                                      "CLAUDE_EFFORT", "CLAUDE_CONFIG_DIR"))}


def _can_resume(rec: dict) -> tuple:
    """(True, "") when the session can be asked in a fork that leaves it untouched, else (False, why not)."""
    if rec["tool"] not in RESUMABLE:
        return False, ("Cursor cannot fork a chat (cursor-agent --resume appends to the original; IDE chats cannot be "
                       "resumed headless)")
    if not rec.get("cwd") or not os.path.isdir(rec["cwd"]):
        return False, f"the session's folder {rec.get('cwd') or '?'} no longer exists"
    return True, ""


def _resume_spec(rec: dict, prompt: str) -> dict:
    """The command that asks a fork of the session, read-only. cleanup: run after it ends (a Grok fork is deleted)."""
    env, sid = _env(), rec["id"]
    if rec["tool"] == "claude":
        acct = rec.get("account") or ""
        if acct and os.path.realpath(acct) != os.path.realpath(CLAUDE_HOME):
            env["CLAUDE_CONFIG_DIR"] = acct        # the account that owns the session
        cmd = [CLAUDE_BIN, "-p", "--resume", sid, "--fork-session", "--no-session-persistence",
               "--tools", "Read,Grep,Glob", "--allowedTools", "Read,Grep,Glob", "--permission-mode", "dontAsk",
               "--effort", "low", "--settings", '{"disableAllHooks": true}', "--output-format", "stream-json", "--verbose"]
        return {"cmd": cmd, "env": env, "stdin": prompt}
    if rec["tool"] == "codex":
        cmd = [CODEX_BIN, "exec", "fork", "--ephemeral", "--skip-git-repo-check", "-c", 'sandbox_mode="read-only"',
               "-c", 'approval_policy="never"', "-c", 'model_reasoning_effort="low"', "--json", sid, "-"]
        return {"cmd": cmd, "env": env, "stdin": prompt}
    fork = str(uuid.uuid4())
    _add_fork(fork)
    cmd = [GROK_BIN, "--resume", sid, "--fork-session", "--session-id", fork, "--cwd", rec["cwd"],
           "--permission-mode", "plan", "--tools", "read_file,list_dir,grep", "--no-memory", "--no-subagents",
           "--disable-web-search", "--effort", "low", "--output-format", "stream-json", "-p"]
    return {"cmd": cmd, "env": env, "stdin": prompt, "fork": fork,
            "cleanup": lambda: _grok_delete(fork, rec["cwd"])}


def _grok_delete(fork: str, cwd: str) -> None:
    """Delete the fork a Grok resume made (only that session: its id is new and ours)."""
    try:
        subprocess.run([GROK_BIN, "sessions", "delete", fork], env=_env(), stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass
    left = GROK_SESSIONS / quote(cwd, safe="") / fork
    if left.is_dir() and left.parent.parent == GROK_SESSIONS:
        shutil.rmtree(left, ignore_errors=True)


async def _run(cmd: list, cwd: str, env: dict, stdin: str, timeout: float) -> tuple:
    """(return code, stdout lines, stderr tail, timed out). The whole process group is stopped at the timeout, and
    the output written until then is kept."""
    proc = await asyncio.create_subprocess_exec(*cmd, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                                                start_new_session=True, limit=1 << 24)
    lines, err = [], bytearray()

    async def out():
        async for raw in proc.stdout:
            lines.append(raw.decode("utf-8", "replace"))

    async def errs():
        while chunk := await proc.stderr.read(65536):
            err.extend(chunk)
            del err[:-20000]

    try:
        proc.stdin.write(stdin.encode())
        await proc.stdin.drain()
        proc.stdin.close()
    except (BrokenPipeError, ConnectionResetError):
        pass      # it ended before reading the prompt: its output says why
    timed_out = False
    try:
        await asyncio.wait_for(asyncio.gather(out(), errs(), proc.wait()), timeout)
    except asyncio.TimeoutError:
        timed_out = True
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                await asyncio.wait_for(proc.wait(), 3)
                break
            except asyncio.TimeoutError:
                continue
    return proc.returncode, lines, err.decode("utf-8", "replace")[-1500:], timed_out


def _final_text(tool: str, lines: list) -> tuple:
    """(the agent's last message, error) from its JSON-lines output."""
    last, result, error = "", "", ""
    for line in lines:
        d = _json(line)
        if not isinstance(d, dict):
            continue
        if tool == "codex":
            item = d.get("item") or {}
            if d.get("type") == "item.completed" and item.get("type") == "agent_message" and item.get("text"):
                last = item["text"]
            elif d.get("type") in ("error", "turn.failed"):
                error = _line(json.dumps(d.get("error") or d.get("message") or d, ensure_ascii=False), 300)
        elif d.get("type") == "assistant":
            parts = (d.get("message") or {}).get("content") or []
            text = "".join(p.get("text") or "" for p in parts if isinstance(p, dict) and p.get("type") == "text")
            if text.strip():
                last = text
        elif d.get("type") == "result":
            if isinstance(d.get("result"), str):
                result = d["result"]
            if d.get("is_error"):
                error = _line(str(d.get("result") or d.get("subtype") or "error"), 300)
    return (last or result).strip(), error


def _split_evidence(text: str) -> tuple:
    """(answer, [quotes]) from 'answer ... Evidence: - quote ...'."""
    parts = re.split(r"\n\s*[*_#]*\s*Evidence\s*[*_]*\s*:?\s*[*_]*\s*", "\n" + text, maxsplit=1, flags=re.I)
    answer = parts[0].strip()
    quotes = []
    if len(parts) > 1:
        for line in parts[1].splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if line:
                quotes.append(_line(line, 300))
    return answer, quotes[:3]


def _fingerprint(rec: dict) -> tuple:
    """Size and mtime of the session's own files, to check that a resume left them as they were."""
    path = Path(rec["where"].get("path") or rec["where"].get("db") or "")
    files = [path / "chat_history.jsonl", path / "summary.json"] if path.is_dir() else [path]
    out = []
    for f in files:
        try:
            st = f.stat()
            out.append((str(f), st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((str(f), None, None))
    return tuple(out)


async def _resume(rec: dict, question: str, deadline: float) -> dict:
    ok, why = _can_resume(rec)
    if not ok:
        return {"answer": "", "found": False, "error": f"resume: {why}"}
    spec = _resume_spec(rec, RESUME_PROMPT.format(question=question.replace('"', "'")))
    before = _fingerprint(rec)
    try:
        rc, lines, err, timed_out = await _run(spec["cmd"], rec["cwd"], spec["env"], spec["stdin"],
                                               max(5.0, deadline - time.monotonic() - 2))
    except OSError as exc:
        return {"answer": "", "found": False, "error": f"resume: {exc}"}
    finally:
        if spec.get("cleanup"):
            await asyncio.to_thread(spec["cleanup"])
    text, error = _final_text(rec["tool"], lines)
    out = {"command": " ".join(spec["cmd"]) + "  (question on stdin)"}
    if _fingerprint(rec) != before:
        out["warning"] = "the original session's file changed while it was asked (it may be in use)"
    if timed_out:
        out["error"] = "resume: timed out" + ("; this is its last message so far" if text else "")
    elif error or (rc and not text):
        out["error"] = f"resume: {error or _line(err, 300) or f'exit code {rc}'}"
    answer, quotes = _split_evidence(text)
    found = bool(answer) and not re.match(r"^\W*not found\W*$", answer, re.I)
    return dict(out, answer=answer or "not found", found=found, evidence=quotes)


# ---------------------------------------------------------------------------------------------------- ask
def _source(rec: dict) -> dict:
    return {"tool": rec["tool"], "id": rec["id"], "title": rec["title"], "project": rec["project"],
            "updated": _iso(rec["updated"]) if isinstance(rec["updated"], (int, float)) else rec["updated"]}


async def ask(session, question: str, mode: str = "auto", llm: LLM | None = None, timeout: float = ASK_TIMEOUT,
              model: str = "fast", roots=None) -> dict:
    """Ask one session a question. session: a search hit, a record, or an id / "tool:id" / unique id prefix.
    mode: "read" (from the log), "resume" (a read-only fork of the session; tools that cannot fork are read),
    "auto" (read, then resume when the log does not hold the answer and the tool can fork).
    Returns {"answer", "found", "mode", "seconds", "source": {tool, id, title, project, updated}, "evidence": [...]}
    plus "error" / "note" / "read_answer" when something did not work out. Never raises for a failed tier."""
    t0 = time.monotonic()
    deadline = t0 + timeout
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if isinstance(session, dict) and "where" in session and "updated" in session:
        rec = dict(session, updated=session.get("updated_ts", session["updated"]))
    else:
        rec = get_index(roots).get(str(session.get("key") if isinstance(session, dict) else session))
    if rec is None:
        return {"answer": "", "found": False, "mode": mode, "seconds": 0.0, "source": {}, "evidence": [],
                "error": f"no indexed session matches {session!r}"}
    out = {"answer": "", "found": False, "mode": mode, "seconds": 0.0, "source": _source(rec), "evidence": []}
    can, why = _can_resume(rec)
    own = llm is None
    llm = llm or LLM()
    try:
        if mode in ("read", "auto") or not can:
            out.update(await _read(rec, question, llm, deadline - (RESUME_MIN if mode == "auto" and can else 0), model))
            out["mode"] = "read"
            if mode == "resume":
                out["note"] = f"answered by reading the log: {why}"
        if can and (mode == "resume" or (mode == "auto" and not out["found"]
                                         and deadline - time.monotonic() >= RESUME_MIN)):
            read = {k: out.pop(k) for k in ("answer", "found", "evidence", "error") if k in out}
            r = await _resume(rec, question, deadline)
            if mode == "auto" and not r.get("found"):
                out.update(read, resume_error=r.get("error") or "resume: " + (r.get("answer") or "no answer"))
            else:
                out.update(r, mode="resume")
                if read.get("answer"):
                    out["read_answer"] = read["answer"]
    finally:
        if own:
            await llm.close()
    out["seconds"] = round(time.monotonic() - t0, 1)
    return out


# ---------------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    import argparse
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--roots", nargs="*", metavar="DIR",
                        help="only sessions that ran inside these folders (default: the session_roots setting; "
                             "--roots with no folder: all sessions)")
    ap = argparse.ArgumentParser(prog="python -m meetings_live.sessions", parents=[common],
                                 description="Index the coding-agent sessions on this laptop, search them, ask one.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", parents=[common], help="read new and changed sessions")
    sub.add_parser("stats", parents=[common], help="what the index holds")
    s = sub.add_parser("search", parents=[common], help="sessions that match a query")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    a = sub.add_parser("ask", parents=[common], help="ask one session a question")
    a.add_argument("id", help="session id, tool:id, or a unique id prefix")
    a.add_argument("question")
    a.add_argument("--mode", default="auto", choices=MODES)
    a.add_argument("--model", default="fast", help='"fast" or "deep" model for read')
    a.add_argument("--timeout", type=float, default=ASK_TIMEOUT)
    args = ap.parse_args(argv)
    try:
        os.nice(10)      # indexing is background work
    except OSError:
        pass
    idx = get_index(args.roots)
    if args.cmd == "index":
        print(f"index: {idx.dir} (roots: {', '.join(idx.roots) or 'all'})", file=sys.stderr)
        print(json.dumps(idx.build(progress=lambda m: print(m, file=sys.stderr, flush=True)), indent=1))
    elif args.cmd == "stats":
        print(json.dumps(idx.stats(), indent=1))
    elif args.cmd == "search":
        t = time.time()
        hits = idx.search(args.query, args.k)
        for h in hits:
            print(f"{h['score']:.4f}  cos {h['cos']:.2f}  bm25 {h['bm25']:5.1f}  {h['tool']}:{h['id']}  {h['updated']}  "
                  f"{h['project']}\n    {h['title']}\n    > {h['snippet']}")
        print(f"({len(hits)} hits in {time.time() - t:.2f} s)", file=sys.stderr)
    else:
        print(json.dumps(asyncio.run(ask(args.id, args.question, args.mode, timeout=args.timeout, model=args.model,
                                         roots=args.roots)), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
