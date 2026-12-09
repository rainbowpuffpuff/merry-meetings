"""Build deploy/data/ for the cloud stage demo: what the server may know, and nothing more.

  meetings/        the invented demo meetings only (no audio; Meetings Live recordings, i.e. folders with live/
                   or audio files, are left out: those are real sessions)
  index/meetings   the demo meetings index without the left-out meetings
  index/papers     only the papers stage/pack.json cites ("papers": DOIs or exact titles)
  config/          the "stage" profile (neutral persona, the model through the laptop relay) and a fresh token
  sessions/, voices/  empty

  .venv/bin/python deploy/build_data.py [--relay <laptop-tailnet-ip>:18791]
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "data"
HOME = Path.home()
MEETINGS = HOME / "Downloads/work/meetings-demo"
MEETINGS_INDEX = HOME / ".local/share/meetings-live/profiles/demo-mock/index"
PAPERS_INDEX = HOME / "Downloads/software_i_built/local-macrae/index"
SKIP_FILES = {".m4a", ".wav", ".mp3", ".ogg", ".opus", ".flac", ".webm"}

PERSONA = ("You are a sharp research companion sitting next to a PhD researcher in computational chemistry: molecular "
           "dynamics, force fields, ions and water, membranes and lipids, and the experiments that validate "
           "simulations. During a live talk, meeting or conversation you help them follow, contribute and ask good "
           "questions. Be concrete and brief; tie points to their earlier meetings and papers when it really helps.")


def real_session(d: Path) -> bool:
    return (d / "live").exists() or any(f.suffix.lower() in SKIP_FILES for f in d.iterdir() if f.is_file())


def copy_meetings() -> set:
    dst = OUT / "meetings"
    keep = set()
    for d in sorted(MEETINGS.iterdir()):
        if not d.is_dir() or real_session(d):
            if d.is_dir():
                print(f"  left out {d.name} (a recording, not a demo meeting)")
            continue
        keep.add(d.name)
        shutil.copytree(d, dst / d.name, ignore=lambda _d, names: [
            n for n in names if Path(n).suffix.lower() in SKIP_FILES or n in ("work", "clean")])
    return keep


def filter_meetings_index(keep: set) -> int:
    data = json.loads((MEETINGS_INDEX / "items.json").read_text())
    emb = np.load(MEETINGS_INDEX / "emb.npy")
    idx = [i for i, it in enumerate(data["items"]) if it["meeting"].split("/")[0] in keep]
    data["items"] = [data["items"][i] for i in idx]
    for t in data.get("topics", []):
        t["meetings"] = [m for m in t.get("meetings", []) if m in keep]
    out = OUT / "index" / "meetings"
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(data, ensure_ascii=False))
    np.save(out / "emb.npy", emb[idx])
    meta = json.loads((MEETINGS_INDEX / "meta.json").read_text())
    meta["items"] = len(idx)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return len(idx)


def norm(s: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s or "").split())


def filter_papers(wanted: list) -> list:
    man = json.loads((PAPERS_INDEX / "manifest.json").read_text())
    papers = json.loads((PAPERS_INDEX / man["files"]["papers"]).read_text())
    emb = np.load(PAPERS_INDEX / man["files"]["embeddings"])
    keys = papers.keys() if isinstance(papers, dict) else range(len(papers))
    want_doi = {w.lower().strip() for w in wanted if w.lower().startswith("10.")}
    want_title = {norm(w) for w in wanted if not w.lower().startswith("10.")}
    chosen = {k for k in keys if (papers[k].get("doi") or "").lower() in want_doi
              or norm(papers[k].get("title", "")) in want_title}
    found = {(papers[k].get("doi") or "").lower() for k in chosen} | {norm(papers[k].get("title", "")) for k in chosen}
    missing = [w for w in wanted if w.lower().strip() not in found and norm(w) not in found]
    if missing:
        print("  papers not found in the index:", missing)
    rows, chunks = [], []
    for i, line in enumerate(open(PAPERS_INDEX / man["files"]["chunks"])):
        c = json.loads(line)
        if c["paper"] in chosen or str(c["paper"]) in {str(k) for k in chosen}:
            rows.append(i)
            chunks.append(line if line.endswith("\n") else line + "\n")
    out = OUT / "index" / "papers"
    out.mkdir(parents=True, exist_ok=True)
    sub = {k: papers[k] for k in chosen} if isinstance(papers, dict) else papers  # list: keep positions valid
    if not isinstance(papers, dict):
        sub = [p if i in chosen else {} for i, p in enumerate(papers)]
    (out / "papers.json").write_text(json.dumps(sub, ensure_ascii=False))
    (out / "chunks.jsonl").write_text("".join(chunks))
    np.save(out / "emb.npy", emb[rows] if rows else emb[:0])
    (out / "manifest.json").write_text(json.dumps({
        "version": 1, "papers": len(chosen), "chunks": len(rows), "embedder": man.get("embedder"), "dim": man.get("dim"),
        "files": {"papers": "papers.json", "chunks": "chunks.jsonl", "embeddings": "emb.npy"}}, indent=1))
    return sorted(papers[k].get("title", "")[:70] for k in chosen)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relay", default="<laptop-tailnet-ip>:18791", help="the laptop relay, tailnet address:port")
    a = ap.parse_args()
    pack = ROOT / "stage" / "pack.json"
    if not pack.exists():
        print("  stage/pack.json is missing: no papers this time (rebuild once the pack exists)")
    wanted = (json.loads(pack.read_text()).get("papers") or []) if pack.exists() else []
    wanted = [w if isinstance(w, str) else (w.get("doi") or w.get("title") or "") for w in wanted]   # {label,doi,title}
    wanted = [w for w in wanted if w]
    token_file = OUT / "config" / "token"
    old_token = token_file.read_text() if token_file.exists() else ""
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "config" / "profiles").mkdir(parents=True)
    for d in ("sessions", "voices"):
        (OUT / d).mkdir()
    keep = copy_meetings()
    n_items = filter_meetings_index(keep)
    titles = filter_papers(wanted)
    profile = {
        "title": "Stage demo",
        "persona": PERSONA,
        "providers": [{"name": "Laptop relay", "url": f"http://{a.relay}/v1", "deep": "glm", "fast": "glm-5.3-flash",
                       "concurrency": 4, "headers_env": {"X-Relay-Token": "MEETINGS_LIVE_RELAY_TOKEN"}}],
        "settings": {"sync_host": "", "voicebank": False, "postprocess": False, "laptop_mic": False},
    }
    (OUT / "config" / "profiles" / "stage.json").write_text(json.dumps(profile, indent=1))
    token_file.write_text(old_token or secrets.token_urlsafe(18) + "\n")   # keep the link stable across rebuilds
    token_file.chmod(0o600)
    print(f"meetings: {len(keep)} demo meetings, {n_items} index items")
    print(f"papers: {len(titles)}:", *titles, sep="\n  ")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
