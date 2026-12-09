"""Record the demo's spoken lines with ElevenLabs, so the stage hears a real voice instead of the browser's.

  .venv/bin/python stage/make_voices.py [--voice NAME_OR_ID] [--list]

For each line of stage/pack.json that the page speaks (not "silent"), this asks ElevenLabs for an mp3 and writes it
as stage/line-N.mp3, then puts "audio" and the measured "dur" into the line and re-times the script ("at") so each
line follows the previous one with the same pause as before. Only the lines' text goes to ElevenLabs.
The key is read from $ELEVENLABS_API_KEY or .betterstack/elevenlabs-key (never printed). Lines that already have a
clip for the same text and voice are kept (delete the mp3 to redo one)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib import error, request

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "stage"
PACK = STAGE / "pack.json"
KEY_FILE = ROOT / ".betterstack" / "elevenlabs-key"
API = "https://api.elevenlabs.io/v1"
DEFAULT_VOICES = {"female": "Sarah", "male": "George"}    # premade voices every account has
FALLBACK_IDS = {"Sarah": "EXAVITQu4vr4xnSDxMaL", "George": "JBFqnCBsd6RMkjVDRZzb"}
MODEL = "eleven_v4"   # as the film (Video Studio default)


ENV_FILE = Path.home() / ".config" / "elevenlabs" / "api.env"   # an env file with ELEVENLABS_API_KEY=...


def key() -> str:
    k = os.environ.get("ELEVENLABS_API_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    if not k and ENV_FILE.exists():   # "ELEVENLABS_API_KEY=..." or the bare key
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                k = line.split("=", 1)[1].strip().strip('"\'') if "=" in line else line
                break
    if not k:
        sys.exit(f"no ElevenLabs key: set ELEVENLABS_API_KEY or save it in {KEY_FILE}")
    return k


def call(path: str, body: dict | None = None) -> bytes:
    req = request.Request(API + path, data=json.dumps(body).encode() if body is not None else None,
                          headers={"xi-api-key": key(), "Content-Type": "application/json",
                                   "Accept": "audio/mpeg" if body is not None else "application/json"},
                          method="POST" if body is not None else "GET")
    try:
        with request.urlopen(req, timeout=120) as r:
            return r.read()
    except error.HTTPError as exc:
        sys.exit(f"ElevenLabs {path.split('?')[0]}: HTTP {exc.code} {exc.read().decode()[:300]}")


def voices() -> dict:
    data = json.loads(call("/voices"))
    return {v["name"]: v["voice_id"] for v in data.get("voices", [])}


def duration(f: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                         capture_output=True, text=True, check=True).stdout
    return round(float(out.strip()), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", help="a voice name or id for every spoken line (default: Sarah for female, George for male)")
    ap.add_argument("--list", action="store_true", help="list the account's voices")
    a = ap.parse_args()
    have = voices()
    if a.list:
        print("\n".join(sorted(have)))
        return 0
    pk = json.loads(PACK.read_text())
    script = pk["script"]
    # the pauses between lines as the pack has them now, kept after re-timing
    gaps = [0.0] + [max(0.3, float(script[i]["at"]) - float(script[i - 1]["at"])
                        - float(script[i - 1].get("dur") or 0)) if script[i - 1].get("dur") else 0.4
                    for i in range(1, len(script))]
    for i, ln in enumerate(script):
        if ln.get("silent"):
            continue
        name = a.voice or DEFAULT_VOICES.get(str(ln.get("voice") or "female"), "Sarah")
        vid = (have.get(name) or next((v for n, v in have.items() if n.split(" - ")[0].strip() == name), None)
               or FALLBACK_IDS.get(name) or name)   # "Matilda" matches "Matilda - Knowledgable, Professional"
        tag = hashlib.sha1(f"{vid}|{MODEL}|{ln['text']}".encode()).hexdigest()[:10]
        f = STAGE / f"line-{i + 1}.mp3"
        if not (f.exists() and ln.get("audio_tag") == tag):
            print(f"line {i + 1} ({ln['speaker']}, {name}): recording")
            f.write_bytes(call(f"/text-to-speech/{vid}?output_format=mp3_44100_128",
                               {"text": ln["text"], "model_id": MODEL,
                                "voice_settings": {"stability": 0.5, "similarity_boost": 0.8}}))
        ln["audio"], ln["audio_tag"], ln["dur"] = f.name, tag, duration(f)
    at = 0.0
    for i, ln in enumerate(script):   # re-time: each line after the previous one, same pauses as before
        if i:
            prev = script[i - 1]
            at = float(prev["at"]) + float(prev.get("dur") or 1.0) + gaps[i]
        ln["at"] = round(at, 2)
    PACK.write_text(json.dumps(pk, indent=1, ensure_ascii=False) + "\n")
    for i, ln in enumerate(script):
        print(f"  {i + 1}. {ln['speaker']:6s} at {ln['at']:5.1f} s, {ln.get('dur', '?')} s"
              f"{'  (waits for →)' if ln.get('cue') else ''}{'  ' + ln['audio'] if ln.get('audio') else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
