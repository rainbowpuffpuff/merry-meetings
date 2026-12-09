"""Paths, models and settings. Everything can be overridden with environment variables or settings.json."""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

HOME = Path.home()
PROJECT = Path(__file__).resolve().parents[1]

MEETINGS_DIR = Path(os.environ.get("MEETINGS_DIR") or HOME / "Downloads" / "work" / "meetings").expanduser()
CONFIG_DIR = Path(os.environ.get("MEETINGS_LIVE_CONFIG") or HOME / ".config" / "meetings-live")
TOKEN_FILE = CONFIG_DIR / "token"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
LOG_DIR = HOME / ".local" / "share" / "meetings-live"

PORT = int(os.environ.get("MEETINGS_LIVE_PORT") or 8790)
RATE = 16000

# speech
_V3 = Path("/home/q/whisper.cpp/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")   # Czech, English and 23 more
_V2 = Path("/home/q/whisper.cpp/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")   # English only
PARAKEET_DIR = Path(os.environ.get("MEETINGS_LIVE_PARAKEET") or (_V3 if (_V3 / "tokens.txt").exists() else _V2))
VAD_MODEL = Path(os.environ.get("MEETINGS_LIVE_VAD") or PROJECT / "models" / "silero_vad.onnx")
ASR_THREADS = int(os.environ.get("MEETINGS_LIVE_ASR_THREADS") or 4)

# the agent (OpenAI-style API of AurumLLM through the local proxy, which adds the key)
LLM_URL = os.environ.get("MEETINGS_LIVE_LLM_URL") or "http://127.0.0.1:18780/v1"
MODEL_DEEP = os.environ.get("MEETINGS_LIVE_MODEL_DEEP") or "vllm/glm-5.3-nvfp4"            # text only, strongest
MODEL_FAST = os.environ.get("MEETINGS_LIVE_MODEL_FAST") or "vllm/glm-5.3-flash-nvfp4"      # fast, reads images
LLM_CONCURRENCY = 3   # AurumLLM is shared: keep to about 4 requests at once

# local context the agent searches
MEETINGS_INDEX = HOME / ".local" / "share" / "meetings" / "index"
MACRAE_INDEX = HOME / "Downloads" / "software_i_built" / "local-macrae" / "index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_CACHE = HOME / ".local" / "share" / "meetings" / "models"

# the speaker pass after a session (the same scripts the meetings were processed with)
PIPELINE_DIR = PROJECT / "pipeline"
PIPELINE_PY = Path(os.environ.get("MEETINGS_LIVE_PIPELINE_PY") or "/home/q/whisper.cpp/.parakeet-venv/bin/python")
MEETINGS_APP_DIR = HOME / "Downloads" / "software_i_built" / "meetings-app"
POST_THREADS = 6

DEFAULTS = {
    "auto_photos": True,        # explain a photo as soon as it arrives
    "auto_questions": True,     # ask questions as the transcript grows
    "asr_source": "both",       # which streams are transcribed live: both (every stream), laptop or phone
    "laptop_mic": True,         # record the laptop's microphone
    "partials": True,           # show speech in progress
    "postprocess": True,        # speaker pass after stop
    "question_every_s": 75,     # about this much new speech between two rounds of questions
    "sync_host": "pc",          # copy finished sessions to this ssh host (same path); "" = off
    "translate": True,          # translate Czech lines to English
    "translator": "auto",       # auto = GLM on AurumLLM when reachable, else the local model; or "local" / "glm"
}


def token() -> str:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not TOKEN_FILE.exists() or not TOKEN_FILE.read_text().strip():
        TOKEN_FILE.write_text(secrets.token_urlsafe(18) + "\n")
        TOKEN_FILE.chmod(0o600)
    return TOKEN_FILE.read_text().strip()


def settings() -> dict:
    out = dict(DEFAULTS)
    try:
        out.update(json.loads(SETTINGS_FILE.read_text()))
    except (OSError, ValueError):
        pass
    return out


def save_settings(values: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    cur = settings()
    cur.update(values)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: cur[k] for k in cur}, indent=1))
    os.replace(tmp, SETTINGS_FILE)
