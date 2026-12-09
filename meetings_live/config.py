"""Paths, models and settings. Everything can be overridden with environment variables or settings.json."""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

HOME = Path.home()
PROJECT = Path(__file__).resolve().parents[1]

CONFIG_DIR = Path(os.environ.get("MEETINGS_LIVE_CONFIG") or HOME / ".config" / "meetings-live")
TOKEN_FILE = CONFIG_DIR / "token"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
LOG_DIR = HOME / ".local" / "share" / "meetings-live"


def _raw_settings() -> dict:
    try:
        v = json.loads(SETTINGS_FILE.read_text())
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


# A profile (CONFIG_DIR/profiles/<name>.json, chosen by MEETINGS_LIVE_PROFILE or "profile" in settings.json) says
# where the sessions go, which context the agent searches, which model services it uses, its persona, and setting
# defaults. Environment variables still win over the profile.
PROFILE_NAME = os.environ.get("MEETINGS_LIVE_PROFILE") or _raw_settings().get("profile") or ""
PROFILE: dict = {}
if PROFILE_NAME:
    try:
        PROFILE = json.loads((CONFIG_DIR / "profiles" / f"{PROFILE_NAME}.json").read_text())
    except (OSError, ValueError) as _exc:
        print(f"meetings-live: profile {PROFILE_NAME!r} not readable ({_exc}); using the defaults")


def _path(env: str, key: str, default) -> Path:
    return Path(os.environ.get(env) or PROFILE.get(key) or default).expanduser()


MEETINGS_DIR = _path("MEETINGS_DIR", "meetings_dir", HOME / "Downloads" / "work" / "meetings")

PORT = int(os.environ.get("MEETINGS_LIVE_PORT") or 8790)
# On a public server (behind a reverse proxy) every request needs the token, even from localhost: the proxy is local.
PUBLIC = os.environ.get("MEETINGS_LIVE_PUBLIC", "") not in ("", "0", "false")
RATE = 16000

# speech
_V3 = Path("/home/q/whisper.cpp/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")   # Czech, English and 23 more
_V2 = Path("/home/q/whisper.cpp/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")   # English only
PARAKEET_DIR = Path(os.environ.get("MEETINGS_LIVE_PARAKEET") or (_V3 if (_V3 / "tokens.txt").exists() else _V2))
VAD_MODEL = Path(os.environ.get("MEETINGS_LIVE_VAD") or PROJECT / "models" / "silero_vad.onnx")
ASR_THREADS = int(os.environ.get("MEETINGS_LIVE_ASR_THREADS") or 4)

# the agent: OpenAI-style model services, tried in this order; the first that answers is used. Each has a "deep"
# model (questions, belief, plan, summary) and a "fast" one that also reads images (slides, translation).
# The MetaCentrum and Aurum proxies on this laptop hold the keys.
PROVIDERS = PROFILE.get("providers") or [
    {"name": "MetaCentrum", "url": "http://127.0.0.1:18790/v1", "deep": "glm", "fast": "glm-5.3-flash",
     "concurrency": 4},
    {"name": "Aurum", "url": "http://127.0.0.1:18780/v1", "deep": "vllm/glm-5.3-nvfp4",
     "fast": "vllm/glm-5.3-flash-nvfp4", "concurrency": 3},
]
PERSONA = PROFILE.get("persona") or ""   # empty: the agent's generic persona

# local context the agent searches
MEETINGS_INDEX = _path("MEETINGS_LIVE_MEETINGS_INDEX", "meetings_index", HOME / ".local" / "share" / "meetings" / "index")
MEETINGS_CONTEXT_DIR = _path("MEETINGS_LIVE_MEETINGS_CONTEXT", "meetings_context_dir", MEETINGS_DIR)  # their folders
MACRAE_INDEX = _path("MEETINGS_LIVE_PAPERS_INDEX", "papers_index",
                     HOME / "Downloads" / "software_i_built" / "local-macrae" / "index")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# voices of people the user has named (speakers.VoiceBank: voices.json + voices.npz, the Meetings app's format)
VOICEBANK_DIR = _path("MEETINGS_LIVE_VOICEBANK", "voicebank_dir",
                      LOG_DIR / "profiles" / (PROFILE_NAME or "default") / "voices")
SPEAKER_MODEL = _path("MEETINGS_LIVE_SPEAKER_MODEL", "speaker_model",
                      HOME / ".cache" / "call-copilot" / "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx")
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
    "fast_questions": True,     # a quick question (GLM 5.3 Flash, ~2-3 s) after about fast_every_s of new speech
    "fast_every_s": 18,
    "deep_every_s": 90,         # the deeper round (notes, topic, fixes, better questions) after this much speech
    "fast_think": 300,          # thinking budget of the quick calls (tokens); at effort low it is barely used
    "auto_replies": True,       # someone asks you: a suggested answer within ~2 s
    "refine_replies": True,     # then a slower check (~10 s) that may rewrite it
    "instant_min": 0.76,        # prepared questions: cosine of the newest line to the question's cue
    "instant_margin": 0.10,
    "my_name": "",              # your name as speakers are tagged ("Me" works too), so replies go to others' questions
    "digest_model": "deep",     # questions each round: "deep" or "fast" model
    "digest_effort": "low",     # how long it thinks: low (GLM 5.3 on MetaCentrum: ~16 s a round), medium (~2-3 min)
    "photo_effort": "low",      # same for explaining a slide photo
    "sync_host": "pc",          # copy finished sessions to this ssh host (same path); "" = off
    "translate": True,          # translate Czech lines to English
    "translator": "auto",       # auto = the fast model when a service answers, else the local model; or "local" / "glm"
    "voicebank": True,          # name speakers from the voice bank after the meeting
    "live_speakers": True,      # tell speakers apart live and name the ones the user tagged before
    "term_fixes": True,         # check suspect words against the dictionary with the fast model
    "term_fix_auto": 0.85,      # apply a fix at once at this confidence; below it, a card to accept
}


def token() -> str:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not TOKEN_FILE.exists() or not TOKEN_FILE.read_text().strip():
        TOKEN_FILE.write_text(secrets.token_urlsafe(18) + "\n")
        TOKEN_FILE.chmod(0o600)
    return TOKEN_FILE.read_text().strip()


def settings() -> dict:
    """Defaults, then the profile's "settings", then what the user changed (settings.json)."""
    out = dict(DEFAULTS)
    out.update(PROFILE.get("settings") or {})
    out.update(_raw_settings())
    return out


def save_settings(values: dict) -> None:
    """Stores only what the user changed, so profile defaults still apply to everything else."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    cur = _raw_settings()
    cur.update(values)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=1))
    os.replace(tmp, SETTINGS_FILE)
