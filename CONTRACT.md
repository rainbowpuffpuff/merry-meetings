# Meetings Live: shared contract (2026-12-01)

Three parts are built at the same time and must agree on what is written here:

1. **The laptop service** (`meetings_live/`, Python): records the laptop mic, takes the phone's audio and photos,
   transcribes live with Parakeet, runs the agent (GLM on AurumLLM), serves the live page, and writes each session as
   a meeting folder that the Meetings app reads.
2. **The Android app** (`android/`): records on the phone (screen may be off), takes photos, sends both to the
   laptop, and shows the live page in a WebView.
3. **The Meetings app** (`../meetings-app/meetings`, GTK): shows live sessions as they grow (transcript, photos, agent
   questions), and finished ones like any other meeting. It can start and stop a session.

Change this file only together with all three parts.

## Network

- The service listens on port **8790**, on `127.0.0.1` and on the laptop's Tailscale IPv4 (`tailscale ip -4`;
  the phone uses `http://your-laptop.your-tailnet.ts.net:8790`). `--host 0.0.0.0` also allows the local Wi-Fi.
- Plain HTTP. Tailscale encrypts the link (WireGuard).
- **Token.** Every request that does not come from 127.0.0.1/::1 needs the token, as `?t=<token>` or the header
  `X-Token: <token>`. The token is in `~/.config/meetings-live/token` (made on first start). Wrong or missing token:
  `401 {"error": "token"}`.
- Errors are JSON: `{"error": "<code>", "detail": "<text>"}` with a 4xx/5xx status.

## Times

- `t` is **seconds since the session started** (float). The laptop's audio sample count defines session time.
- Wall-clock times are **epoch milliseconds** in headers (`X-Start-Ms`, `X-Taken-At`) and **epoch seconds** (float)
  in JSON (`started_at`, `taken_at`, `created_at`).

## HTTP API

All JSON unless marked. `Session`, `Segment`, `Photo`, `Card`, `Ref` are defined below.

| Method, path | Body | Answer |
|---|---|---|
| `GET /api/state` | | `State` |
| `POST /api/session/start` | `{"title"?: str, "kind"?: "lecture"\|"talk"\|"meeting"}` | `{"session": Session}`. If a session is already running, that one (200). |
| `POST /api/session/stop` | | `{"session": Session}` (now `live: false`); post-processing continues in the background |
| `POST /api/session/title` | `{"title": str}` | `{"session": Session}` |
| `POST /api/asr/source` | `{"source": "both"\|"laptop"\|"phone"}` | `State`. Which streams are transcribed live (default `both`: every stream, with speech two microphones heard kept once). All streams are always recorded. |
| `POST /api/audio/{stream}` | as `/api/audio/phone`, for any stream name (`phone2`, ...; `laptop` only while the laptop mic is off) | each stream gets its own WAV and its own live transcriber |
| `POST /api/audio/phone` | **raw PCM**, s16le mono 16 kHz, sent with chunked transfer for as long as the phone records | `{"received_s": float}` when the body ends. Headers: `X-Start-Ms` (epoch ms of the body's first sample, required), `X-Rate: 16000`. The phone sends rolling POSTs of at most ~20 s and re-sends audio the server didn't confirm, so the server writes each body at its `X-Start-Ms` offset, overwrites any overlap, fills gaps with silence, and transcribes only audio it hasn't transcribed yet. `409 {"error": "no-session"}` if no session runs. |
| `POST /api/audio/phone-backup` | **WAV file** (the phone's own full copy) | `{"file": str}`. Header `X-Start-Ms`. Stored as `phone-backup-<n>.wav`; not merged automatically. |
| `POST /api/photo` | **JPEG bytes** (`Content-Type: image/jpeg`), long side ≤ 2560 px | `{"photo": Photo}`. Headers: `X-Taken-At` (epoch ms; default: now), `X-Source: phone\|laptop`. `409 no-session` if no session runs. If auto-explain is on, the agent starts on it. |
| `POST /api/photo/{id}/explain` | | `202 {"photo": Photo}`: the agent (re)explains this photo now (the one-button path). |
| `POST /api/agent/ask` | `{"prompt"?: str, "photo"?: str}` | `202 {}`. No prompt: analyse the recent transcript now. A prompt: answer it in context (an `answer` card). `photo`: explain that photo. |
| `POST /api/agent/auto` | `{"photos"?: bool, "questions"?: bool}` | `State`. Auto-explain photos on arrival; auto-ask questions as the transcript grows. Both default on. |
| `POST /api/segment/{id}/edit` | `{"text": str}` | `{"segment": Segment}` |
| `POST /api/card/{id}` | `{"status": "pinned"\|"dismissed"\|"accepted"\|"new"}` | `{"card": Card}`. `accepted` on a `fix` card applies the fix to its segments. |
| `GET /photos/{session_id}/{file}` | | the JPEG |
| `GET /` | | the live page. `/?view=phone` is the compact layout for the phone WebView. |

### `State`

```json
{"server": {"version": "0.1", "urls": ["http://your-laptop.your-tailnet.ts.net:8790", "http://127.0.0.1:8790"]},
 "session": Session | null,
 "sources": {"laptop": {"live": true, "level": 0.12}, "phone": {"live": false, "level": 0.0, "last_seen": 0}},
 "asr": {"source": "laptop", "ready": true, "lag_s": 1.4},
 "agent": {"backend": "aurum", "reachable": true, "busy": 1, "auto_photos": true, "auto_questions": true,
           "note": ""}}
```

`level` is the recent peak, 0–1. `agent.note` says why the agent waits, e.g. "AurumLLM not reachable: institute Wi-Fi or
VPN needed".

### WebSocket `GET /ws` (server → client, JSON text frames)

- On connect: `{"type": "hello", "state": State, "segments": [Segment], "photos": [Photo], "cards": [Card]}`.
- Then: `{"type": "segment", "segment": Segment}` (new, or changed by an edit), `{"type": "partial", "text": str,
  "start": float}` (speech in progress; `""` clears it), `{"type": "photo", "photo": Photo}`, `{"type": "card",
  "card": Card}`, `{"type": "state", "state": State}` (about twice a second while a session runs).
- The client sends nothing. Reconnect on close; the next `hello` has everything.

## Types

```text
Session = {"id": "2026-12-01-1015", "folder": "/home/q/Downloads/work/meetings/2026-12-01-1015",
           "title": str, "kind": "lecture", "started_at": epoch s, "elapsed": s, "live": bool}
Segment = {"id": "s0001", "start": t, "end": t, "text": str,      # current text (edited if edited)
           "orig": str,                                          # what Parakeet heard
           "edited": bool, "source": "laptop"|"phone"|...,      # which microphone stream
           "lang": "cs"|"en", "en": str, "en_by": "glm"|"local"|"",   # English translation of a Czech line
           "conf": float|null,                                   # mean token log-probability (higher = clearer)
           "hidden": bool, "dup_of": str|null}                   # the same speech heard better by another stream
Photo   = {"id": "p001", "file": "photos/p001-101512.jpg", "url": "/photos/<session_id>/p001-101512.jpg",
           "t": t, "taken_at": epoch s, "source": "phone"|"laptop",
           "status": "new"|"reading"|"explaining"|"done"|"error",
           "slide_text": str,      # what is on the slide, read by the vision model
           "explanation": str,     # what it shows and how it fits the talk and our work (markdown)
           "questions": [str], "clarify": [str], "refs": [Ref], "error": str}
Card    = {"id": "c0001", "kind": "question"|"clarify"|"fix"|"topic"|"answer",
           "t": t,                 # the moment it is about
           "title": str,           # the question; the topic; "from → to" for a fix; the asked prompt for an answer
           "detail": str,          # why it is worth asking / the explanation / the answer (markdown)
           "refs": [Ref], "segment_ids": [str], "fix": {"from": str, "to": str} | null,
           "photo_id": str | null, "status": "new"|"pinned"|"dismissed"|"accepted", "created_at": epoch s}
Ref     = {"kind": "paper"|"meeting"|"slide", "label": str,   # "Palivec 2022, p. 62" / "Talk with Eduardo, 19 Nov, 3:02"
           "text": str,            # short excerpt
           "meeting": str | null, "t": t | null, "doi": str | null}
```

Kinds: **question** = a deep, topic-relevant question (shows understanding); **clarify** = asks for a missing detail
(a number, a method, a definition); **fix** = a probably misheard word or term in the transcript; **topic** = the
current topic, when it changes; **answer** = the agent's answer to the user's own prompt.

## The session folder (what the Meetings app reads)

`~/Downloads/work/meetings/<YYYY-MM-DD-HHMM>/` (suffix `-2`, `-3` if taken), written while the session runs:

| File | What |
|---|---|
| `meeting.json` | `{"title", "start": "YYYY-MM-DDTHH:MM:SS", "live": true\|false, "source": "meetings-live", "kind", "audio": "laptop.wav"}`. `live` turns false at stop; `audio` becomes `laptop.m4a` once encoded. |
| `laptop.wav` | 16 kHz mono s16 WAV, growing; its header is rewritten every ~2 s so the part so far plays. After stop: encoded to `laptop.m4a`, and the WAV is moved to `work/audio16k.wav` for the speaker pass. |
| `phone.wav`, `<stream>.wav` | each other stream's audio, aligned to session time (silence before it started and in gaps). After stop: `<stream>.m4a`. With two or more streams they are aligned (cross-correlation) and mixed into `mix.m4a`, a "best microphone" track that becomes `meeting.json`'s `audio` and the speaker pass's input (`work/streams.json` says how). |
| `transcript_parakeet.json` | `{"model": dir, "segments": [{"id", "start", "end", "text", "tokens", "times", "logp", "source"}]}`, machine text only, never edited (same shape as `transcribe_parakeet.py` writes, plus `id` and `source`). |
| `live/segments.json` | `[Segment]`, with edits. |
| `live/photos.json` | `[Photo]`; images in `photos/`. |
| `live/cards.json` | `[Card]`. |
| `live/changed` | an empty file touched after every change: watch its mtime. |
| after stop | `notes/summary.md` (the agent's summary with its questions), then the speaker pass writes `speakers/speakers.json` and `speakers/clean.json` (speaker turns with the live edits applied) and the usual `work/` files. |

All JSON files are replaced atomically (write a temp file in the same folder, then rename).

### How the Meetings app maps it

- A folder is a live-capture session when `meeting.json` has `"source": "meetings-live"`.
- **Transcript.** Until `speakers/speakers.json` exists: turns from `live/segments.json` (`text`, one voice
  "Speech"); the machine layer from `orig` when any segment is edited (toggle "Edited" / "Machine"). After the speaker
  pass: the existing machine-pass loader (`speakers/speakers.json` + `speakers/clean.json`).
- **Cards → tasks and topics.** `question` and `clarify` cards that are not dismissed become tasks of kind `open`
  (the Questions filter), owner "Agent", `t` from the card, detail = `detail` plus the refs' labels, source
  `"agent"`; uid `<meeting id>#<card id>`. `topic` cards become topics. `fix` and `answer` cards are not tasks.
- **Photos** sit in the transcript at their `t` (thumbnail, then the explanation), with a mark on the timeline.
- **Live.** While `meeting.json` says `"live": true`, the app re-reads the folder when `live/changed` changes (check
  every ~2 s), adds new lines without losing the scroll position, and shows a "Live" badge. New session folders
  appear in the list without F5.
- **Start/stop.** The app starts a session with `POST http://127.0.0.1:8790/api/session/start` (no token from
  localhost), starting the service first if it isn't running (`systemctl --user start meetings-live`, else
  `meetings-live serve` in the background), and stops it with `/api/session/stop`.

## Android app

- Package `dev.local.meetingslive`, label **Meetings Live**, min SDK 26, target 36. Built with plain SDK tools, no
  Gradle (`android/build.sh`, like Call Copilot's), signed with the debug keystore.
- **Pairing.** `android/install.sh` (wrapped by `meetings-live phone`) installs with `adb install -r` and starts the
  app with `--es url <base url> --es token <token>`; the app keeps both. A settings screen lets you type them.
- **Screen.** A WebView with `<url>/?view=phone&t=<token>`, and a native bar: **Record/Stop**, **Photo**,
  **Explain** (the latest photo). Record starts a session first if none runs (`POST /api/session/start`).
- **Recording.** A foreground service (type `microphone`) records 16 kHz mono PCM with `AudioRecord`, streams it
  with `POST /api/audio/phone` (chunked; reconnects with a new `X-Start-Ms` after a drop), and keeps a full local WAV
  copy in the app's files. After stop it offers to send the copy (`/api/audio/phone-backup`). It keeps recording with
  the screen off.
- **Photos.** `ACTION_IMAGE_CAPTURE` into `Pictures/MeetingsLive` (MediaStore), scaled to ≤ 2560 px, JPEG quality
  ~88, sent with `POST /api/photo` (`X-Taken-At` = when the shutter returned). Photos that fail to send are queued
  and retried.
