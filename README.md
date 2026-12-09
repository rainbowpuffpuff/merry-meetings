# Meetings Live

Record a lecture, talk or meeting on the laptop and the phone at the same time. It is transcribed live with Parakeet,
and an agent listens along. It asks deep and clarifying questions, spots misheard words, and explains every slide you
photograph with the phone, using your own context: the group's papers (local-macrae's index) and your earlier meetings.
When you stop, the session is a meeting in the Meetings app. No recorder app, no download, no asking an agent to
transcribe.

```
phone (app): mic ─┐  photos ─┐                                       laptop browser / phone WebView: live page
laptop mic ───────┼─► Silero VAD ─► Parakeet v2 ─► transcript ─┬─► agent (GLM 5.3 on AurumLLM) ─► questions, fixes,
                  │                                            │    + search: papers, meetings      slide explanations
                  └──────────── laptop.wav / phone.wav         └─► ~/Downloads/work/meetings/<date-time>/  ─► Meetings app
                                                                    after stop: speakers, voice-bank names, summary
```

## Use

- **Start:** the phone app's **Record**, the **Start** button on the live page (`http://127.0.0.1:8790/`, or the
  "Meetings Live" app), the record button in Meetings, or `meetings-live start --title "…"`.
- **During the session:**
  - Click any transcript line to correct it. Enter saves.
  - Photos from the phone appear in the transcript at their moment and under **Slides**, with the agent's reading of
    the slide, an explanation in context and questions. **Explain** asks again. On the laptop you can drop or paste
    an image.
  - Questions arrive about every 75 s of speech; **Analyse now** asks for a round at once. Type a question in the box
    to get an answer from the talk, the slides and your context.
  - **Fixes:** probably misheard words. **Apply** corrects the line.
  - The header chooses which microphone the live transcript uses; both are always recorded.
- **Stop:** the session gets `laptop.m4a` / `phone.m4a`, then the speaker pass (diarization, voice-bank names, your
  edits carried over), `notes/summary.md` and a denoised copy. Then it is copied to the PC (setting `sync_host`).

The agent sends the transcript, the photos and short excerpts of your papers and meetings to AurumLLM (institute), which
needs the institute Wi-Fi or the VPN. Without it, recording and transcription still work and the agent says it is
offline. Nothing else leaves the laptop.

## Install

```bash
./install.sh            # venv, `meetings-live` command, systemd user service (idle until a session), app entry
meetings-live doctor    # checks models, microphone, AurumLLM, indexes, Tailscale, the service
meetings-live url       # phone links with the token, and a QR code
meetings-live phone     # build the Android app and install it (adb over USB or Tailscale)
```

The service listens on port 8790 and answers only this laptop (no token) and the tailnet (with the token in
`~/.config/meetings-live/token`). `--lan` also allows the local network.

Settings (`~/.config/meetings-live/settings.json`): `auto_questions`, `auto_photos`, `question_every_s`, `asr_source`,
`laptop_mic`, `partials`, `postprocess`, `sync_host`, and `photo_model` (`fast` or `deep`).

## Files

| | |
|---|---|
| `CONTRACT.md` | The API and the session-folder layout that the service, the Android app and Meetings share |
| `meetings_live/` | `server.py` (HTTP, WebSocket), `asr.py` (VAD + Parakeet), `audio.py` (laptop mic), `session.py` (the meeting folder), `agent.py` + `llm.py` (GLM on AurumLLM), `context.py` (search over papers and meetings), `postprocess.py` (speaker pass, PC copy), `static/index.html` (the live page) |
| `pipeline/` | The speaker-pass scripts the other meetings used (`merge.py` patched to use the session's own audio) |
| `android/` | The phone app (no Gradle) |
| `notes/` | Tests: `test_agent.py`, `test_e2e.py` (a replayed recording as the phone), `shot_live.py` (screenshots) |

Costs: live transcription is about 1 % of the CPU; the speaker pass after a session runs at `nice 19` with at most 6
threads.
