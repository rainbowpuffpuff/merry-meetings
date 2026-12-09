# Merry Meetings (Meetings Live)

## ▶ [Live demo: browse example sessions](https://meetings-live-direct.onbetterstack.com/)

Deployed on Better Stack Cloud. Open it to scroll through example meetings: transcripts, suggested answers, slide
explanations and tasks. The people and data in them are invented.

A live companion for lectures, meetings and one-on-one explanations at the whiteboard. It listens with you
(laptop and phone), transcribes as people speak, and knows your context: your papers, your earlier meetings and
the files you give it before you start. While you listen it:

- **suggests your answer** when someone asks you something, about 1 s after the question;
- **prepares questions worth asking**, at three speeds: questions prepared before the session fire the moment the
  talk reaches them, quick ones arrive in about 3 s, and deeper ones about every 90 s;
- **explains a slide you photograph** with the phone, in the context of your own work, and adds questions about it;
- **recognises voices**: tag a speaker once ("this is Eduardo") and it knows them in later sessions; it ignores
  background chatter and translates nearby Czech;
- **fixes misheard terms** using a dictionary built from your papers and meetings: a fast model checks suspect
  words against it, fixes the sure ones and asks about the rest.

## The pitch

![Problem: don't know the topic, don't remember what I built, can't share private research. Solution: explains it in about 1 second, remembers it for me, runs local first. Merry Meetings.](docs/pitch.png)

The slide itself: [docs/pitch.html](docs/pitch.html) (open it in a browser; → reveals each row, then the wordmark knits itself).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img alt="Merry Meetings architecture: inputs (laptop mic, phone, files) → hear and prep on the laptop → dictionary and context search → the agent on GLM 5.3 (instant, fast, deep, ask and slide photos) → the live page and the session after stop; the stage demo and the Better Stack deployment below" src="docs/architecture-light.png">
</picture>

The clickable version, with what each part does, where it runs and what was measured:
[docs/architecture.html](docs/architecture.html) (download it and open it in a browser).

## Before a session: prep

Write one line about what's coming ("1:1 with my supervisor, he'll explain ECC charge scaling at the board"), or add
files (PDF, Word, PowerPoint, images). In about 30 s you get a brief:
- what kind of session it is (talk, meeting, explanation, conversation);
- what to expect and keep in mind;
- the threads from earlier meetings;
- opening questions;
- the terms to listen for.

The sidebar has your earlier meetings, **Explore** (a term cloud and search over everything you've indexed) and
**Context** (files and your own dictionary words).

## Run it

```bash
./install.sh            # venv, the `meetings-live` command, a systemd user service, the app entry
meetings-live doctor    # checks models, microphone, the model service, indexes, Tailscale, the service
meetings-live url       # the phone link with its token, and a QR code
meetings-live phone     # build the Android app and install it (adb over USB or Tailscale)
```

- **Access:** the service listens on port 8790. It answers this laptop without a token, and the tailnet with the
  token in `~/.config/meetings-live/token`.
- **Model services:** these are OpenAI-style endpoints listed in a profile (`~/.config/meetings-live/profiles/*.json`).
  The default setup uses GLM 5.3 on MetaCentrum (e-INFRA CZ) through a local key-holding proxy.
- **What leaves the laptop:** only the transcript, photos and short excerpts of your context go to that service.

## The stage demo (and the Better Stack deployment)

`stage/pack.json` holds a scripted 1-minute demo:
1. A voice asks you a question, and the suggested answer appears.
2. You answer and press → .
3. She shows a slide, which goes full screen.
4. You photograph it with the phone, and the app explains it in context with questions to ask.

Every step falls back to prepared content if the live model is slow, so it can't fail on stage. Run it with
`?demo=1` on the page.

`deploy/` runs the same app on a Better Stack Cloud server, with Docker, Caddy for HTTPS and Tailscale:
- The server has no microphone and no speech model, and every request needs the token.
- It reaches the model through `meetings_live/relay.py` on the laptop. The relay accepts only the server's tailnet
  address with a shared secret, so the API key never leaves the laptop.
- See `BETTERSTACK.md`, `deploy/push.sh` and `deploy/build_data.py`. The data builder ships only invented demo
  meetings and the few papers the demo cites.

## Files

| | |
|---|---|
| `meetings_live/server.py` | HTTP + WebSocket service, sessions, prep, the stage demo |
| `meetings_live/agent.py`, `llm.py` | The agent tiers (instant, fast, deep), replies, slide explanations, streaming |
| `meetings_live/asr.py`, `audio.py` | VAD + Parakeet, the laptop microphone |
| `meetings_live/speakers.py` | Speaker tracking and the voice bank (tag once, known later) |
| `meetings_live/prep.py` | Files to text, the pre-session brief |
| `meetings_live/lexicon.py` | The dictionary and the misheard-term fixer |
| `meetings_live/context.py` | Search over papers, meetings and session files |
| `meetings_live/translate.py` | Czech → English for nearby speech |
| `meetings_live/static/index.html` | The live page (laptop and phone) |
| `CONTRACT.md` | The API and the session-folder layout shared with the Android app and Meetings |
| `android/` | The phone app (no Gradle) |
| `pipeline/` | The speaker pass after a session |
| `demo/` | Generator for the invented demo meetings |
| `stage/` | The stage demo pack, slides and voice-clip recorder |
| `deploy/` | Better Stack deployment, the relay unit, the data builder |
