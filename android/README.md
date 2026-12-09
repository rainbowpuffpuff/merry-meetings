# Meetings Live for Android

The phone side of Meetings Live (see `../CONTRACT.md`). It records the room with the phone's microphone, sends the
audio to the laptop as it records, takes photos (slides on a projector) and sends them too, and shows the laptop's
live page: the transcript and the agent's questions.

## Install and pair

Plug the phone in with USB debugging on (Settings → About phone → tap Build number 7 times; then System → Developer
options → USB debugging), then on the laptop:

```bash
meetings-live phone          # or: android/install.sh
```

It builds the app if needed, installs it, and starts it with the laptop's Tailscale address and token
(`~/.config/meetings-live/token`). After that the cable isn't needed: the phone reaches the laptop over Tailscale,
from any network. Install Tailscale on the phone and keep it on.

Build only: `android/build.sh` → `android/build/meetings-live.apk` (plain SDK tools, no Gradle; Android 8+).

## The screen

- **Record / Stop.** Record starts a session on the laptop if none is running, then records. It keeps recording with
  the screen off (a notification shows it, with its own Stop). After Stop, if the laptop missed part of the audio,
  it offers to send the phone's full copy, then asks whether to end the session on the laptop too.
- **Photo.** Opens the camera. The photo is kept in `Pictures/MeetingsLive`, scaled to 2560 px and sent to the
  laptop with the time you took it. If the laptop is away, it waits and is sent later ("1 photo waiting").
- **Explain.** Asks the agent to explain the latest photo. Before any photo, or with a long press: asks the agent
  about the last minutes of the transcript.
- The strip above the buttons: a red dot and the elapsed time while recording, the input level, and what the laptop
  says ("Laptop not reachable", "no session", the session's title). Long-press it to reload the page. The gear opens
  Settings: the address and token, a connection test, and "Send last recording".

The live page can call the same actions: `MeetingsLiveApp.takePhoto()`, `.explain()`, `.toggleRecord()`,
`.isRecording()`.

## Permissions

Microphone (asked at the first Record), notifications (Android 13+, for the recording notification; optional).
No camera permission: the system camera app takes the photo.

## Where things are

- The phone's own copy of each recording: `Android/data/dev.local.meetingslive/files/recordings/phone-<time>.wav`
  (`adb pull /sdcard/Android/data/dev.local.meetingslive/files/recordings/`).
- Photos: the gallery, album MeetingsLive.

## How the audio gets there

16 kHz mono PCM in `POST /api/audio/phone` bodies of at most 20 s each. Each body says where it starts
(`X-Start-Ms`); the laptop's answer (`received_s`) confirms what arrived, and anything it didn't get is sent again.
A hung connection is cut after 8 s. If the laptop is away for more than 90 s, the oldest audio is dropped from the
stream (not from the phone's copy).

## Troubleshooting

- **"Laptop not reachable".** Is `meetings-live` running on the laptop (`systemctl --user status meetings-live`)?
  Tailscale on, on both? Settings → Test shows which address answers.
- **"Wrong token".** Run `meetings-live phone` again, or copy `~/.config/meetings-live/token` into Settings.
- **Recording stops when the screen is off.** Settings → Apps → Meetings Live → Battery → Unrestricted.
- **No camera app found.** Install or enable one; any app that answers the standard "take a picture" request works.

## Tests

- `test/run_tests.sh`: the Android-free core (API client, the audio stream with drops, stalls and confirmations,
  the photo outbox, the WAV writer) on the JDK against `test/stub_server.py`. 55 checks.
- `test/emulator_smoke.sh [AVD]`: installs the APK on an emulator (default `Pixel_8_Pro`, read-only, headless) and
  goes through pairing, recording with the screen off, stop, a photo, Explain and Settings against the stub.
