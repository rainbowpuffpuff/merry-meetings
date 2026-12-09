#!/usr/bin/env bash
# Installs Meetings Live on the phone over USB and pairs it with this laptop (Tailscale address + token).
# Needs the phone plugged in with USB debugging on (Settings → System → Developer options), and adb.
# `meetings-live phone` runs this.
set -euo pipefail
cd "$(dirname "$0")"
APK=build/meetings-live.apk

# Build if there is no APK yet or the sources changed since.
if [[ ! -f "$APK" ]] || [[ -n "$(find src res AndroidManifest.xml build.sh -type f -newer "$APK" 2>/dev/null | head -1)" ]]; then
  ./build.sh
fi

# The token the laptop service checks (made here only if the service hasn't made one yet).
TOKEN_FILE="$HOME/.config/meetings-live/token"
if [[ ! -s "$TOKEN_FILE" ]]; then
  mkdir -p "$(dirname "$TOKEN_FILE")"
  (umask 077; python3 -c "import secrets;print(secrets.token_urlsafe(18))" > "$TOKEN_FILE")
fi
TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE")

# The laptop's Tailscale name (and its IP as a second address).
DNS=$(tailscale status --self --json 2>/dev/null \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))" 2>/dev/null || true)
IP=$(tailscale ip -4 2>/dev/null | head -1 || true)
if [[ -n "$DNS" ]]; then
  URL="http://$DNS:8790"
elif [[ -n "$IP" ]]; then
  URL="http://$IP:8790"
else
  echo "Tailscale isn't up on this laptop; pairing for USB only (http://127.0.0.1:8790)." >&2
  URL="http://127.0.0.1:8790"
fi
ALT=""
[[ -n "$IP" && "$URL" != "http://$IP:8790" ]] && ALT="http://$IP:8790"

if [[ "$(adb get-state 2>/dev/null || true)" != "device" ]]; then
  echo "No phone found. Plug it in with USB debugging on and accept the prompt on the phone." >&2
  echo "(With more than one device, pick one: ANDROID_SERIAL=<serial> $0)" >&2
  adb devices >&2
  exit 1
fi

adb install -r "$APK"
# Over the cable the phone's 127.0.0.1:8790 reaches the laptop too (the app tries it last).
adb reverse tcp:8790 tcp:8790 >/dev/null 2>&1 || true
args=(--es url "$URL" --es token "$TOKEN")
[[ -n "$ALT" ]] && args+=(--es alt "$ALT")
adb shell am start -n dev.local.meetingslive/.MainActivity "${args[@]}" >/dev/null
echo "Installed and paired with $URL${ALT:+ (also $ALT)}. Token: $TOKEN_FILE"
