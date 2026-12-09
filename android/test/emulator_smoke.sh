#!/usr/bin/env bash
# Smoke test of the APK on an Android emulator (no phone needed), against test/stub_server.py:
# pair, record (also with the screen off), stop, take a photo with the emulator's camera, Explain, and look for crashes.
# Uses the Pixel_8_Pro AVD read-only (quick-boot snapshot, nothing saved back), niced, headless; temp files in test/build/emu.
# Usage: test/emulator_smoke.sh [AVD]    Screenshots: test/build/emu/*.png
set -uo pipefail
cd "$(dirname "$0")"
AVD="${1:-Pixel_8_Pro}"
SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
PORT=18798
TOKEN=emu-token
OUT=build/emu
APK=../build/meetings-live.apk
mkdir -p "$OUT/tmp"
export TMPDIR="$PWD/$OUT/tmp" ANDROID_TMP="$PWD/$OUT/tmp"
[[ -f "$APK" ]] || ../build.sh

python3 stub_server.py --port "$PORT" --token "$TOKEN" --out "$OUT/stub" > "$OUT/stub.log" 2>&1 &
STUB=$!
# Read-only: nothing is saved back to the AVD. Cold boot, software GPU, no Vulkan and no audio backend: the
# headless emulator crashed at start with the defaults here. EMU_FLAGS overrides the GPU/boot flags.
EMU_FLAGS="${EMU_FLAGS:--no-snapshot -gpu swiftshader_indirect -feature -Vulkan -no-audio -cores 4}"
nice -n 10 "$SDK/emulator/emulator" -avd "$AVD" -read-only -no-snapshot-save -no-window -no-boot-anim \
  $EMU_FLAGS -port 5580 > "$OUT/emulator.log" 2>&1 &
EMU=$!
export ANDROID_SERIAL=emulator-5580
cleanup() { adb emu kill >/dev/null 2>&1; sleep 2; kill $EMU $STUB 2>/dev/null; wait $EMU 2>/dev/null; }
trap cleanup EXIT

pass=0; fail=0
ok() { echo "  ok   $*"; pass=$((pass+1)); }
bad() { echo "  FAIL $*"; fail=$((fail+1)); }
log() { curl -fsS -m 3 "http://127.0.0.1:$PORT/_log"; }
shot() { adb exec-out screencap -p > "$OUT/$1.png" 2>/dev/null; }
# tap <attribute> <value>: taps the centre of the first view whose text / content-desc / resource-id matches
tap() {
  adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1
  adb pull /sdcard/ui.xml "$OUT/ui.xml" >/dev/null 2>&1
  local xy
  xy=$(python3 - "$OUT/ui.xml" "$1" "$2" <<'EOF'
import re, sys, xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
for n in root.iter("node"):
    v = n.get(sys.argv[2], "")
    if v == sys.argv[3] or (sys.argv[2] == "resource-id" and v.endswith(sys.argv[3])):
        a, b, c, d = map(int, re.findall(r"\d+", n.get("bounds")))
        print((a + c) // 2, (b + d) // 2)
        break
EOF
)
  [[ -n "$xy" ]] || return 1
  adb shell input tap $xy
}
wait_for() { # wait_for <seconds> <python expression on the stub log as L>
  local end=$((SECONDS + $1))
  while (( SECONDS < end )); do
    log | python3 -c "import json,sys; L=json.load(sys.stdin); sys.exit(0 if ($2) else 1)" 2>/dev/null && return 0
    sleep 1
  done
  return 1
}

echo "booting $AVD (headless)…"
for _ in $(seq 1 60); do
  kill -0 $EMU 2>/dev/null || { echo "the emulator exited (see $OUT/emulator.log; coredumpctl list)"; exit 1; }
  adb get-state >/dev/null 2>&1 && break
  sleep 2
done
for _ in $(seq 1 240); do
  kill -0 $EMU 2>/dev/null || { echo "the emulator exited while booting (see $OUT/emulator.log)"; exit 1; }
  [[ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == 1 ]] && break
  sleep 2
done
[[ "$(adb shell getprop sys.boot_completed | tr -d '\r')" == 1 ]] || { echo "emulator didn't boot"; exit 1; }
adb shell settings put global window_animation_scale 0; adb shell settings put global transition_animation_scale 0
adb shell input keyevent KEYCODE_WAKEUP; adb shell wm dismiss-keyguard >/dev/null 2>&1

echo "install and pair"
adb install -r "$APK" >/dev/null && ok "installed" || bad "install"
adb logcat -c
adb shell pm grant dev.local.meetingslive android.permission.RECORD_AUDIO
adb shell pm grant dev.local.meetingslive android.permission.POST_NOTIFICATIONS
adb shell am start -n dev.local.meetingslive/.MainActivity --es url "http://10.0.2.2:$PORT" --es token "$TOKEN" >/dev/null
sleep 6; shot 1-paired
wait_for 10 "True" && ok "stub reachable" || bad "stub"

echo "record"
tap text Record && ok "tapped Record" || bad "Record button not found"
wait_for 20 "L['session'] and L['session']['live'] and any(a['bytes'] > 32000 for a in L['audio'])" \
  && ok "session started and phone audio arrives" || bad "no audio at the laptop"
sleep 3; shot 2-recording
adb shell dumpsys notification --noredact 2>/dev/null | grep -q "Meetings Live is recording" && ok "foreground notification shown" || bad "no notification"
b1=$(log | python3 -c "import json,sys; print(sum(a['bytes'] for a in json.load(sys.stdin)['audio']))")
adb shell input keyevent KEYCODE_SLEEP; sleep 12
b2=$(log | python3 -c "import json,sys; print(sum(a['bytes'] for a in json.load(sys.stdin)['audio']))")
(( b2 - b1 > 200000 )) && ok "keeps streaming with the screen off ($(( (b2-b1)/32000 )) s in 12 s)" || bad "screen off: only $((b2-b1)) bytes"
adb shell input keyevent KEYCODE_WAKEUP; adb shell wm dismiss-keyguard >/dev/null 2>&1; sleep 2

echo "stop"
tap text Stop && ok "tapped Stop" || bad "Stop button not found"
sleep 6; shot 3-stopped
wait_for 15 "any(a['complete'] for a in L['audio'])" && ok "the last POST ended cleanly" || bad "no clean end of the stream"
tap text "Keep running" >/dev/null 2>&1 || true
adb shell ls /sdcard/Android/data/dev.local.meetingslive/files/recordings/ 2>/dev/null | grep -q '\.wav' \
  && ok "the phone kept its own WAV copy" || bad "no local WAV"

echo "photo"
tap text Photo && ok "tapped Photo" || bad "Photo button not found"
sleep 5; shot 4-camera
taken=0
for id in shutter_button camera_shutter; do tap resource-id "$id" && { taken=1; break; }; done
(( taken )) || adb shell input keyevent KEYCODE_CAMERA
sleep 4; shot 5-review
for id in done_button btn_done shutter_button; do tap resource-id "$id" && break; done
wait_for 25 "len(L['photos']) >= 1 and L['photos'][-1]['jpeg']" && ok "photo reached the laptop as JPEG" || bad "no photo at the laptop"
sleep 2; shot 6-after-photo
log | python3 -c "
import json,sys; L=json.load(sys.stdin)
for p in L['photos']: print('    photo', p['id'], p['bytes'], 'bytes, source', p['source'])"

echo "explain"
tap text Explain && ok "tapped Explain" || bad "Explain button not found"
wait_for 10 "len(L['explains']) >= 1 or len(L['asks']) >= 1" && ok "Explain reached the laptop" || bad "Explain didn't arrive"

echo "settings"
tap content-desc Settings && sleep 3 && shot 7-settings && ok "settings opened" || bad "settings"
adb shell input keyevent KEYCODE_BACK; sleep 1

echo "crashes"
if adb logcat -d | grep -E "FATAL EXCEPTION|AndroidRuntime: Process: dev.local.meetingslive" > "$OUT/crash.txt"; then
  bad "crash in logcat (see $OUT/crash.txt)"; head -30 "$OUT/crash.txt"
else
  ok "no crash in logcat"
fi
adb logcat -d > "$OUT/logcat.txt"
echo; echo "$pass ok, $fail failed. Screenshots in $OUT/"
exit $(( fail > 0 ))
