#!/usr/bin/env bash
# Tests the app's Android-free core (API client, audio stream, outbox, WAV writer) on the JDK against the stub
# laptop (test/stub_server.py), then checks the WAV with Python's wave module. Everything stays in test/build.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-18797}"
rm -rf build && mkdir -p build/classes build/out
javac --release 17 -encoding UTF-8 -d build/classes ../src/dev/local/meetingslive/core/*.java CoreTest.java

python3 stub_server.py --port "$PORT" --token test-token-123 --out build/out/stub --small-rcvbuf > build/stub.log 2>&1 &
STUB=$!
trap 'kill $STUB 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do
  curl -fsS -m 1 "http://127.0.0.1:$PORT/_log" >/dev/null 2>&1 && break
  python3 -c "import time; time.sleep(0.1)"
done

status=0
java -cp build/classes CoreTest "$PORT" build/out || status=$?

python3 - <<'EOF' || status=1
import wave
w = wave.open("build/out/test.wav")
ok = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 48000)
print(("  ok   " if ok else "  FAIL ") + "python's wave module reads the WAV: %d Hz, %d ch, %d bytes/sample, %d frames"
      % (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()))
raise SystemExit(0 if ok else 1)
EOF
exit $status
