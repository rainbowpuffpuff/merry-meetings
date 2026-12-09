#!/usr/bin/env bash
# Install Meetings Live for this user (no root):
#   - the Python environment (.venv, Python 3.14) and the Silero VAD model (models/)
#   - the `meetings-live` command in ~/.local/bin
#   - a systemd user service that runs at login. It is idle (no microphone, no models loaded) until a session
#     starts from the live page, the Meetings app or the phone.
#   - a "Meetings Live" entry in the app grid that opens the live page
# Undo: systemctl --user disable --now meetings-live; rm ~/.local/bin/meetings-live \
#       ~/.config/systemd/user/meetings-live.service ~/.local/share/applications/dev.local.MeetingsLive.desktop
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
[[ -x .venv/bin/python ]] || uv venv --python 3.14 .venv
VIRTUAL_ENV="$ROOT/.venv" uv pip install -q -e . sentencepiece
mkdir -p models
[[ -s models/silero_vad.onnx ]] || curl -fsSL -o models/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
# Czech -> English on this laptop (opus-mt-cs-en, ONNX int8, ~110 MB)
MT=models/opus-mt-cs-en; HF=https://huggingface.co/Xenova/opus-mt-cs-en/resolve/main
mkdir -p $MT/onnx
for f in config.json generation_config.json tokenizer_config.json vocab.json source.spm target.spm \
         onnx/encoder_model_quantized.onnx onnx/decoder_model_quantized.onnx; do
  [[ -s $MT/$f ]] || curl -fsSL -o $MT/$f $HF/$f
done
# Parakeet v3 (Czech, English and 23 more languages, ~490 MB), next to the v2 model the meetings used
V3=/home/q/whisper.cpp/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
if [[ ! -s $V3/tokens.txt ]]; then
  (cd /home/q/whisper.cpp/models && curl -fsSL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2 | tar -xj)
fi

mkdir -p ~/.local/bin ~/.config/systemd/user ~/.local/share/applications
cat > ~/.local/bin/meetings-live <<EOF
#!/usr/bin/env bash
exec "$ROOT/.venv/bin/python" -m meetings_live "\$@"
EOF
chmod +x ~/.local/bin/meetings-live

# CPU cap for all transcription work (the service, its post-processing, and batch jobs started with
#   systemd-run --user --scope --slice=meetings.slice ...): 11 of 16 threads, so the laptop stays below ~80 %
cat > ~/.config/systemd/user/meetings.slice <<EOF
[Unit]
Description=Meetings transcription and live capture, CPU-capped so the laptop stays below ~80 %

[Slice]
CPUQuota=1100%
EOF

cat > ~/.config/systemd/user/meetings-live.service <<EOF
[Unit]
Description=Meetings Live: live capture for the Meetings app (idle until a session starts)
After=network-online.target

[Service]
Slice=meetings.slice
ExecStart=$ROOT/.venv/bin/python -m meetings_live serve
WorkingDirectory=$ROOT
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF

cat > ~/.local/share/applications/dev.local.MeetingsLive.desktop <<EOF
[Desktop Entry]
Type=Application
Name=Meetings Live
Comment=Live transcript, slide photos and the agent's questions
Exec=sh -c 'systemctl --user start meetings-live; for i in 1 2 3 4 5 6 7 8 9 10; do curl -fsS -m 1 http://127.0.0.1:8790/api/state >/dev/null && break; sleep 0.5; done; xdg-open http://127.0.0.1:8790/'
Icon=audio-input-microphone
Categories=AudioVideo;Office;
EOF
command -v update-desktop-database >/dev/null && update-desktop-database ~/.local/share/applications >/dev/null 2>&1 || true

systemctl --user daemon-reload
systemctl --user enable meetings-live >/dev/null 2>&1
systemctl --user restart meetings-live
echo "Installed. Live page: http://127.0.0.1:8790/   Phone links: meetings-live url   Checks: meetings-live doctor"
