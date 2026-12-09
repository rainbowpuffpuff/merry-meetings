# Meetings Live, stage demo: no microphone, no speech model; the language model is reached through the laptop relay.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "aiohttp>=3.10" "numpy>=2" "sherpa-onnx>=1.12" "fastembed>=0.6"
# the embedding model, baked in so the first search doesn't wait for a download
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/root/.local/share/meetings/models')"
WORKDIR /app
COPY pyproject.toml ./
COPY meetings_live ./meetings_live
COPY stage ./stage
ENV PYTHONUNBUFFERED=1 MEETINGS_LIVE_PUBLIC=1 MEETINGS_LIVE_NO_ASR=1 \
    MEETINGS_LIVE_CONFIG=/data/config MEETINGS_LIVE_PROFILE=stage MEETINGS_DIR=/data/sessions \
    MEETINGS_LIVE_MEETINGS_CONTEXT=/data/meetings MEETINGS_LIVE_MEETINGS_INDEX=/data/index/meetings \
    MEETINGS_LIVE_PAPERS_INDEX=/data/index/papers MEETINGS_LIVE_VOICEBANK=/data/voices
CMD ["python", "-m", "meetings_live", "serve", "--no-mic"]
