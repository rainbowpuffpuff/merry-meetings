#!/usr/bin/env python3
"""Speaker diarization with sherpa-onnx: pyannote segmentation 3.0 + ERes2Net (VoxCeleb, English) embeddings.

Usage: diarize.py audio16k.wav out.json [--threshold 0.5 | --num-speakers N]
"""
import argparse
import json
import time
import wave

import numpy as np
import sherpa_onnx

SEG = "/home/q/Downloads/work/meetings/2026-11-02-first-day/work/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
EMB = "/home/q/.cache/call-copilot/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-speakers", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG),
            num_threads=a.threads),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=EMB, num_threads=a.threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=a.num_speakers, threshold=a.threshold),
        min_duration_on=0.3, min_duration_off=0.5)
    assert cfg.validate(), "bad config"
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    with wave.open(a.wav) as w:
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    t0 = time.time()
    res = sd.process(samples).sort_by_start_time()
    segs = [{"start": r.start, "end": r.end, "speaker": r.speaker} for r in res]
    tot = {}
    for s in segs:
        tot[s["speaker"]] = tot.get(s["speaker"], 0) + s["end"] - s["start"]
    json.dump({"threshold": a.threshold, "num_speakers": len({s["speaker"] for s in segs}), "segments": segs}, open(a.out, "w"))
    print(f"{len(tot)} speakers, {len(segs)} segments, {time.time() - t0:.0f}s")
    for k, v in sorted(tot.items(), key=lambda x: -x[1]):
        print(f"  spk{k}: {v / 60:.1f} min")


if __name__ == "__main__":
    main()
