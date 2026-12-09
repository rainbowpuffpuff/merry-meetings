#!/usr/bin/env python3
"""Re-cluster diarization segments: ERes2Net embeddings per segment (<=8 s windows, averaged),
agglomerative average-linkage cosine clustering in numpy for a range of K.

Usage: recluster.py audio16k.wav diar_t05.json emb.npz   (computes embeddings once, cached)
       then prints, for each K, cluster sizes; writes diar_k{K}.json in the same format as diarize.py.
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np

EMB = "/home/q/.cache/call-copilot/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
MIN_S = 1.5  # segments shorter than this are assigned to the nearest centroid afterwards


def embed(wav, segs, cache):
    if Path(cache).exists():
        return np.load(cache)["E"]
    import sherpa_onnx
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=EMB, num_threads=4))
    with wave.open(wav) as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    E = []
    for i, s in enumerate(segs):
        a, b = int(s["start"] * rate), int(s["end"] * rate)
        wins = [(p, min(p + 8 * rate, b)) for p in range(a, b, 8 * rate)]
        wins = [w for w in wins if w[1] - w[0] >= rate // 2] or [(a, b)]
        vs = []
        for p, q in wins:
            st = ex.create_stream()
            st.accept_waveform(rate, x[p:q])
            st.input_finished()
            v = np.array(ex.compute(st))
            vs.append(v / np.linalg.norm(v) * (q - p))
        v = np.sum(vs, axis=0)
        E.append(v / np.linalg.norm(v))
        if i % 100 == 0:
            print(f"emb {i}/{len(segs)}", flush=True)
    E = np.array(E)
    np.savez(cache, E=E)
    return E


def agglomerate(E, w, k):
    """Average-linkage on cosine similarity, weighted by duration. Returns labels."""
    clusters = [[i] for i in range(len(E))]
    S = E @ E.T
    while len(clusters) > k:
        best, pair = -9, None
        cents = [np.average(E[c], axis=0, weights=w[c]) for c in clusters]
        cents = np.array([c / np.linalg.norm(c) for c in cents])
        C = cents @ cents.T
        np.fill_diagonal(C, -9)
        i, j = np.unravel_index(np.argmax(C), C.shape)
        clusters[i] += clusters[j]
        del clusters[j]
    lab = np.empty(len(E), int)
    for n, c in enumerate(clusters):
        lab[c] = n
    return lab


def main():
    wav, diar, cache = sys.argv[1:4]
    segs = json.load(open(diar))["segments"]
    E = embed(wav, segs, cache)
    dur = np.array([s["end"] - s["start"] for s in segs])
    long_ = np.where(dur >= MIN_S)[0]
    print(f"{len(segs)} segments, {len(long_)} >= {MIN_S}s ({dur[long_].sum() / 60:.1f} of {dur.sum() / 60:.1f} min)")
    for k in range(2, 7):
        lab_l = agglomerate(E[long_], dur[long_], k)
        cents = np.array([np.average(E[long_][lab_l == c], axis=0, weights=dur[long_][lab_l == c]) for c in range(k)])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True)
        lab = np.argmax(E @ cents.T, axis=1)
        lab[long_] = lab_l
        # order clusters by total time
        tot = np.array([dur[lab == c].sum() for c in range(k)])
        order = np.argsort(-tot)
        remap = {int(c): n for n, c in enumerate(order)}
        out = [{"start": s["start"], "end": s["end"], "speaker": remap[int(l)]} for s, l in zip(segs, lab)]
        json.dump({"k": k, "segments": out}, open(Path(diar).with_name(f"diar_k{k}.json"), "w"))
        inter = cents[order] @ cents[order].T
        np.fill_diagonal(inter, np.nan)
        print(f"K={k}: minutes " + " ".join(f"{tot[c] / 60:.1f}" for c in order)
              + f" | max inter-centroid cos {np.nanmax(inter):.2f}")


if __name__ == "__main__":
    main()
