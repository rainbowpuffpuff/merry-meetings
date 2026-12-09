#!/usr/bin/env python3
"""Merge Parakeet word timestamps with diarization; write speaker transcript, stats and sample clips.

Usage: merge.py transcript_parakeet.json diar.json outdir [--names names.json]
names.json maps "spk3" -> "Label (candidate)" and is optional.
"""
import argparse
import bisect
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_META = json.load(open(ROOT / "meeting.json")) if (ROOT / "meeting.json").exists() else {}
# meetings-live: the meeting's own audio when meeting.json names it (a live session also has phone.m4a)
AUDIO = str(ROOT / _META["audio"]) if _META.get("audio") and (ROOT / _META["audio"]).exists() else str(next(ROOT.glob("*.m4a")))
TITLE = (json.load(open(ROOT / "meeting.json")).get("title") if (ROOT / "meeting.json").exists() else ROOT.name)


def hms(t):
    t = int(t)
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def words_from(tr):
    words = []
    for seg in tr["segments"]:
        for tok, t in zip(seg["tokens"], seg["times"]):
            if tok.startswith(" ") or not words:
                words.append({"w": tok.strip(), "t": t})
            else:
                words[-1]["w"] += tok
    return [w for w in words if w["w"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("diar")
    ap.add_argument("outdir")
    ap.add_argument("--names")
    ap.add_argument("--samples", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    words = words_from(json.load(open(a.transcript)))
    segs = json.load(open(a.diar))["segments"]
    names = json.load(open(a.names)) if a.names else {}
    starts = [s["start"] for s in segs]

    # speaker for each word: the segment containing it (latest-starting if overlapped), else the nearest segment
    for w in words:
        t = w["t"] + 0.05
        i = bisect.bisect_right(starts, t) - 1
        hit = None
        for j in range(i, max(i - 8, -1), -1):
            if segs[j]["start"] <= t <= segs[j]["end"]:
                hit = segs[j]
                break
        if hit is None:
            cands = segs[max(i, 0):i + 2]
            hit = min(cands, key=lambda s: min(abs(t - s["start"]), abs(t - s["end"])))
        w["spk"] = f"spk{hit['speaker']}"

    # turns = runs of words by the same speaker
    turns = []
    for w in words:
        if turns and turns[-1]["spk"] == w["spk"] and w["t"] - turns[-1]["end"] < 3.0:
            turns[-1]["words"].append(w["w"])
            turns[-1]["end"] = w["t"]
        else:
            turns.append({"spk": w["spk"], "start": w["t"], "end": w["t"], "words": [w["w"]]})

    label = lambda k: names.get(k, k)
    total = segs[-1]["end"] if segs else 0
    stats = {}
    for s in segs:
        k = f"spk{s['speaker']}"
        st = stats.setdefault(k, {"speech_s": 0.0, "words": 0, "turns": 0, "first": s["start"], "last": s["end"], "longest_turn_s": 0.0})
        st["speech_s"] += s["end"] - s["start"]
        st["last"] = max(st["last"], s["end"])
    for t in turns:
        st = stats[t["spk"]]
        st["words"] += len(t["words"])
        st["turns"] += 1
        st["longest_turn_s"] = max(st["longest_turn_s"], t["end"] - t["start"])
    speech_total = sum(v["speech_s"] for v in stats.values())
    for k, v in stats.items():
        v["share_pct"] = round(100 * v["speech_s"] / speech_total, 1)
        v["wpm"] = round(v["words"] / (v["speech_s"] / 60), 0) if v["speech_s"] else 0

    # samples: longest single-speaker diarization segments, cut 1 s in from each edge, max 20 s
    by_spk = {}
    for s in segs:
        by_spk.setdefault(f"spk{s['speaker']}", []).append(s)
    sample_files = {}
    (out / "samples").mkdir(exist_ok=True)
    for k, ss in by_spk.items():
        best = sorted(ss, key=lambda s: s["end"] - s["start"], reverse=True)[: a.samples]
        for n, s in enumerate(best, 1):
            st, dur = s["start"] + 1.0, min(20.0, s["end"] - s["start"] - 2.0)
            if dur < 2:
                continue
            f = out / "samples" / f"{k}_{n}_{hms(st).replace(':', '-')}.mp3"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{st:.2f}", "-t", f"{dur:.2f}",
                            "-i", AUDIO, "-map", "0:a:0", "-ac", "1", "-b:a", "64k", str(f)], check=True)
            text = " ".join(w["w"] for w in words if st <= w["t"] <= st + dur)
            sample_files.setdefault(k, []).append({"file": f"samples/{f.name}", "start": st, "dur": dur, "text": text})

    order = sorted(stats, key=lambda k: -stats[k]["speech_s"])
    json.dump({"stats": stats, "samples": sample_files, "order": order,
               "turns": [{**t, "text": " ".join(t["words"]), "words": None} for t in turns]},
              open(out / "speakers.json", "w"), indent=1)

    with open(out / "transcript_speakers.md", "w") as f:
        f.write(f"# {TITLE}: speaker-labelled transcript (Parakeet TDT 0.6B v2 + sherpa-onnx diarization)\n\n")
        for t in turns:
            f.write(f"**[{hms(t['start'])}] {label(t['spk'])}:** {' '.join(t['words'])}\n\n")
    with open(out / "stats.md", "w") as f:
        f.write(f"Recording {hms(total)}; detected speech {speech_total / 60:.1f} min; {len(stats)} speaker clusters\n\n")
        f.write("| speaker | speech min | share | words | turns | wpm | longest turn s | first | last |\n|---|---|---|---|---|---|---|---|---|\n")
        for k in order:
            v = stats[k]
            f.write(f"| {label(k)} | {v['speech_s'] / 60:.1f} | {v['share_pct']}% | {v['words']} | {v['turns']} | {v['wpm']:.0f} | "
                    f"{v['longest_turn_s']:.0f} | {hms(v['first'])} | {hms(v['last'])} |\n")
    print(open(out / "stats.md").read())


if __name__ == "__main__":
    main()
