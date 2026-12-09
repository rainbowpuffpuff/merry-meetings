"""After a session: encode the audio, run the speaker pass the other meetings went through (diarization, re-clustering,
voice-bank names, merge), carry the live edits over to the speaker transcript, and make a denoised copy.
Everything runs at nice 19 with at most config.POST_THREADS threads. Log: <session>/work/postprocess.log."""
from __future__ import annotations

import difflib
import json
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from . import config
from .session import find_phrase, replace_phrase
from .util import read_json, touch, write_json

NICE = ["nice", "-n", "19"]


def run(folder: Path) -> None:
    work = folder / "work"
    work.mkdir(exist_ok=True)
    log = open(work / "postprocess.log", "a")

    def step(name: str, cmd: list, cwd: Path | None = None) -> bool:
        log.write(f"== {time.strftime('%H:%M:%S')} {name}: {' '.join(map(str, cmd))}\n")
        log.flush()
        r = subprocess.run(NICE + [str(c) for c in cmd], cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            log.write(f"!! {name} failed with exit code {r.returncode}\n")
        return r.returncode == 0

    meta_path = folder / "meeting.json"
    try:
        # 1. audio. One stream: its m4a, and its WAV for the speaker pass. Several (laptop + phone + …): aligned and
        #    mixed into one "best microphone" track (mix.m4a), which is what you hear and what the speaker pass uses;
        #    each stream also keeps its own m4a.
        wavs = []
        for wav in sorted(folder.glob("*.wav")):
            if wav.stem.startswith("phone-backup"):
                continue
            if wav.stat().st_size > 44 + 32000:
                wavs.append(wav)
            else:
                wav.unlink()   # an empty file the session made
        for wav in wavs:
            step(f"encode {wav.stem}", ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", wav, "-c:a", "aac", "-b:a",
                                        "64k", "-ac", "1", folder / f"{wav.stem}.m4a"])
        if len(wavs) >= 2:
            report = mix_streams(wavs, work / "audio16k.wav")
            log.write(f"streams: {json.dumps(report)}\n")
            write_json(work / "streams.json", report)
            if step("encode mix", ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", work / "audio16k.wav", "-c:a", "aac",
                                   "-b:a", "64k", "-ac", "1", folder / "mix.m4a"]):
                meta = read_json(meta_path, {})
                meta["audio"] = "mix.m4a"
                write_json(meta_path, meta)
            for wav in wavs:
                if (folder / f"{wav.stem}.m4a").exists():
                    wav.unlink()
        elif wavs:
            meta = read_json(meta_path, {})
            meta["audio"] = f"{wavs[0].stem}.m4a"
            write_json(meta_path, meta)
            shutil.move(str(wavs[0]), str(work / "audio16k.wav"))
        touch(folder / "live" / "changed")
        audio16k = work / "audio16k.wav"
        tr = read_json(folder / "transcript_parakeet.json", {}) or {}
        if not audio16k.exists() or not tr.get("segments"):
            log.write("no audio or no transcript: speaker pass skipped\n")
            return
        # 2. speaker pass, as in the meetings' run_machine.sh
        for f in ("diarize.py", "recluster.py", "merge.py"):
            shutil.copy2(config.PIPELINE_DIR / f, work / f)
        py = config.PIPELINE_PY
        ok = step("diarize", [py, work / "diarize.py", audio16k, work / "diar_t05.json", "--threads", config.POST_THREADS])
        ok = ok and step("recluster", [py, "recluster.py", "audio16k.wav", "diar_t05.json", "emb_t05.npz"], cwd=work)
        if ok and config.settings().get("voicebank", True):   # names from the voice bank; unnamed if nobody matches
            step("identify", [py, config.MEETINGS_APP_DIR / "voicebank.py", "identify", folder])
        diar = work / "diar_seeded.json" if (work / "diar_seeded.json").exists() else work / "diar_t05.json"
        names = ["--names", work / "names.json"] if (work / "names.json").exists() else []
        ok = ok and step("merge", [py, work / "merge.py", folder / "transcript_parakeet.json", diar, folder / "speakers",
                                   *names])
        if ok:
            log.write(carry_edits(folder) + "\n")
            log.write(add_english(folder) + "\n")
            touch(folder / "live" / "changed")
        # 3. a denoised copy for listening
        m4a = folder / (read_json(meta_path, {}) or {}).get("audio", "laptop.m4a")
        if m4a.exists() and m4a.suffix == ".m4a":
            step("clean audio", [py, config.MEETINGS_APP_DIR / "clean_audio.py", "--threads", config.POST_THREADS, m4a])
        touch(folder / "live" / "changed")
        log.write(f"== {time.strftime('%H:%M:%S')} done\n")
    except Exception as exc:  # never take the server down
        log.write(f"!! {type(exc).__name__}: {exc}\n")
    finally:
        log.close()
        sync_to_pc(folder)


def _read16(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def _envelope(x: np.ndarray, hop: int = 160) -> np.ndarray:
    """Loudness every 10 ms, normalised: what cross-correlation aligns."""
    n = len(x) // hop
    e = np.log1p(np.abs(x[: n * hop]).reshape(n, hop).mean(axis=1) * 1000)
    return (e - e.mean()) / (e.std() or 1.0)


def mix_streams(wavs: list, out: Path, max_lag_s: float = 3.0) -> dict:
    """Align every stream to the first one (laptop when present) by cross-correlating 10 ms loudness envelopes over
    the first 10 minutes, then write a "best microphone" mix: every 50 ms, the stream whose sound stands furthest above
    its own noise floor, levels matched, with 10 ms crossfades. Returns what it did."""
    wavs = sorted(wavs, key=lambda p: p.stem != "laptop")
    xs = [_read16(p) for p in wavs]
    ref = _envelope(xs[0][: 16000 * 600])
    offsets = {wavs[0].stem: 0.0}
    corr = {}
    for i in range(1, len(xs)):
        e = _envelope(xs[i][: 16000 * 600])
        n = min(len(ref), len(e))
        best, best_lag = -1.0, 0
        L = int(max_lag_s * 100)
        for lag in range(-L, L + 1):   # positive lag: this stream is late
            a = ref[max(0, -lag): n - max(0, lag)]
            b = e[max(0, lag): n - max(0, -lag)] if lag >= 0 else e[: n + lag]
            m = min(len(a), len(b))
            if m < 500:
                continue
            c = float(np.dot(a[:m], b[:m]) / m)
            if c > best:
                best, best_lag = c, lag
        shift = best_lag * 160
        xs[i] = xs[i][shift:] if shift >= 0 else np.concatenate([np.zeros(-shift, np.float32), xs[i]])
        offsets[wavs[i].stem], corr[wavs[i].stem] = round(best_lag / 100, 2), round(best, 3)
    n = max(len(x) for x in xs)
    xs = [np.pad(x, (0, n - len(x))) for x in xs]
    fr = 800                                      # 50 ms
    nf = n // fr
    energy = np.stack([10 * np.log10((x[: nf * fr].reshape(nf, fr) ** 2).mean(axis=1) + 1e-10) for x in xs])
    floor = np.percentile(energy, 10, axis=1, keepdims=True)
    speech = np.percentile(energy, 90, axis=1)
    gains = 10 ** ((speech.max() - speech) / 20)  # bring every stream to the loudest one's speech level
    pick = (energy - floor).argmax(axis=0)
    pad = np.pad(pick, 2, mode="edge")           # smooth: median of 5 frames, so it doesn't flicker
    pick = np.array([int(np.median(pad[i: i + 5])) for i in range(nf)])
    w = np.zeros((len(xs), n), np.float32)
    for k in range(len(xs)):
        w[k, : nf * fr] = np.repeat((pick == k).astype(np.float32), fr)
    if nf * fr < n:
        w[pick[-1] if nf else 0, nf * fr:] = 1.0
    ramp = np.ones(160, np.float32) / 160        # 10 ms crossfades
    w = np.stack([np.convolve(row, ramp, mode="same") for row in w])
    mix = sum(w[k] * xs[k] * gains[k] for k in range(len(xs)))
    peak = float(np.abs(mix).max()) or 1.0
    if peak > 0.99:
        mix *= 0.99 / peak
    with wave.open(str(out), "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(16000)
        o.writeframes((mix * 32767).astype(np.int16).tobytes())
    return {"streams": [p.stem for p in wavs], "offsets_s": offsets, "correlation": corr,
            "share": {p.stem: round(float((pick == k).mean()), 3) for k, p in enumerate(wavs)},
            "gains": {p.stem: round(float(gains[k]), 2) for k, p in enumerate(wavs)}}


def sync_to_pc(folder: Path) -> None:
    """Copy the finished session to the same path on the PC (ssh host from settings, default "pc"), so it shows in
    Meetings there too. Never deletes or overwrites a newer file on the PC; skipped quietly if the PC is off."""
    host = config.settings().get("sync_host", "")
    if not host:
        return
    rel = folder.relative_to(config.HOME) if folder.is_relative_to(config.HOME) else None
    if rel is None:
        return
    with open(folder / "work" / "postprocess.log", "a") as log:
        log.write(f"== {time.strftime('%H:%M:%S')} copy to {host}:~/{rel}\n")
        log.flush()
        r = subprocess.run(NICE + ["rsync", "-a", "--update", "--exclude=work/audio16k.wav", "--exclude=work/emb_t05.npz",
                                   "-e", "ssh -o BatchMode=yes -o ConnectTimeout=8", f"{folder}/", f"{host}:{rel}/"],
                           stdout=log, stderr=subprocess.STDOUT)
        log.write("   copied\n" if r.returncode == 0 else f"   not copied (exit {r.returncode}; PC off or unreachable)\n")


def add_english(folder: Path) -> str:
    """Czech speaker turns get their English under them (speakers/clean.json), with the local translator."""
    from . import translate
    clean, sp = folder / "speakers" / "clean.json", read_json(folder / "speakers" / "speakers.json", {}) or {}
    turns = sp.get("turns", [])
    if not any(translate.detect_lang(t.get("text", "")) == "cs" for t in turns):
        return "translation: no Czech"
    if not translate.LocalTranslator.available():
        return "translation: local model missing"
    if not clean.exists():
        write_json(clean, [{"s": t["spk"], "a": t["start"], "b": t["end"], "x": t["text"]} for t in turns])
    return f"translation: {translate.translate_turns_file(clean)} Czech turns translated"


def carry_edits(folder: Path) -> str:
    """Apply the live edits (live/segments.json: orig -> text) to the speaker turns, as phrase replacements with one
    word of context on each side, and write speakers/clean.json. Returns a one-line report."""
    segs = read_json(folder / "live" / "segments.json", []) or []
    sp = read_json(folder / "speakers" / "speakers.json", {}) or {}
    turns = [dict(t) for t in sp.get("turns", [])]
    edited = [s for s in segs if s.get("edited")]
    if not edited or not turns:
        return "edits: none to carry over"
    done, missed = 0, []
    for s in edited:
        a, b = s["orig"].split(), s["text"].split()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            lo, hi = max(0, i1 - 1), min(len(a), i2 + 1)
            old = " ".join(a[lo:hi])
            new = " ".join(a[lo:i1] + b[j1:j2] + a[i2:hi])
            near = [t for t in turns if t["end"] >= s["start"] - 2 and t["start"] <= s["end"] + 2]
            hit = next((t for t in near if find_phrase(t["text"], old)), None)
            if hit:
                hit["text"] = replace_phrase(hit["text"], old, new)
                done += 1
            else:
                missed.append(f"{s['id']}: {old!r} -> {new!r}")
    write_json(folder / "speakers" / "clean.json", [{"s": t["spk"], "a": t["start"], "b": t["end"], "x": t["text"]}
                                                    for t in turns])
    if missed:
        (folder / "work" / "edits_not_carried.txt").write_text("\n".join(missed) + "\n")
    return f"edits: {done} carried over to the speaker transcript, {len(missed)} not found (work/edits_not_carried.txt)"
