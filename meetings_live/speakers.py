"""Who is speaking: live speaker clusters for each transcript line, and a voice bank that remembers people.

A voice is the ERes2Net speaker embedding (192-d, the model meetings-app/voicebank.py uses) averaged over one
person's speech in one meeting. The bank is a folder with the Meetings app's format:
  voices.json   {"note": ..., "voices": [{"name", "meeting", "minutes", "segments", "confirmed", "added", ...}]}
  voices.npz    V = one unit vector per entry of "voices", in the same order
A person keeps one voice per meeting (rooms and microphones differ); a new voice is scored against the best of them.

SpeakerTracker (one per session) puts each line into a cluster of this session ("k1", "k2", ...), online:
- lines shorter than MIN_LINE_S get no embedding: they follow the previous line of the same source if it ended less
  than FOLLOW_GAP_S before, else they stay unlabelled;
- a longer line joins the closest cluster when its cosine to that cluster's mean voice is high enough (JOIN_LONG /
  JOIN_SHORT); a line of >= NEW_MIN_S that is close to no cluster (< NEW), or of >= NEW_LONG_S that joins none,
  starts a new one; other lines stay unlabelled (better no name than a wrong one);
- lines of >= SPLIT_S are embedded as two halves (same cost as one window); when the halves disagree (< MIXED) the
  line holds two speakers: it may join a cluster but changes no cluster's voice and starts none;
- a cluster is named from the bank when its mean voice matches a person well enough (KNOWN_EARLY with >= 3 s of
  speech, KNOWN with >= 8 s) and clearly better than anyone else (MARGIN);
- clusters whose mean voices agree (MERGE, both with >= MERGE_MIN_S of speech) or that get the same name are merged;
- each cluster keeps its mean loudness: a line FAINT_DB quieter (or louder) than a cluster needs FAINT_JOIN more
  similarity to join it (faint talk further away is usually someone else), a short such line does not follow it,
  clusters that far apart in loudness are not merged, and a much fainter line in a named cluster shows no name;
- the user can mark a cluster as background (set_background): its lines stay in it and come back "background".
Thresholds were calibrated on AMI far-field meeting audio (notes/speakers/: calib_scores.py, simulate.py, sweep.py,
faint_test.py, test_speakers.py).

Everything stays on this computer.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np

RATE = 16000
DIM = 192
MODEL = Path(os.environ.get("MEETINGS_LIVE_SPK_MODEL")
             or Path.home() / ".cache" / "call-copilot" / "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx")
THREADS = int(os.environ.get("MEETINGS_LIVE_SPK_THREADS") or 2)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def loudness(samples: np.ndarray) -> float:
    """Loudness of a line in dBFS: RMS over its louder half of 30 ms frames (pauses inside the line don't count)."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = len(x) // 480
    if n == 0:
        return float(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)) if len(x) else -120.0
    e = np.mean(x[:n * 480].reshape(n, 480) ** 2, axis=1)
    e = np.sort(e)[n // 2:]
    return float(10 * np.log10(np.mean(e) + 1e-12))


# ---------------------------------------------------------------------------------------------------- embedding
_EX = None
_EX_LOCK = threading.Lock()


def available() -> bool:
    return MODEL.exists()


def _extractor():
    global _EX
    if _EX is None:
        import sherpa_onnx
        _EX = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODEL), num_threads=THREADS, provider="cpu"))
    return _EX


def embed(samples: np.ndarray, max_s: float | None = None) -> np.ndarray:
    """Unit speaker embedding of 16 kHz float32 audio. Lines longer than max_s use their central max_s seconds."""
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if max_s and len(x) > max_s * RATE:
        mid, half = len(x) // 2, int(max_s * RATE / 2)
        x = x[mid - half:mid + half]
    with _EX_LOCK:
        ex = _extractor()
        s = ex.create_stream()
        s.accept_waveform(RATE, x)
        s.input_finished()
        v = np.array(ex.compute(s), dtype=np.float32)
    return unit(v)


# ---------------------------------------------------------------------------------------------------- voice bank
class VoiceBank:
    """A folder with voices.json + voices.npz (created if missing). Safe to use from several threads; reloads the
    files when another program (the Meetings app) changed them."""

    def __init__(self, folder: Path):
        self.folder = Path(folder).expanduser()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.json_path, self.npz_path = self.folder / "voices.json", self.folder / "voices.npz"
        self.lock = threading.RLock()
        self.meta: dict = {"note": "Voices of the people in the meetings (meetings-live / meetings-app voicebank.py).",
                           "voices": []}
        self.V = np.zeros((0, DIM), dtype=np.float32)
        self._stamp = None
        self._checked = 0.0
        self._people: dict[str, np.ndarray] = {}
        self._load()

    # -- files
    def _file_stamp(self):
        try:
            a, b = self.json_path.stat(), self.npz_path.stat()
            return (a.st_mtime_ns, a.st_size, b.st_mtime_ns, b.st_size)
        except OSError:
            return None

    def _load(self) -> None:
        stamp = self._file_stamp()
        self._stamp = stamp
        if stamp is not None:
            try:
                meta = json.loads(self.json_path.read_text())
                with np.load(self.npz_path) as z:
                    V = np.asarray(z["V"], dtype=np.float32).reshape(-1, DIM)
                if len(meta.get("voices", [])) == len(V):
                    self.meta, self.V = meta, V
            except (OSError, ValueError, KeyError):
                pass   # half-written by another program: keep what we had, retry at the next change
        self._index()

    def _index(self) -> None:
        out: dict[str, list] = {}
        for x, v in zip(self.meta["voices"], self.V):
            out.setdefault(x["name"], []).append(unit(v))
        self._people = {n: np.array(vs) for n, vs in out.items()}

    def _fresh(self) -> None:
        now = time.monotonic()
        if now - self._checked < 1.0:
            return
        self._checked = now
        if self._file_stamp() != self._stamp:
            self._load()

    def _save(self) -> None:
        buf = io.BytesIO()
        np.savez(buf, V=self.V.astype(np.float32).reshape(-1, DIM))
        tmp = self.npz_path.with_name(".voices.npz.tmp")
        tmp.write_bytes(buf.getvalue())
        os.replace(tmp, self.npz_path)
        tmp = self.json_path.with_name(".voices.json.tmp")
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1) + "\n")
        os.replace(tmp, self.json_path)
        self._stamp = self._file_stamp()
        self._index()

    # -- API
    def people(self) -> list[str]:
        with self.lock:
            self._fresh()
            return sorted(self._people)

    def voices(self) -> list[dict]:
        """The stored voices' metadata (name, meeting, minutes, ...), for showing the bank."""
        with self.lock:
            self._fresh()
            return [dict(x) for x in self.meta["voices"]]

    def add(self, name: str, vec: np.ndarray, meeting: str, minutes: float, **extra) -> None:
        """Store (or replace) name's voice from this meeting."""
        name = name.strip()
        if not name:
            return
        with self.lock:
            self._fresh()
            keep = [i for i, x in enumerate(self.meta["voices"]) if not (x["name"] == name and x["meeting"] == meeting)]
            voices = [self.meta["voices"][i] for i in keep]
            V = self.V[keep] if len(self.V) else np.zeros((0, DIM), dtype=np.float32)
            voices.append({"name": name, "meeting": meeting, "minutes": round(float(minutes), 2), "confirmed": True,
                           "added": date.today().isoformat(), "by": "meetings-live", **extra})
            self.meta = dict(self.meta, voices=voices)
            self.V = np.vstack([V, unit(vec)[None, :]]).astype(np.float32)
            self._save()

    def remove(self, name: str, meeting: str | None = None) -> None:
        """Forget every stored voice of name (or only the one from that meeting)."""
        with self.lock:
            self._fresh()
            keep = [i for i, x in enumerate(self.meta["voices"])
                    if not (x["name"] == name and (meeting is None or x["meeting"] == meeting))]
            if len(keep) == len(self.meta["voices"]):
                return
            self.meta = dict(self.meta, voices=[self.meta["voices"][i] for i in keep])
            self.V = self.V[keep] if keep else np.zeros((0, DIM), dtype=np.float32)
            self._save()

    def scores(self, vec: np.ndarray) -> dict[str, float]:
        """Each person's best cosine over their stored voices."""
        with self.lock:
            self._fresh()
            v = unit(vec)
            return {n: float(np.max(P @ v)) for n, P in self._people.items()}

    def match(self, vec: np.ndarray) -> tuple[str | None, float, float]:
        """(best name, its score, margin over the second-best person); (None, 0, 0) for an empty bank."""
        s = self.scores(vec)
        if not s:
            return None, 0.0, 0.0
        ranked = sorted(s.items(), key=lambda kv: -kv[1])
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return ranked[0][0], ranked[0][1], ranked[0][1] - second


# ---------------------------------------------------------------------------------------------------- tracker
class SpeakerTracker:
    """Online speaker clusters for one session; see the module docstring. All public methods are thread-safe."""

    # calibrated on AMI far-field (Array1-01) meetings: notes/speakers/calib_scores.py and simulate.py
    MIN_LINE_S = 1.2       # shorter lines get no embedding
    FOLLOW_GAP_S = 2.0     # ... and follow the previous line of their source if it ended this recently
    MAX_EMB_S = 10.0       # embed at most the central 10 s of a line (latency)
    SPLIT_S = 6.0          # lines this long are embedded as two halves (central <= 5 s of each, same cost) ...
    MIXED = 0.35           # ... and when the halves disagree, the line has two speakers: it may join a cluster
                           #     as usual but does not change its voice or start a new one
    JOIN_LONG = 0.50       # line (>= 3 s) vs a cluster's mean voice: same person
    JOIN_SHORT = 0.45      # the same for lines of 1.2-3 s
    NEW = 0.30             # below this for every cluster: a new person (lines of >= NEW_MIN_S only); lines between
    NEW_MIN_S = 2.0        # NEW and JOIN stay unlabelled, except that ...
    NEW_LONG_S = 5.0       # ... a line this long (one speaker) that joins nothing starts a cluster (merged later if
                           #     it is the same voice: MERGE)
    KNOWN = 0.58           # cluster (>= 8 s of speech) vs a stored voice: that person
    KNOWN_EARLY = 0.65     # the same for clusters with 3-8 s of speech
    KNOWN_MIN_S = 3.0
    KNOWN_DROP = 0.08      # a recognised name is dropped when the score falls this far below the threshold
    MARGIN = 0.05          # ... and the best person must beat the second by this much
    MERGE = 0.55           # two clusters' mean voices: the same person
    MERGE_MIN_S = 6.0      # ... when both have at least this much speech
    FAINT_DB = 6.0         # a line this much quieter (or louder) than a cluster's usual loudness is probably someone else
    FAINT_JOIN = 0.15      # ... and needs this much more similarity to join it (short lines don't follow it)
    STORE_S = 8.0          # a tagged voice is stored once its cluster has this much speech
    RESTORE_X = 1.5        # ... and stored again (better) when the speech has grown by this factor

    def __init__(self, bank: VoiceBank, session_id: str):
        self.bank, self.session_id = bank, session_id
        self.lock = threading.RLock()
        self.cl: dict[str, dict] = {}     # cluster id -> {"sum", "speech", "n", "name", "by", "score", "stored", "segs",
        #                                   "bg", "db_sum", "db_w"}
        self.segs: dict[str, dict] = {}   # seg id -> {"k", "src", "start", "end", "score", "db"}
        self.told: dict[str, tuple] = {}  # seg id -> (spk, name) as last returned to the caller
        self.alias: dict[str, str] = {}   # merged cluster id -> the cluster it went into
        self.last: dict[str, str] = {}    # source -> seg id of its latest line
        self.next = 1

    # -- helpers (call with the lock held)
    def _resolve(self, k: str) -> str:
        while k in self.alias:
            k = self.alias[k]
        return k

    def _cent(self, k: str) -> np.ndarray:
        return unit(self.cl[k]["sum"])

    def _label(self, sid: str) -> tuple[str, str]:
        """(cluster, name) of a line; a line much fainter than its cluster keeps the cluster but shows no name."""
        seg = self.segs[sid]
        k = seg["k"]
        if not k or k not in self.cl:
            return "", ""
        name = self.cl[k]["name"] or ""
        if name and self._faint_for(k, seg.get("db")) and seg.get("db") < self._db(k):
            name = ""
        return k, name

    def _new_cluster(self) -> str:
        k = f"k{self.next}"
        self.next += 1
        self.cl[k] = {"sum": np.zeros(DIM, dtype=np.float32), "speech": 0.0, "n": 0, "name": None, "by": None,
                      "score": 0.0, "stored": 0.0, "segs": [], "bg": False, "db_sum": 0.0, "db_w": 0.0}
        return k

    def _changes(self, ks, skip: str = "") -> dict[str, tuple[str, str]]:
        out = {}
        for k in {x for x in ks}:
            for sid in (self.cl[k]["segs"] if k in self.cl else []):
                lab = self._label(sid)
                if sid != skip and self.told.get(sid) != lab:
                    out[sid] = lab
                    self.told[sid] = lab
        return out

    def _db(self, k: str) -> float | None:
        c = self.cl[k]
        return c["db_sum"] / c["db_w"] if c["db_w"] > 0 else None

    def _faint_for(self, k: str, db: float | None) -> bool:
        """The line is much fainter (or much louder) than cluster k usually is: probably someone else."""
        ref = self._db(k)
        return db is not None and ref is not None and abs(db - ref) >= self.FAINT_DB

    def _add_line(self, k: str, sid: str, dur: float, db: float | None) -> None:
        c = self.cl[k]
        c["segs"].append(sid)
        c["n"] += 1
        if db is not None:
            c["db_sum"] += db * dur
            c["db_w"] += dur

    def _thr(self, speech: float) -> float | None:
        if speech < self.KNOWN_MIN_S:
            return None
        return self.KNOWN if speech >= 8.0 else self.KNOWN_EARLY

    def _recognise(self, k: str) -> set[str]:
        """Name cluster k from the bank (unless the user named it). Returns the clusters touched."""
        c = self.cl[k]
        if c["by"] == "user" and c["name"] and c["stored"] and c["name"] not in self.bank.people():
            c["name"], c["by"], c["score"], c["stored"] = None, None, 0.0, 0.0   # forgotten (bank.remove) since
        if c["by"] == "user":
            sc = self.bank.scores(self._cent(k)).get(c["name"]) if c["speech"] > 0 else None
            c["score"] = round(sc, 3) if sc is not None else 0.0
            return set()
        thr = self._thr(c["speech"])
        name, score, margin = self.bank.match(self._cent(k)) if thr is not None else (None, 0.0, 0.0)
        before = c["name"]
        if name is not None and score >= thr and margin >= self.MARGIN:
            c["name"], c["by"], c["score"] = name, "voice", round(score, 3)
        elif c["by"] == "voice":
            keep = self.bank.scores(self._cent(k)).get(c["name"], 0.0)
            if thr is None or keep < thr - self.KNOWN_DROP:
                c["name"], c["by"], c["score"] = None, None, 0.0
            else:
                c["score"] = round(keep, 3)
        touched = {k} if c["name"] != before else set()
        if c["name"]:
            touched |= self._merge_same_name(k)
        return touched

    def _merge_same_name(self, k: str) -> set[str]:
        name = self.cl[k]["name"]
        same = [j for j in self.cl if j != k and self.cl[j]["name"] == name]
        if not same:
            return set()
        group = [k] + same
        # keep the user's cluster, else the one with the most speech
        keep = max(group, key=lambda j: (self.cl[j]["by"] == "user", self.cl[j]["speech"], -int(j[1:])))
        for j in group:
            if j != keep:
                self._merge(j, keep)
        return {keep}

    def _merge(self, src: str, dst: str) -> None:
        a, b = self.cl[src], self.cl[dst]
        b["sum"] = b["sum"] + a["sum"]
        b["speech"] += a["speech"]
        b["n"] += a["n"]
        b["db_sum"] += a["db_sum"]
        b["db_w"] += a["db_w"]
        for sid in a["segs"]:
            self.segs[sid]["k"] = dst
        b["segs"] += a["segs"]
        if b["name"] is None and a["name"]:
            b["name"], b["by"], b["score"] = a["name"], a["by"], a["score"]
        del self.cl[src]
        self.alias[src] = dst

    def _merge_close(self, k: str) -> tuple[str, set[str]]:
        """Merge cluster k with clusters whose mean voices agree. Returns (k's id afterwards, clusters touched)."""
        touched = set()
        while k in self.cl and self.cl[k]["speech"] >= self.MERGE_MIN_S:
            c = self._cent(k)
            best, bs = None, self.MERGE
            for j, o in self.cl.items():
                if j == k or o["speech"] < self.MERGE_MIN_S:
                    continue
                if o["name"] and self.cl[k]["name"] and o["name"] != self.cl[k]["name"]:
                    continue
                if o["bg"] != self.cl[k]["bg"]:   # the user put one of them in the background
                    continue
                if self._faint_for(j, self._db(k)):   # one is much fainter: another place in the room
                    continue
                s = float(self._cent(j) @ c)
                if s >= bs:
                    best, bs = j, s
            if best is None:
                break
            keep, drop = sorted([k, best], key=lambda j: (self.cl[j]["by"] != "user", -self.cl[j]["speech"]))
            self._merge(drop, keep)
            touched.add(keep)
            k = keep
        return k, touched

    def _maybe_store(self, k: str) -> None:
        c = self.cl[k]
        if c["by"] != "user" or not c["name"] or c["speech"] < self.STORE_S:
            return
        if c["stored"] and c["speech"] < c["stored"] * self.RESTORE_X:
            return
        self.bank.add(c["name"], self._cent(k), meeting=self.session_id, minutes=c["speech"] / 60,
                      segments=len(c["segs"]))
        c["stored"] = c["speech"]

    def _result(self, sid: str, score: float, changed: dict) -> dict:
        k, name = self._label(sid)
        self.told[sid] = (k, name)
        return {"spk": k, "name": name or None, "known": bool(name), "score": round(float(score), 3),
                "background": bool(k and self.cl[k]["bg"]), "changed": changed}

    # -- API
    def assign(self, seg_id: str, samples: np.ndarray, source: str, start: float, end: float,
               db: float | None = None) -> dict:
        """Label one transcript line (db: its loudness in dBFS; measured here when not given). Returns
        {"spk": "k1" | "", "name": str | None, "known": bool, "score": float, "background": bool,
         "changed": {seg_id: (spk, name)}}
        "background": the line's cluster is marked as background (set_background). "changed" lists earlier lines
        whose label changed with this one (a cluster was merged or recognised): the caller should update them too."""
        dur = len(samples) / RATE if samples is not None else max(0.0, end - start)
        if db is None and samples is not None and len(samples):
            db = loudness(samples)
        vec = halves = None
        if dur >= self.MIN_LINE_S and available():
            if dur >= self.SPLIT_S:
                h = len(samples) // 2
                halves = (embed(samples[:h], self.MAX_EMB_S / 2), embed(samples[h:], self.MAX_EMB_S / 2))
                vec = unit(halves[0] + halves[1])
            else:
                vec = embed(samples, self.MAX_EMB_S)
        return self.assign_vec(seg_id, vec, dur, source, start, end, db, halves)

    def assign_vec(self, seg_id: str, vec: np.ndarray | None, dur: float, source: str, start: float,
                   end: float, db: float | None = None, halves: tuple | None = None) -> dict:
        """assign() with the embedding already computed (vec None: too short / no model; halves: the embeddings of
        the line's two halves, for lines of >= SPLIT_S)."""
        with self.lock:
            if seg_id in self.segs:          # assigned before (a retry): give the same answer
                return self._result(seg_id, self.segs[seg_id]["score"], {})
            prev = self.segs.get(self.last.get(source, ""))
            prev_k = self._resolve(prev["k"]) if prev and prev["k"] and start - prev["end"] < self.FOLLOW_GAP_S else ""
            self.last[source] = seg_id
            db = None if db is None or not np.isfinite(db) else round(float(db), 1)
            seg = {"k": "", "src": source, "start": float(start), "end": float(end), "score": 0.0, "db": db}
            self.segs[seg_id] = seg
            if vec is None:
                if prev_k in self.cl and not self._faint_for(prev_k, db):
                    seg["k"] = prev_k
                    self._add_line(prev_k, seg_id, dur, db)
                return self._result(seg_id, 0.0, {})
            v = unit(vec)
            w = min(dur, self.MAX_EMB_S)
            ks = list(self.cl)
            mixed = halves is not None and float(unit(halves[0]) @ unit(halves[1])) < self.MIXED
            S = np.array([float(self._cent(j) @ v) for j in ks]) if ks else np.zeros(0)
            bi = int(np.argmax(S)) if len(S) else -1
            best, bs = (ks[bi], float(S[bi])) if bi >= 0 else (None, -1.0)
            join = self.JOIN_LONG if dur >= 3.0 else self.JOIN_SHORT
            if best is not None and self._faint_for(best, db):
                join += self.FAINT_JOIN
            if best is not None and bs >= join:
                k = best
            elif not mixed and ((bs < self.NEW and dur >= self.NEW_MIN_S) or dur >= self.NEW_LONG_S):
                k = self._new_cluster()
                bs = 0.0
            else:
                k = ""
            seg["k"], seg["score"] = k, round(max(bs, 0.0), 3)
            if not k:
                return self._result(seg_id, max(bs, 0.0), {})
            c = self.cl[k]
            self._add_line(k, seg_id, dur, db)
            if mixed:   # two speakers in one line: labelled, but it does not change the cluster's voice
                seg["mixed"] = True
                return self._result(seg_id, bs, {})
            c["sum"] = c["sum"] + w * v
            c["speech"] += w
            touched = self._recognise(k)
            k = self._resolve(k)
            k, t2 = self._merge_close(k)
            touched |= t2
            if k in self.cl:
                touched |= self._recognise(k)
                k = self._resolve(k)
                self._maybe_store(k)
            changed = self._changes([self._resolve(j) for j in touched], skip=seg_id)
            return self._result(seg_id, bs, changed)

    def name(self, spk: str, name: str) -> list[str]:
        """The user says cluster spk is `name` (empty: not named). Stores the voice in the bank once the cluster has
        >= STORE_S of speech, merges other clusters of the same person. Returns the ids of lines whose label
        changed; get each one's new label with label(seg_id)."""
        name = (name or "").strip()
        with self.lock:
            k = self._resolve(spk)
            if k not in self.cl:
                return []
            c = self.cl[k]
            if c["by"] == "user" and c["name"] and c["name"] != name and c["stored"]:
                self.bank.remove(c["name"], meeting=self.session_id)   # that tag was wrong: drop its stored voice
            if not name:   # "not this person": keep it unnamed (no recognition from the bank either)
                c["name"], c["by"], c["score"], c["stored"] = None, "user", 0.0, 0.0
                return list(self._changes([k]))
            if c["name"] != name or c["by"] != "user":
                c["stored"] = 0.0
            c["name"], c["by"] = name, "user"
            touched = {k}
            self._maybe_store(k)
            # clusters that are this person: named so, or matching the voice now stored
            touched |= self._merge_same_name(k)
            k = self._resolve(k)
            for j in list(self.cl):
                if j in self.cl and j != k and self.cl[j]["by"] != "user":
                    touched |= self._recognise(j)
            k = self._resolve(k)
            k, t2 = self._merge_close(k)
            touched |= t2
            self._recognise(k)
            return list(self._changes([self._resolve(j) for j in touched if self._resolve(j) in self.cl] + [k]))

    def set_background(self, spk: str, background: bool = True) -> list[str]:
        """The user says cluster spk is (not) background talk, e.g. other people nearby. Its later lines stay in it
        as usual. Returns the ids of its lines, for the caller to mark them (un)bg."""
        with self.lock:
            k = self._resolve(spk)
            if k not in self.cl:
                return []
            self.cl[k]["bg"] = bool(background)
            return list(self.cl[k]["segs"])

    def forget(self, name: str) -> dict[str, tuple[str, str]]:
        """Remove name's voices from the bank and the name from this session's clusters (also a tag whose voice is
        not stored yet). Returns relabel_all()."""
        with self.lock:
            self.bank.remove(name)
            for c in self.cl.values():
                if c["name"] == name:
                    c["name"], c["by"], c["score"], c["stored"] = None, None, 0.0, 0.0
            return self.relabel_all()

    def relabel_all(self) -> dict[str, tuple[str, str]]:
        """Recheck every cluster against the bank (after it changed). Returns seg_id -> (spk, name) for every line
        (name "" when unnamed); apply the ones that differ from what the session shows."""
        with self.lock:
            for k in list(self.cl):
                if k in self.cl:
                    self._recognise(k)
            self.told = {sid: self._label(sid) for sid in self.segs}
            return dict(self.told)

    def label(self, seg_id: str) -> tuple[str, str]:
        with self.lock:
            if seg_id not in self.segs:
                return "", ""
            lab = self._label(seg_id)
            self.told[seg_id] = lab
            return lab

    def clusters(self) -> dict:
        """For Session.speakers: cluster id -> {"name", "known", "score", "n", "speech", "by", "background", "db"}.
        speech = seconds of embedded speech; by = "user" | "voice" | None (who named it); db = mean loudness (dBFS)."""
        with self.lock:
            return {k: {"name": c["name"], "known": bool(c["name"]), "score": c["score"], "n": c["n"],
                        "speech": round(c["speech"], 1), "by": c["by"], "background": c["bg"],
                        "db": None if self._db(k) is None else round(self._db(k), 1)} for k, c in self.cl.items()}

    # -- persistence
    def state(self) -> dict:
        with self.lock:
            return {"version": 1, "session": self.session_id, "next": self.next, "alias": dict(self.alias),
                    "last": dict(self.last),
                    "clusters": {k: {"sum": [round(float(x), 6) for x in c["sum"]], "speech": round(c["speech"], 3),
                                     "n": c["n"], "name": c["name"], "by": c["by"], "score": c["score"],
                                     "stored": c["stored"], "background": c["bg"], "db_sum": round(c["db_sum"], 2),
                                     "db_w": round(c["db_w"], 3), "segs": list(c["segs"])} for k, c in self.cl.items()},
                    "segs": {sid: [s["k"], s["src"], s["start"], s["end"], s["score"], s["db"]]
                             for sid, s in self.segs.items()}}

    @classmethod
    def from_state(cls, bank: VoiceBank, state: dict, session_id: str | None = None) -> "SpeakerTracker":
        t = cls(bank, session_id or state.get("session", ""))
        t.next = int(state.get("next", 1))
        t.alias = dict(state.get("alias", {}))
        t.last = dict(state.get("last", {}))
        for k, c in state.get("clusters", {}).items():
            t.cl[k] = {"sum": np.array(c["sum"], dtype=np.float32), "speech": float(c["speech"]), "n": int(c["n"]),
                       "name": c.get("name"), "by": c.get("by"), "score": float(c.get("score", 0.0)),
                       "stored": float(c.get("stored", 0.0)), "segs": list(c.get("segs", [])),
                       "bg": bool(c.get("background", False)), "db_sum": float(c.get("db_sum", 0.0)),
                       "db_w": float(c.get("db_w", 0.0))}
        for sid, row in state.get("segs", {}).items():
            k, src, a, b, sc = row[:5]
            t.segs[sid] = {"k": k, "src": src, "start": a, "end": b, "score": sc, "db": row[5] if len(row) > 5 else None}
        t.told = {sid: t._label(sid) for sid in t.segs}
        return t

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(self.state(), ensure_ascii=False))
        os.replace(tmp, path)

    @classmethod
    def load(cls, bank: VoiceBank, path: Path, session_id: str | None = None) -> "SpeakerTracker":
        """The tracker saved at path, or a new one if there is none."""
        try:
            return cls.from_state(bank, json.loads(Path(path).read_text()), session_id)
        except (OSError, ValueError, KeyError, TypeError):
            return cls(bank, session_id or Path(path).parent.name)
