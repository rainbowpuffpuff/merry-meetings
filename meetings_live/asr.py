"""Live transcription: Silero VAD cuts the stream at pauses (at most ~14 s per piece), Parakeet v2 (sherpa-onnx)
transcribes each piece once. While someone is still speaking, the piece so far is transcribed about every 1.2 s for
the 'partial' line. Runs in its own thread; costs about 1 % of the CPU on speech."""
from __future__ import annotations

import os
import queue
import threading

import numpy as np

from . import config

MAX_PIECE_S = 14.0
PARTIAL_EVERY_S = 1.2
_RECOGNIZER = None
_DECODE = threading.Lock()   # one recognizer shared by every stream's transcriber


def unload() -> None:
    """Free the model's memory (e.g. some minutes after a session)."""
    global _RECOGNIZER
    _RECOGNIZER = None


class LiveASR:
    def __init__(self, on_segment, on_partial):
        """on_segment(dict) and on_partial(text, start_s) are called from the ASR thread."""
        self.on_segment, self.on_partial = on_segment, on_partial
        self.rec = None
        self.vad = None
        self.ready = False
        self.error = ""
        self.partials = True
        self.lag_s = 0.0
        self._q: queue.Queue = queue.Queue()
        self._thread = None
        self._base = 0          # absolute sample index where the VAD stream started
        self._fed = 0           # samples given to the VAD since the base
        self._last_partial = 0

    # ---------------------------------------------------------------- setup
    def load(self) -> None:
        import sherpa_onnx
        global _RECOGNIZER
        if _RECOGNIZER is None:   # ~2 s and ~1 GB; kept for the next session
            d = config.PARAKEET_DIR
            pick = lambda p: str(d / next(x for x in sorted(os.listdir(d)) if x.startswith(p) and x.endswith(".onnx")))  # noqa: E731
            _RECOGNIZER = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"), tokens=str(d / "tokens.txt"),
                num_threads=config.ASR_THREADS, model_type="nemo_transducer")
        self.rec = _RECOGNIZER
        self._sherpa = sherpa_onnx
        self.vad = self._new_vad()
        self.ready = True

    def _new_vad(self):
        cfg = self._sherpa.VadModelConfig()
        cfg.silero_vad.model = str(config.VAD_MODEL)
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_silence_duration = 0.45
        cfg.silero_vad.min_speech_duration = 0.25
        cfg.silero_vad.max_speech_duration = MAX_PIECE_S
        cfg.sample_rate = config.RATE
        return self._sherpa.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="asr", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- input
    def feed(self, pcm: bytes, sample: int) -> None:
        """pcm: s16 mono 16 kHz; sample: absolute sample index (session time × 16000) of its first sample."""
        self._q.put(("audio", pcm, sample))

    def restart_at(self, sample: int) -> None:
        """Start a new stream (e.g. the audio source changed): flush what was said, then continue from sample."""
        self._q.put(("restart", b"", sample))

    def finish(self) -> None:
        """Transcribe what is left and stop the thread."""
        self._q.put(("finish", b"", 0))
        if self._thread:
            self._thread.join(timeout=60)

    # ---------------------------------------------------------------- work
    def _decode(self, samples: np.ndarray):
        with _DECODE:
            s = self.rec.create_stream()
            s.accept_waveform(config.RATE, samples)
            self.rec.decode_stream(s)
            return s.result

    def _emit(self, start: int, samples: np.ndarray) -> None:
        if len(samples) < config.RATE * 0.2:
            return
        r = self._decode(samples)
        text = r.text.strip()
        if not text:
            return
        t0 = (self._base + start) / config.RATE
        lp = list(r.ys_log_probs) if len(getattr(r, "ys_log_probs", [])) == len(r.tokens) else []
        self.on_segment({"start": round(t0, 3), "end": round(t0 + len(samples) / config.RATE, 3), "text": text,
                         "tokens": list(r.tokens), "times": [round(t0 + x, 3) for x in r.timestamps],
                         "logp": [round(x, 4) for x in lp], "samples": samples})

    def _drain(self) -> None:
        while not self.vad.empty():
            seg = self.vad.front
            # copy before pop(): front is a view into the VAD's queue, and pop() frees it
            start, samples = int(seg.start), np.array(seg.samples, dtype=np.float32)
            self.vad.pop()
            try:
                self._emit(start, samples)
            except Exception as exc:  # one bad piece must not stop the transcript
                self.error = f"transcription error: {exc}"
        self.on_partial("", 0.0)

    def _run(self) -> None:
        while True:
            kind, pcm, sample = self._q.get()
            if kind == "finish":
                self.vad.flush()
                self._drain()
                return
            if kind == "restart":
                self.vad.flush()
                self._drain()
                self.vad = self._new_vad()
                self._base, self._fed, self._last_partial = sample, 0, 0
                continue
            if self._fed == 0:
                self._base = sample
            else:
                gap = sample - (self._base + self._fed)
                if 0 < gap <= config.RATE * 30:   # a short dropout (e.g. the phone reconnecting): feed silence
                    self._accept(np.zeros(gap, dtype=np.float32), partials=False)
                elif gap > 0:                     # a long gap: start a new stream there
                    self.vad.flush()
                    self._drain()
                    self.vad = self._new_vad()
                    self._base, self._fed, self._last_partial = sample, 0, 0
                elif gap < 0:                     # audio sent again (the phone resends what wasn't confirmed):
                    pcm = pcm[-gap * 2:]          # keep only the part not transcribed yet
                    if not pcm:
                        continue
            self._accept(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768)
            self.lag_s = self._q.qsize() * 0.1

    def _accept(self, x: np.ndarray, partials: bool = True) -> None:
        """Give audio to the VAD in 100 ms slices: Silero VAD in sherpa-onnx loses speech when handed seconds at once."""
        step = config.RATE // 10
        for i in range(0, len(x), step):
            piece = x[i:i + step]
            self.vad.accept_waveform(piece)
            self._fed += len(piece)
            if not self.vad.empty():
                self._drain()
            elif (partials and self.partials and self._q.qsize() < 10 and self.vad.is_speech_detected()
                  and self._fed - self._last_partial >= PARTIAL_EVERY_S * config.RATE):
                self._last_partial = self._fed
                cur = self.vad.current_segment
                n = len(cur.samples) if cur is not None and cur.start >= 0 else 0
                if n > config.RATE * 0.8:
                    try:
                        r = self._decode(np.asarray(cur.samples, dtype=np.float32))
                        self.on_partial(r.text.strip(), (self._base + cur.start) / config.RATE)
                    except Exception:
                        pass
