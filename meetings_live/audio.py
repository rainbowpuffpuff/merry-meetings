"""The laptop microphone: 16 kHz mono s16 from the default PipeWire/PulseAudio source."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

import numpy as np

CHUNK = 3200  # bytes = 100 ms at 16 kHz s16 mono


def _command() -> list:
    if shutil.which("parecord"):
        return ["parecord", "--raw", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=100"]
    if shutil.which("arecord"):
        return ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"]
    raise RuntimeError("no recorder found (parecord or arecord)")


class LaptopMic:
    """Calls on_pcm(bytes) for every 100 ms of audio, from its own thread. Restarts the recorder if it dies."""

    def __init__(self, on_pcm):
        self.on_pcm = on_pcm
        self.level = 0.0
        self.live = False
        self.error = ""
        self._stop = threading.Event()
        self._proc = None
        self._thread = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="laptop-mic", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        p = self._proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
        if self._thread:
            self._thread.join(timeout=3)
        self.live = False

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(_command(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except (OSError, RuntimeError) as exc:
                self.error = str(exc)
                return
            self.live, self.error = True, ""
            out = self._proc.stdout
            while not self._stop.is_set():
                buf = out.read(CHUNK)
                if not buf:
                    break
                if len(buf) % 2:
                    buf = buf[:-1]
                x = np.frombuffer(buf, dtype=np.int16)
                peak = float(np.abs(x).max()) / 32768 if len(x) else 0.0
                self.level = max(peak, self.level * 0.8)
                self.on_pcm(buf)
            self.live = False
            if self._proc.poll() is None:
                self._proc.terminate()
            if not self._stop.is_set():   # the recorder died: try again
                self.error = "microphone stopped; restarting"
                time.sleep(backoff)
                backoff = min(backoff * 2, 5)
