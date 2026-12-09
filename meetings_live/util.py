"""Small helpers: atomic JSON, a WAV file that can be played while it grows, time formatting."""
from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path


def write_json(path: Path, data) -> None:
    """Replace path atomically (temp file in the same folder, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a"):
        os.utime(path, None)


def clock(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


class GrowingWav:
    """16-bit mono PCM WAV that is written while it grows. The header is rewritten from time to time, so the part
    written so far can be played. write_at() places audio at a sample offset and fills a gap with silence."""

    def __init__(self, path: Path, rate: int = 16000):
        self.path, self.rate, self.n = path, rate, 0
        self._lock = threading.Lock()
        self.f = open(path, "w+b")
        self._header()

    def _header(self) -> None:
        data = self.n * 2
        self.f.seek(0)
        self.f.write(b"RIFF" + struct.pack("<I", 36 + data) + b"WAVE" + b"fmt " +
                     struct.pack("<IHHIIHH", 16, 1, 1, self.rate, self.rate * 2, 2, 16) + b"data" + struct.pack("<I", data))
        self.f.seek(44 + data)

    def append(self, pcm: bytes) -> None:
        with self._lock:
            self.f.seek(44 + self.n * 2)
            self.f.write(pcm)
            self.n += len(pcm) // 2

    def write_at(self, sample: int, pcm: bytes) -> None:
        with self._lock:
            sample = max(0, sample)
            if sample > self.n:   # a gap: silence up to the new audio
                self.f.seek(44 + self.n * 2)
                gap = sample - self.n
                while gap:
                    k = min(gap, 16000 * 10)
                    self.f.write(b"\0\0" * k)
                    gap -= k
                self.n = sample
            self.f.seek(44 + sample * 2)
            self.f.write(pcm)
            self.n = max(self.n, sample + len(pcm) // 2)

    def refresh(self) -> None:
        with self._lock:
            self._header()
            self.f.flush()

    def close(self) -> None:
        with self._lock:
            if not self.f.closed:
                self._header()
                self.f.close()

    @property
    def seconds(self) -> float:
        return self.n / self.rate
