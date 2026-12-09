"""The presenter's own answer, live: listens on the laptop mic while the stage demo waits for them (the purple dot),
transcribes with Parakeet and sends the words to the demo server, local or the cloud. They appear as they speak, as
the "Me" line; the script goes on after the answer (or on →).

  .venv/bin/python stage/ear.py                         # both: the Better Stack copy and the laptop's own server
  .venv/bin/python stage/ear.py --base http://127.0.0.1:8790   # one server only
  .venv/bin/python stage/ear.py --wav answer.wav        # a test: the file instead of the mic, at the next cue
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
import wave
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from meetings_live.asr import LiveASR          # noqa: E402
from meetings_live.audio import LaptopMic      # noqa: E402

CLOUD = "https://meetings-live-direct.onbetterstack.com"
RATE = 16000


class Ear:
    def __init__(self, bases: list[str], token: str, wav: Path | None):
        self.bases, self.token, self.wav = [b.rstrip("/") for b in bases], token, wav
        self.base = self.bases[0]   # the server whose demo waits for the presenter
        self.loop: asyncio.AbstractEventLoop | None = None
        self.http: aiohttp.ClientSession | None = None
        self.listening = False
        self.sample = 0
        self.last_partial = ""
        self.asr = LiveASR(self._segment, self._partial)
        self.asr.partials = True

    # -------------------------------------------------------------- ASR thread -> server
    def _send(self, text: str, final: bool) -> None:   # in order: a late partial must not undo a finished line
        if self.loop:
            self.loop.call_soon_threadsafe(self.outbox.put_nowait, (text, final))

    async def sender(self) -> None:
        while True:
            text, final = await self.outbox.get()
            await self.post(text, final)

    def _partial(self, text: str, start: float) -> None:
        text = " ".join(text.split())
        if text != self.last_partial:
            self.last_partial = text
            self._send(text, False)

    def _segment(self, raw: dict) -> None:
        self.last_partial = ""
        text = " ".join(str(raw.get("text") or "").split())
        if text:
            print(f"  heard: {text}", flush=True)
            self._send(text, True)

    async def post(self, text: str, final: bool) -> None:
        try:
            async with self.http.post(self.base + "/api/demo/me", json={"text": text, "final": final},
                                      headers=self.headers(), timeout=aiohttp.ClientTimeout(total=5)) as r:
                await r.read()
        except Exception as exc:
            print(f"  send failed: {exc}", flush=True)

    def headers(self, base: str | None = None) -> dict:
        local = (base or self.base).startswith(("http://127.0.0.1", "http://localhost"))
        return {"X-Token": self.token} if self.token and not local else {}

    async def waiting_at(self, base: str) -> bool | None:
        try:
            async with self.http.get(base + "/api/demo", headers=self.headers(base),
                                     timeout=aiohttp.ClientTimeout(total=4)) as r:
                return bool((await r.json()).get("waiting")) if r.status == 200 else False
        except Exception:
            return None   # a dropped poll changes nothing

    # -------------------------------------------------------------- mic thread
    def _pcm(self, pcm: bytes) -> None:
        if self.listening:
            self.asr.feed(pcm, self.sample)
        self.sample += len(pcm) // 2

    def _play_wav(self) -> None:
        with wave.open(str(self.wav)) as w:
            assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono s16"
            data = w.readframes(w.getnframes())
        step = RATE // 10 * 2
        for k in range(0, len(data), step):
            self._pcm(data[k:k + step])
            time.sleep(0.1)
        self._pcm(b"\0" * RATE * 2)   # a second of quiet: the sentence ends

    # -------------------------------------------------------------- main
    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.outbox: asyncio.Queue = asyncio.Queue()
        print("loading the speech model…", flush=True)
        await self.loop.run_in_executor(None, self.asr.load)
        self.asr.start()
        mic = None
        if self.wav is None:
            mic = LaptopMic(self._pcm)
            mic.start()
        async with aiohttp.ClientSession() as self.http:
            print(f"ready: listening at each cue of {', '.join(self.bases)}", flush=True)
            sender = asyncio.create_task(self.sender())
            was = False
            while True:
                if was:
                    w = await self.waiting_at(self.base)
                    waiting = was if w is None else w
                else:
                    states = await asyncio.gather(*(self.waiting_at(b) for b in self.bases))
                    hit = next((b for b, w in zip(self.bases, states) if w), None)
                    waiting = hit is not None
                    if hit:
                        self.base = hit
                if waiting and not was:
                    await asyncio.sleep(0.3)   # the end of Lenka's question, still in the room
                    self.asr.restart_at(self.sample)
                    self.listening = True
                    print(f"cue: listening for {self.base}", flush=True)
                    if self.wav is not None:
                        threading.Thread(target=self._play_wav, daemon=True).start()
                elif was and not waiting:
                    self.listening = False
                    self.asr.restart_at(self.sample)   # the sentence they were finishing goes out now
                    print("cue over", flush=True)
                was = waiting
                await asyncio.sleep(0.25)
        if mic:
            mic.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", action="append", help=f"a demo server (repeatable); default: {CLOUD} and the laptop's own")
    ap.add_argument("--token-file", type=Path, default=ROOT / "deploy" / "data" / "config" / "token")
    ap.add_argument("--wav", type=Path, help="test: send this 16 kHz mono WAV at the next cue instead of the mic")
    a = ap.parse_args()
    bases = a.base or [CLOUD, "http://127.0.0.1:8790"]
    token = a.token_file.read_text().strip() if a.token_file.is_file() else ""
    try:
        asyncio.run(Ear(bases, token, a.wav).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
