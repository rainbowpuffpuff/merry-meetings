"""AurumLLM (institute) through the local proxy at 127.0.0.1:18780, OpenAI-style chat completions. The proxy adds the key.
AurumLLM is shared, so at most LLM_CONCURRENCY requests run at once. It needs the institute network or the VPN."""
from __future__ import annotations

import asyncio
import base64
import json
import re
import time

import aiohttp

from . import config


class LLMError(Exception):
    pass


class LLM:
    def __init__(self):
        self._sem = asyncio.Semaphore(config.LLM_CONCURRENCY)
        self._checked = 0.0
        self.reachable = False
        self.busy = 0
        self._http: aiohttp.ClientSession | None = None

    async def http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession()
        return self._http

    async def close(self) -> None:
        if self._http and not self._http.closed:
            await self._http.close()

    async def check(self, force: bool = False) -> bool:
        if not force and time.time() - self._checked < 30:
            return self.reachable
        self._checked = time.time()
        try:
            s = await self.http()
            async with s.get(f"{config.LLM_URL}/models", timeout=aiohttp.ClientTimeout(total=6)) as r:
                self.reachable = r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            self.reachable = False
        return self.reachable

    async def chat(self, messages: list, model: str = config.MODEL_DEEP, effort: str = "medium",
                   max_tokens: int = 8000, think: int = 3000, timeout: float = 900) -> str:
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "reasoning_effort": effort,
                "thinking_token_budget": min(think, max_tokens - 1000)}
        async with self._sem:
            self.busy += 1
            try:
                s = await self.http()
                async with s.post(f"{config.LLM_URL}/chat/completions", json=body,
                                  timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                    text = await r.text()
                    if r.status != 200:
                        raise LLMError(f"{model}: HTTP {r.status} {text[:300]}")
                    data = json.loads(text)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                self.reachable = False
                raise LLMError(f"{model}: {type(exc).__name__} {exc}") from exc
            finally:
                self.busy -= 1
        self.reachable = True
        choice = data["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        if not content:
            raise LLMError(f"{model}: empty answer (finish_reason {choice.get('finish_reason')})")
        return content


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def parse_json(text: str):
    """The first JSON object in a model's answer (it may be wrapped in a code fence or prose)."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    cand = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(cand)
    except ValueError:
        # common slip: trailing commas
        return json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
