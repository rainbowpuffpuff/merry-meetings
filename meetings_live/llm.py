"""The model services (config.PROVIDERS: MetaCentrum, then Aurum, ... ), OpenAI-style chat completions.
The local proxies add the keys. The first service that answers is used; when it stops answering, the next one takes
over (checked again every 30 s). Callers ask for a role, "deep" or "fast", and get that service's model for it.
Each service has its own limit of requests at once.
chat() returns the whole answer; stream() yields the answer as it is written (the model's reasoning is skipped)."""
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
    def __init__(self, providers: list | None = None):
        self.providers = providers or config.PROVIDERS
        self._sems = {p["name"]: asyncio.Semaphore(int(p.get("concurrency", 3))) for p in self.providers}
        self._checked = 0.0
        self.active: dict | None = None
        self.reachable = False
        self.busy = 0
        self._http: aiohttp.ClientSession | None = None

    @property
    def name(self) -> str:
        return self.active["name"] if self.active else ""

    def model(self, role: str) -> str:
        return (self.active or {}).get(role, role)

    async def http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession()
        return self._http

    async def close(self) -> None:
        if self._http and not self._http.closed:
            await self._http.close()

    async def _ping(self, p: dict) -> bool:
        try:
            s = await self.http()
            async with s.get(f"{p['url']}/models", timeout=aiohttp.ClientTimeout(total=6)) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            return False

    async def check(self, force: bool = False) -> bool:
        """Pick the first service that answers (the current one first, so a working service isn't dropped)."""
        if not force and time.time() - self._checked < 30:
            return self.reachable
        self._checked = time.time()
        order = ([self.active] if self.active else []) + [p for p in self.providers if p is not self.active]
        if self.active and self.active is not self.providers[0]:   # try to go back to the preferred one
            order = list(self.providers)
        for p in order:
            if await self._ping(p):
                self.active, self.reachable = p, True
                return True
        self.active, self.reachable = None, False
        return False

    @staticmethod
    def _body(name: str, messages: list, effort: str, max_tokens: int, think: int) -> dict:
        # the thinking budget must leave room for the answer itself
        return {"model": name, "messages": messages, "max_tokens": max_tokens, "reasoning_effort": effort,
                "thinking_token_budget": max(64, min(think, max_tokens - 1000 if max_tokens > 2000 else max_tokens // 2))}

    async def chat(self, messages: list, model: str = "deep", effort: str = "medium",
                   max_tokens: int = 8000, think: int = 3000, timeout: float = 900) -> str:
        """model: "deep" or "fast" (or a model id of the active service)."""
        for attempt in range(2):
            if self.active is None and not await self.check(force=True):
                raise LLMError("no model service answers (" + ", ".join(p["name"] for p in self.providers) + ")")
            p = self.active
            name = p.get(model, model)
            body = self._body(name, messages, effort, max_tokens, think)
            async with self._sems[p["name"]]:
                self.busy += 1
                try:
                    s = await self.http()
                    async with s.post(f"{p['url']}/chat/completions", json=body,
                                      timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                        text = await r.text()
                        if r.status != 200:
                            raise LLMError(f"{p['name']} {name}: HTTP {r.status} {text[:300]}")
                        data = json.loads(text)
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                    self.active, self.reachable = None, False      # next call (or the retry) finds another service
                    if attempt == 0 and not isinstance(exc, asyncio.TimeoutError):
                        continue
                    raise LLMError(f"{p['name']} {name}: {type(exc).__name__} {exc}") from exc
                finally:
                    self.busy -= 1
            self.reachable = True
            choice = data["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            if not content:
                raise LLMError(f"{p['name']} {name}: empty answer (finish_reason {choice.get('finish_reason')})")
            return content
        raise LLMError("no model service answers")

    async def stream(self, messages: list, model: str = "fast", effort: str = "low", max_tokens: int = 1500,
                     think: int = 300, timeout: float = 120, stats: dict | None = None):
        """An async generator of the answer's content deltas (reasoning deltas are skipped), with the same service
        choice as chat(). It moves to the next service only when the first one fails before writing anything.
        stats (optional) gets "service", "model", "first" (s to the first content delta), "total" (s) and
        "reasoning_chars"."""
        for attempt in range(2):
            if self.active is None and not await self.check(force=True):
                raise LLMError("no model service answers (" + ", ".join(p["name"] for p in self.providers) + ")")
            p = self.active
            name = p.get(model, model)
            body = dict(self._body(name, messages, effort, max_tokens, think), stream=True)
            got, t0, finish = False, time.time(), None
            if stats is not None:
                stats.update(service=p["name"], model=name, first=None, total=None, reasoning_chars=0)
            async with self._sems[p["name"]]:
                self.busy += 1
                try:
                    s = await self.http()
                    async with s.post(f"{p['url']}/chat/completions", json=body,
                                      timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                        if r.status != 200:
                            raise LLMError(f"{p['name']} {name}: HTTP {r.status} {(await r.text())[:300]}")
                        async for raw in r.content:
                            line = raw.decode("utf-8", "replace").strip()
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            try:
                                d = json.loads(data)
                            except ValueError:
                                continue
                            if d.get("error"):
                                raise LLMError(f"{p['name']} {name}: {str(d['error'])[:300]}")
                            for ch in d.get("choices") or []:
                                finish = ch.get("finish_reason") or finish
                                delta = ch.get("delta") or {}
                                if stats is not None:
                                    stats["reasoning_chars"] += len(delta.get("reasoning_content") or
                                                                    delta.get("reasoning") or "")
                                text = delta.get("content")
                                if text:
                                    if not got and stats is not None:
                                        stats["first"] = round(time.time() - t0, 2)
                                    got = True
                                    yield text
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                    self.active, self.reachable = None, False
                    if attempt == 0 and not got and not isinstance(exc, asyncio.TimeoutError):
                        continue
                    raise LLMError(f"{p['name']} {name}: {type(exc).__name__} {exc}") from exc
                finally:
                    self.busy -= 1
                    if stats is not None:
                        stats["total"] = round(time.time() - t0, 2)
            self.reachable = True
            if not got:
                raise LLMError(f"{p['name']} {name}: empty answer (finish_reason {finish})")
            return
        raise LLMError("no model service answers")


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def parse_json(text: str):
    """The first JSON object in a model's answer (it may be wrapped in a code fence or prose)."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    cand = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(cand)
    except ValueError:
        pass
    try:   # an object followed by more text or a second object: take the first
        return json.JSONDecoder().raw_decode(cand)[0]
    except ValueError:
        # common slip: trailing commas
        return json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
