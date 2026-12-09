"""A tailnet-only relay to the laptop's model proxy, for a Meetings Live server running elsewhere (the cloud demo).

The e-INFRA/MetaCentrum proxy on this laptop listens on 127.0.0.1 and holds the API key. The relay listens on the
laptop's Tailscale address and forwards /v1/... to it, so the key never leaves the laptop. Every request must come
from an allowed tailnet address AND carry the shared relay token; everything else gets 403. Streaming answers
(server-sent events) are passed through as they arrive.

  python -m meetings_live.relay [--listen 100.x.y.z:18791] [--allow 100.a.b.c,...] [--upstream http://127.0.0.1:18790]

Environment: MEETINGS_LIVE_RELAY_TOKEN (required), MEETINGS_LIVE_RELAY_ALLOW (comma-separated tailnet IPs),
MEETINGS_LIVE_RELAY_LISTEN, MEETINGS_LIVE_RELAY_UPSTREAM. The token file ~/.config/meetings-live/relay-token is read
when the variable is unset."""
from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import subprocess
import time
from pathlib import Path

import aiohttp
from aiohttp import web

TOKEN_FILE = Path.home() / ".config" / "meetings-live" / "relay-token"
HOP = {"host", "content-length", "transfer-encoding", "connection", "x-relay-token", "authorization"}


def tailscale_ip() -> str:
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5).stdout.split()
        return out[0] if out else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


class Relay:
    def __init__(self, upstream: str, token: str, allow: set):
        self.upstream, self.token, self.allow = upstream.rstrip("/"), token, allow
        self.http: aiohttp.ClientSession | None = None
        self.n, self.denied = 0, 0

    async def handle(self, request: web.Request) -> web.StreamResponse:
        peer = (request.remote or "").split("%")[0]
        tok = request.headers.get("X-Relay-Token", "")
        if peer not in self.allow or not self.token or not hmac.compare_digest(tok, self.token):
            self.denied += 1
            print(f"{time.strftime('%H:%M:%S')} denied {peer} {request.method} {request.path}", flush=True)
            return web.json_response({"error": "relay", "detail": "not allowed"}, status=403)
        if not request.path.startswith("/v1/"):
            return web.json_response({"error": "relay", "detail": "only /v1/..."}, status=404)
        self.n += 1
        if self.http is None or self.http.closed:
            self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800, sock_read=600))
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        url = self.upstream + request.path_qs[len("/v1"):] if self.upstream.endswith("/v1") else self.upstream + request.path_qs
        t0 = time.time()
        try:
            async with self.http.request(request.method, url, data=body or None, headers=headers) as up:
                resp = web.StreamResponse(status=up.status, headers={
                    k: v for k, v in up.headers.items() if k.lower() not in HOP | {"content-encoding"}})
                await resp.prepare(request)
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
        except (aiohttp.ClientError, ConnectionError) as exc:
            return web.json_response({"error": "upstream", "detail": str(exc)[:200]}, status=502)
        model = ""
        try:
            model = json.loads(body or b"{}").get("model", "")
        except ValueError:
            pass
        print(f"{time.strftime('%H:%M:%S')} {peer} {request.method} {request.path} {model} {up.status} "
              f"{time.time() - t0:.1f}s", flush=True)
        return resp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--listen", default=os.environ.get("MEETINGS_LIVE_RELAY_LISTEN", ""))
    ap.add_argument("--allow", default=os.environ.get("MEETINGS_LIVE_RELAY_ALLOW", ""))
    ap.add_argument("--upstream", default=os.environ.get("MEETINGS_LIVE_RELAY_UPSTREAM", "http://127.0.0.1:18790/v1"))
    a = ap.parse_args()
    token = os.environ.get("MEETINGS_LIVE_RELAY_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "")
    if not token:
        raise SystemExit(f"no relay token: set MEETINGS_LIVE_RELAY_TOKEN or write {TOKEN_FILE}")
    allow = {x.strip() for x in a.allow.split(",") if x.strip()}
    for ip in allow:
        if ipaddress.ip_address(ip) not in ipaddress.ip_network("<tailnet-ip>/10"):
            raise SystemExit(f"--allow takes tailnet addresses (<tailnet-ip>/10) only: {ip}")
    if not allow:
        raise SystemExit("no allowed peer: give --allow with the cloud server's tailnet IP")
    host, _, port = (a.listen or f"{tailscale_ip()}:18791").rpartition(":")
    if not host or not ipaddress.ip_address(host) in ipaddress.ip_network("<tailnet-ip>/10"):
        raise SystemExit(f"listen on the tailnet address only, not {host!r}")
    relay = Relay(a.upstream, token, allow)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", relay.handle)
    print(f"relay {host}:{port} -> {a.upstream}, allowed: {', '.join(sorted(allow))}", flush=True)
    web.run_app(app, host=host, port=int(port), print=None, access_log=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
