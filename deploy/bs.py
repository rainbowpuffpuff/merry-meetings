"""A minimal client for Better Stack's MCP server (https://mcp.betterstack.com), authenticated with an API token, for
deploying without the interactive MCP sign-in.

  .venv/bin/python deploy/bs.py list                       # the tools and their required arguments
  .venv/bin/python deploy/bs.py schema create_server       # one tool's full input schema
  .venv/bin/python deploy/bs.py call teams '{}'            # call a tool with JSON arguments

The token is read from .betterstack/api-token (mode 600) and never printed. Secret values in answers come as one-time
"secret_links"; this script prints the answer as is and leaves fetching those links to the caller.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib import request, error

ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = ROOT / ".betterstack" / "api-token"
URL = "https://mcp.betterstack.com"


class Client:
    def __init__(self):
        tok = TOKEN_FILE.read_text().strip()
        if not tok:
            sys.exit(f"empty token file {TOKEN_FILE}")
        self.headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream", "User-Agent": "meetings-live-deploy"}
        self.n = 0
        self.session = None
        init = self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "meetings-live-deploy", "version": "1"}})
        self.server = init.get("serverInfo", {})
        self.notify("notifications/initialized")

    def _post(self, body: dict):
        h = dict(self.headers)
        if self.session:
            h["Mcp-Session-Id"] = self.session
        req = request.Request(URL, data=json.dumps(body).encode(), headers=h, method="POST")
        try:
            with request.urlopen(req, timeout=120) as r:
                self.session = r.headers.get("Mcp-Session-Id") or self.session
                raw = r.read().decode()
                ctype = r.headers.get("Content-Type", "")
        except error.HTTPError as exc:
            sys.exit(f"HTTP {exc.code}: {exc.read().decode()[:500]}")
        if not raw.strip():
            return None
        if "event-stream" in ctype:   # take the last JSON-RPC message from the event stream
            msgs = [json.loads(l[5:]) for l in raw.splitlines() if l.startswith("data:") and l[5:].strip()]
            return msgs[-1] if msgs else None
        return json.loads(raw)

    def rpc(self, method: str, params: dict | None = None):
        self.n += 1
        msg = self._post({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}})
        if msg and "error" in msg:
            sys.exit(f"{method}: {json.dumps(msg['error'])[:800]}")
        return (msg or {}).get("result", {})

    def notify(self, method: str):
        self._post({"jsonrpc": "2.0", "method": method})

    def tools(self) -> list:
        out, cursor = [], None
        while True:
            res = self.rpc("tools/list", {"cursor": cursor} if cursor else {})
            out += res.get("tools", [])
            cursor = res.get("nextCursor")
            if not cursor:
                return out

    def call(self, name: str, args: dict):
        res = self.rpc("tools/call", {"name": name, "arguments": args})
        texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        body = "\n".join(texts)
        try:
            body = json.loads(body)
        except ValueError:
            pass
        return {"error": res.get("isError", False), "result": res.get("structuredContent") or body}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    c = Client()
    cmd = sys.argv[1]
    if cmd == "list":
        for t in c.tools():
            req = t.get("inputSchema", {}).get("required", [])
            print(f"{t['name']:32s} {', '.join(req)}")
    elif cmd == "schema":
        for t in c.tools():
            if t["name"] == sys.argv[2]:
                print(t.get("description", ""))
                print(json.dumps(t.get("inputSchema", {}), indent=1))
    elif cmd in ("read", "write"):   # a deferred tool: bs.py read servers '{"availability_zone": ...}'
        out = c.call(f"call_{cmd}_tool", {"name": sys.argv[2],
                                          "arguments": json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}})
        r = out["result"]
        print(r if isinstance(r, str) else json.dumps(r, indent=1, ensure_ascii=False))
        return 1 if out["error"] else 0
    elif cmd == "call":
        out = c.call(sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 1 if out["error"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
