"""meetings-live: live capture for the Meetings app.

  meetings-live [serve] [--lan] [--no-mic]   run the service (port 8790)
  meetings-live start [--title T] [--kind auto|talk|meeting|explain]
  meetings-live stop | status
  meetings-live url                          phone links (with the token) and a QR code
  meetings-live pair                         QR code for the phone: download the app, open it paired
  meetings-live phone                        build the Android app and install it (USB or wireless adb)
  meetings-live doctor                       check models, microphone, model services, indexes, Tailscale
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import urllib.request

from . import config


def api(path: str, body: dict | None = None, timeout: float = 30) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{config.PORT}{path}",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def cmd_serve(a) -> int:
    from .server import Server
    srv = Server(lan=a.lan)
    if a.no_mic:
        srv.settings["laptop_mic"] = False
    try:
        asyncio.run(srv.run())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_url(a) -> int:
    from .server import tailscale_urls
    tok = config.token()
    urls = tailscale_urls() or [f"http://127.0.0.1:{config.PORT}"]
    for u in urls:
        print(f"{u}/?view=phone&t={tok}")
    if shutil.which("qrencode"):
        subprocess.run(["qrencode", "-t", "ANSIUTF8", f"{urls[0]}/?view=phone&t={tok}"])
    print(f"\nAndroid app: {urls[0]}/app.apk?t={tok}")
    return 0


def cmd_pair(a) -> int:
    """A QR code for the phone's setup page (download the app, then open it paired), in the terminal and in a window."""
    from .server import tailscale_urls
    tok = config.token()
    urls = [u for u in tailscale_urls() if not u.split("//")[1][0].isalpha()] or tailscale_urls()   # the IP form first
    if not urls:
        print("Tailscale isn't up on this laptop: sudo tailscale up")
        return 1
    link = f"{urls[0]}/pair?t={tok}"
    png = config.CONFIG_DIR / "pair-qr.png"
    if shutil.which("qrencode"):
        subprocess.run(["qrencode", "-s", "12", "-m", "3", "-o", str(png), link], check=False)
        if not a.no_window and png.exists():
            subprocess.Popen(["xdg-open", str(png)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if a.terminal:
            subprocess.run(["qrencode", "-t", "ANSIUTF8", link])
    print("Scan the QR code with the phone (Tailscale on): download the app, then 'Open Meetings Live, paired'.")
    return 0


def cmd_phone(a) -> int:
    script = config.PROJECT / "android" / "install.sh"
    if not script.exists():
        print("android/install.sh is missing")
        return 1
    return subprocess.call(["bash", str(script)] + a.rest)


def cmd_doctor(a) -> int:
    ok = True

    def line(good: bool, what: str, hint: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"{'ok ' if good else 'NO '} {what}" + (f"  ({hint})" if hint and not good else ""))
    line(config.PARAKEET_DIR.is_dir(), f"Parakeet model {config.PARAKEET_DIR}")
    line(config.VAD_MODEL.is_file(), f"Silero VAD {config.VAD_MODEL}")
    line(bool(shutil.which("parecord") or shutil.which("arecord")), "a recorder (parecord or arecord)")
    line(bool(shutil.which("ffmpeg")), "ffmpeg")
    line((config.MACRAE_INDEX / "manifest.json").exists(), f"papers index {config.MACRAE_INDEX}")
    line((config.MEETINGS_INDEX / "items.json").exists(), f"meetings index {config.MEETINGS_INDEX}",
         "open Meetings and rebuild its similarity index")
    line(config.PIPELINE_PY.exists(), f"speaker-pass Python {config.PIPELINE_PY}")
    print(f"    profile: {config.PROFILE_NAME or '(none)'} · sessions in {config.MEETINGS_DIR}")
    any_llm = False
    for p in config.PROVIDERS:
        try:
            urllib.request.urlopen(f"{p['url']}/models", timeout=6)
            print(f"ok  model service {p['name']}: {p['deep']} / {p['fast']}")
            any_llm = True
        except OSError:
            print(f"--  model service {p['name']} not answering")
    line(any_llm, "at least one model service answers", "MetaCentrum: claude-accounts models; Aurum: institute network or VPN")
    from .server import tailscale_urls
    urls = tailscale_urls()
    line(bool(urls), "Tailscale address for the phone", "sudo tailscale up")
    try:
        st = api("/api/state", timeout=3)
        line(True, f"service running; session: {(st.get('session') or {}).get('title', 'none')}")
    except OSError:
        line(False, "service running", "systemctl --user start meetings-live  or  meetings-live serve")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(prog="meetings-live", description="Live capture for the Meetings app")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve")
    s.add_argument("--lan", action="store_true", help="also allow the local network (token still required)")
    s.add_argument("--no-mic", action="store_true", help="don't record the laptop microphone")
    s = sub.add_parser("start")
    s.add_argument("--title")
    s.add_argument("--kind", default="auto", choices=["auto", "talk", "meeting", "explain", "chat", "lecture"])
    sub.add_parser("stop")
    sub.add_parser("status")
    sub.add_parser("url")
    s = sub.add_parser("pair", help="QR code to set up the phone app without a cable")
    s.add_argument("--terminal", action="store_true", help="also print the QR code here")
    s.add_argument("--no-window", action="store_true")
    s = sub.add_parser("phone")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("doctor")
    a = ap.parse_args()
    if a.cmd in (None, "serve"):
        if a.cmd is None:
            a.lan, a.no_mic = False, False
        return cmd_serve(a)
    if a.cmd == "start":
        print(json.dumps(api("/api/session/start", {"title": a.title, "kind": a.kind}, timeout=60)["session"], indent=1))
        return 0
    if a.cmd == "stop":
        print(json.dumps(api("/api/session/stop", {}, timeout=120)["session"], indent=1))
        return 0
    if a.cmd == "status":
        print(json.dumps(api("/api/state", timeout=5), indent=1))
        return 0
    return {"url": cmd_url, "pair": cmd_pair, "phone": cmd_phone, "doctor": cmd_doctor}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
