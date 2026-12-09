# Better Stack deployment: Meetings Live stage demo

Created 2026-12-09 for the hackathon demo. No secrets in this file.

## What exists

| Resource | Name / ID | Notes |
|---|---|---|
| Team | `t650766` ("Your team") | |
| Server | `meetings-live`, id `4ca77866-830a-4ddc-9cc4-8395cd6de3f0` | AM4 (4 vCPU, 4 GB, 80 GB), `eu-central-1a`, Ubuntu 26.04, monthly term |
| IPs | `<server-ip>`, `<server-ipv6>` | tailnet: `meetings-live-cloud`, `<server-tailnet-ip>` |
| Hostnames | `meetings-live.onbetterstack.com` (Cloudflare-proxied), `meetings-live-direct.onbetterstack.com` (direct) | HTTPS by Caddy (Let's Encrypt). The proxied name didn't resolve on 2026-12-09 (Cloudflare served no record), so use `-direct` |
| Firewall | `meetings-live-fw`, id `88fcf4c4-12c8-4ff3-84c4-d667cc2919f6` | inbound TCP 22, 80, 443 and UDP 41641 (Tailscale) from anywhere |
| SSH key | `laptop-ed25519` | `~/.ssh/id_ed25519.pub`, sent without its comment |
| Monitor | `Meetings Live demo`, id `5384891` | expects HTTP 401 at `https://meetings-live-direct.onbetterstack.com/` (the page asks for the token), every 3 min from the EU |

Cost: AM4 $29.19 + public IPv4 about $3, so about **$32/month** from the $300 credit. Credit used before this deploy: $0.
Observability (collector) is on and is billed as Logs/Metrics usage.

## How it works

- The app runs in Docker on the server (`/opt/meetings-live/deploy`, `docker compose`). It uses host networking, and Caddy
  proxies 443 to `127.0.0.1:8790`.
- Env: `MEETINGS_LIVE_PUBLIC=1`, so every request needs the token (`?t=`). `MEETINGS_LIVE_NO_ASR=1` turns off the
  microphone and the speech model. Profile `stage`: neutral persona, model via the laptop relay.
- Data (`deploy/data`, built by `deploy/build_data.py`):
  - the 77 invented demo meetings and their index;
  - only the papers `stage/pack.json` cites.
  - Real recordings (folders with `live/` or audio) are left out.
- **Language model:** the server calls `http://<laptop-tailnet-ip>:18791/v1` (the laptop, over Tailscale). There
  `meetings-live-relay` (a systemd user unit, `meetings_live/relay.py`) forwards to the laptop's MetaCentrum proxy. The
  relay accepts only the server's tailnet IP plus a shared token. **The laptop must be awake and online** for live
  answers; the demo's pre-made answers work without it.

## Use

- Demo link: `https://meetings-live-direct.onbetterstack.com/?t=<token>&demo=1` (saved in `.betterstack/demo-link.txt`). The token is on the server in
  `/opt/meetings-live/deploy/data/config/token`, and locally in `deploy/data/config/token`.
- Update after code changes: `deploy/push.sh` (rsync plus `docker compose up -d --build`). Rebuild data first with
  `.venv/bin/python deploy/build_data.py` when the pack's papers change.
- SSH: `ssh root@<server-ip>`. Logs: `cd /opt/meetings-live/deploy && docker compose logs -f app`.
- Better Stack API from this project: `.venv/bin/python deploy/bs.py read|write <tool> '<json>'` (token in
  `.betterstack/api-token`).

## Secrets (paths only)

| Path | What it is |
|---|---|
| `.betterstack/api-token` | the Better Stack API token |
| `.betterstack/tailscale-authkey` | the one-off Tailscale key, already used; it can be deleted |
| `.betterstack/meetings-live.env` | the relay token and `DOMAIN`, copied to the server as `deploy/.env` |
| `~/.config/meetings-live/relay.env` | the relay token and the allowed IP, for the laptop relay |

## Alerts

- No one is on call, so the monitor e-mails the whole team at once (`team_wait: 0`).
- SSL-expiry checks aren't in the plan. Caddy renews the certificate by itself.

## Remove

- **Server:** delete it in the Better Stack dashboard (Cloud → Servers). The API/MCP can't delete servers, and a
  stopped server is still billed.
- **Firewall, SSH key, monitor:**
  - firewall: `bs.py write remove_firewall` (after the server is gone);
  - SSH key: `remove_ssh_key`;
  - monitor: `remove_monitor` (id 5384891).
- **Tailnet:** remove `meetings-live-cloud` in the Tailscale admin. Stop the relay with
  `systemctl --user disable --now meetings-live-relay`.
- **Backups:** the server has none. Nothing on it needs keeping beyond `deploy/data/sessions` (demo runs).
