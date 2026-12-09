#!/usr/bin/env bash
# Ship Meetings Live to the Better Stack server and (re)start it. Run from the project root: deploy/push.sh
# Data (deploy/data) is rebuilt with deploy/build_data.py first; the server's sessions and voices are kept.
set -euo pipefail
HOST=${HOST:-root@<server-ip>}
DST=/opt/meetings-live
cd "$(dirname "$0")/.."
mkdir -p stage
ssh "$HOST" "mkdir -p $DST/deploy/data $DST/stage"
rsync -az --delete --exclude __pycache__ pyproject.toml meetings_live stage "$HOST:$DST/"
rsync -az --exclude data --exclude bs.py --exclude push.sh deploy/ "$HOST:$DST/deploy/"
rsync -az --delete --exclude sessions --exclude voices --exclude config/token deploy/data/ "$HOST:$DST/deploy/data/"
ssh "$HOST" "test -f $DST/deploy/data/config/token" || scp -q deploy/data/config/token "$HOST:$DST/deploy/data/config/token"
scp -q .betterstack/meetings-live.env "$HOST:$DST/deploy/.env"
ssh "$HOST" "chmod 600 $DST/deploy/.env $DST/deploy/data/config/token; mkdir -p $DST/deploy/data/sessions $DST/deploy/data/voices;
             cd $DST/deploy && docker compose up -d --build 2>&1 | tail -5 && docker compose ps --format '{{.Name}} {{.Status}}'"
