#!/usr/bin/env bash
# Push local code (not data, not venvs) to the remote training box.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && set -a && source .env && set +a

REMOTE_HOST="${REMOTE_HOST:-anthony-gpu}"
REMOTE_DIR="${REMOTE_DIR:-~/mlops}"

rsync -az --delete \
  --exclude '.git' \
  --exclude '.direnv' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude 'outputs' \
  --exclude 'mlruns' \
  --exclude 'dvclive' \
  --exclude 'data' \
  --exclude '.dvc/cache' \
  -e ssh \
  ./ "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "synced to ${REMOTE_HOST}:${REMOTE_DIR}"
