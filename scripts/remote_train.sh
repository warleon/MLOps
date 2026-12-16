#!/usr/bin/env bash
# Sync code to the remote GPU box and kick off a training run there.
# Any extra args are passed through as Hydra overrides, e.g.:
#   ./scripts/remote_train.sh training.epochs=50 model=simple_cnn
#
# Requires `uv` installed on the remote host (curl -LsSf https://astral.sh/uv/install.sh | sh)
# and MLFLOW_TRACKING_URI in .env reachable from the remote box (not localhost).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && set -a && source .env && set +a

REMOTE_HOST="${REMOTE_HOST:-anthony-gpu}"
REMOTE_DIR="${REMOTE_DIR:-~/mlops}"

./scripts/remote_sync.sh

REMOTE_CMD="cd ${REMOTE_DIR} && uv sync --frozen && (uv run dvc pull -q || true) && uv run python -m mlops.train training.device=cuda $*"
ssh "$REMOTE_HOST" "$REMOTE_CMD"
