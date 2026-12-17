#!/usr/bin/env bash
# Reference only — not auto-run as part of the examples suite, since it needs
# a real EC2 instance + ~/.ssh config entry (REMOTE_HOST in .env) to do
# anything. Copy these commands into your terminal once that's set up.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

cat <<'EOF'
# 1. Boot the GPU box (waits until it reports "running"):
./scripts/gpu start

# 2. Push code + kick off a run there — this rsyncs the repo (minus .venv,
#    outputs, data, etc.), runs `uv sync` remotely, then trains on the GPU.
#    Any extra args pass straight through as Hydra overrides:
./scripts/remote_train.sh training.epochs=50 model=resnet18 augmentation=aggressive

# 3. Watch it land in the same MLflow server your local runs use (as long as
#    MLFLOW_TRACKING_URI in .env is reachable from the GPU box, not "localhost"):
#    open $MLFLOW_TRACKING_URI in a browser

# 4. Drop into a shell on the box if you need to debug directly:
./scripts/gpu ssh

# 5. Stop billing when you're done:
./scripts/gpu stop
EOF
