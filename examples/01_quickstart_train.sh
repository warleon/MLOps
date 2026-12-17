#!/usr/bin/env bash
# The smallest useful run: synthetic data, CPU, a few epochs, with a few
# Hydra overrides so you can see the config-override mechanism at work.
# Open the MLflow UI afterwards (make mlflow-up) to see the logged run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv run python -m mlops.train \
  tracking.mlflow.run_name=example-01-quickstart \
  training.epochs=5 \
  training.device=cpu \
  training.log_every=1 \
  data.synthetic.train_samples=64 \
  data.synthetic.val_samples=32 \
  data.batch_size=16 \
  data.num_workers=0
