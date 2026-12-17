#!/usr/bin/env bash
# Hydra's multirun (`-m`): sweeps every combination of the comma-separated
# overrides, one job per combination, logging each to its own MLflow run.
# Runs sequentially by default (Hydra's basic launcher) — install
# hydra-joblib-launcher if you want these to run in parallel.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv run python -m mlops.train -m \
  tracking.mlflow.experiment_name=example-03-sweep \
  model=resnet18,simple_cnn \
  training.lr=0.001,0.01 \
  training.epochs=3 \
  training.device=cpu \
  training.log_every=1 \
  data.synthetic.train_samples=32 \
  data.synthetic.val_samples=16 \
  data.batch_size=16 \
  data.num_workers=0
