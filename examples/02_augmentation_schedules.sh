#!/usr/bin/env bash
# Runs the same model/data three times, varying only `augmentation=...`, to
# show the per-epoch schedule config groups in configs/augmentation/*.yaml:
#   - none:       no augmentation beyond normalization
#   - default:    two stages (mild from epoch 0, more from epoch 10)
#   - aggressive: three stages (epoch 0 / 5 / 15), ramping up over training
# Each run logs to MLflow under a distinct run_name so you can compare their
# train/val curves side by side in the UI.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

COMMON_ARGS=(
  training.epochs=20
  training.device=cpu
  training.log_every=5
  data.synthetic.train_samples=64
  data.synthetic.val_samples=32
  data.batch_size=16
  data.num_workers=0
)

for aug in none default aggressive; do
  echo "--- augmentation=${aug} ---"
  uv run python -m mlops.train \
    augmentation="${aug}" \
    tracking.mlflow.run_name="example-02-aug-${aug}" \
    "${COMMON_ARGS[@]}"
done
