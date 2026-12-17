#!/usr/bin/env bash
# Runs the committed dvc.yaml pipeline (train -> evaluate) exactly as configured
# — no CLI overrides — so the full default run (resnet18, synthetic data,
# 20 epochs) is what gets cached. On CPU this takes a few minutes; `dvc repro`
# is what makes that cost one-time: rerun this and it'll skip both stages
# until configs/ or src/mlops/ actually change.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv run dvc repro

echo
echo "Run it again — nothing changed, so both stages get skipped:"
uv run dvc repro
