#!/usr/bin/env bash
# DVC experiments: sweep a param grid without ever checking the changes into
# your working tree. `dvc exp run` *without* --queue applies its param changes
# straight to your workspace (it'll overwrite configs/training/default.yaml on
# disk) — fine for one experiment you intend to keep, surprising for a sweep.
# --queue + --run-all avoids that: each experiment runs in its own temporary
# checkout, and `dvc exp show` lets you compare them all afterwards without
# your configs/ ever changing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for lr in 0.001 0.01 0.1; do
  uv run dvc exp run --queue \
    --set-param configs/training/default.yaml:epochs=2 \
    --set-param configs/training/default.yaml:lr="${lr}" \
    --name "lr-${lr}"
done

uv run dvc queue start
uv run dvc queue status

echo
echo "Waiting for the queued experiments to finish..."
while uv run dvc queue status 2>/dev/null | grep -qE "Running|Queued"; do
  sleep 5
done

echo
uv run dvc exp show --no-pager

echo
echo "configs/training/default.yaml is untouched:"
cat configs/training/default.yaml
echo
echo "Apply one experiment's params to your workspace to keep it: dvc exp apply lr-0.01"
echo "Clean up the scratch experiments: dvc exp remove -A"
