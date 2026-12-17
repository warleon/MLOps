#!/usr/bin/env bash
# Versions the toy dataset with DVC: `dvc add` hashes the data into the local
# cache and writes a tiny pointer file (`data/raw/toy_images.dvc`) that's small
# enough to commit to git directly — the actual image bytes never touch git.
#
# `dvc push`/`dvc pull` need a real S3-compatible bucket configured in .env
# (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL, DVC_S3_BUCKET —
# see .dvc/config's `storage` remote). Without that, this script stops after
# `dvc add` and explains what push/pull would do instead of failing loudly.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && set -a && source .env && set +a

if [ ! -d data/raw/toy_images ]; then
  uv run python examples/04_make_toy_dataset.py
fi

uv run dvc add data/raw/toy_images

echo
echo "Created data/raw/toy_images.dvc — this is what you'd commit to git:"
cat data/raw/toy_images.dvc
echo
echo "git add data/raw/.gitignore data/raw/toy_images.dvc"

if [ -n "${AWS_ACCESS_KEY_ID:-}" ]; then
  echo
  echo "AWS_ACCESS_KEY_ID is set — pushing to the configured S3 remote:"
  uv run dvc push
  echo "Anyone with this repo + the same .env can now run: dvc pull"
else
  echo
  echo "No AWS_ACCESS_KEY_ID in .env, so skipping 'dvc push'. Once you've"
  echo "configured a real bucket, 'dvc push' uploads the cached data there,"
  echo "and 'dvc pull' (e.g. on the GPU box, or a fresh clone) fetches it back."
fi
