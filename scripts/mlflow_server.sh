#!/usr/bin/env bash
# Runs the MLflow tracking server using the project's own uv-managed venv —
# the same mlflow version your training code imports, so there's only ever
# one version to keep in mind, not a client version and a separate server
# container version drifting apart.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && set -a && source .env && set +a

mkdir -p .mlflow

# mlflow's S3 artifact store honors MLFLOW_S3_ENDPOINT_URL specifically
# (separate from the AWS_ENDPOINT_URL the training client/boto3 read).
export MLFLOW_S3_ENDPOINT_URL="${AWS_ENDPOINT_URL:-}"

# --extra postgres is always requested here (not just when you need it):
# plain `uv run` re-syncs the venv to the project's base dependencies first,
# which would otherwise silently drop the postgres driver before mlflow
# starts, even if you'd synced it in separately a moment ago.
if [[ "${MLFLOW_BACKEND_STORE_URI:-}" == postgresql://* ]]; then
  uv run --extra postgres python scripts/ensure_postgres_db.py "$MLFLOW_BACKEND_STORE_URI"
fi

if [ -n "${AWS_ACCESS_KEY_ID:-}" ]; then
  uv run python scripts/ensure_s3_bucket.py "${DVC_S3_BUCKET:-mlops-dvc}"
fi

exec uv run --extra postgres mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri "${MLFLOW_BACKEND_STORE_URI:-sqlite:///$(pwd)/.mlflow/mlflow.db}" \
  --default-artifact-root "s3://${DVC_S3_BUCKET:-mlops-dvc}/mlflow-artifacts" \
  --serve-artifacts
