"""Promotes the best run in an MLflow experiment to a named alias in the model
registry — the piece that turns "a bunch of logged runs" into "the model my
serving code actually loads." Run examples/01_quickstart_train.sh (or any
training run) a couple of times first so there's something to pick from.

Usage:
  uv run python examples/08_mlflow_model_registry.py [--experiment NAME] [--alias ALIAS]
"""

from __future__ import annotations

import argparse

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="mlops-template")
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--model-name", default="mlops-template-model")
    parser.add_argument("--metric", default="val_acc")
    args = parser.parse_args()

    load_dotenv()
    client = MlflowClient()

    experiment = client.get_experiment_by_name(args.experiment)
    if experiment is None:
        raise SystemExit(
            f"No experiment named {args.experiment!r} — run a training example first."
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{args.metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit(f"Experiment {args.experiment!r} has no runs yet.")

    best_run = runs[0]
    print(
        f"Best run by {args.metric}: {best_run.info.run_id} "
        f"({args.metric}={best_run.data.metrics.get(args.metric)})"
    )

    model_uri = f"runs:/{best_run.info.run_id}/model"
    registered = mlflow.register_model(model_uri, args.model_name)
    print(f"Registered {args.model_name} version {registered.version}")

    client.set_registered_model_alias(args.model_name, args.alias, registered.version)
    print(f"Set alias '{args.alias}' -> version {registered.version}")
    print(f"Load it with: mlflow.pyfunc.load_model('models:/{args.model_name}@{args.alias}')")


if __name__ == "__main__":
    main()
