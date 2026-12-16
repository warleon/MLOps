"""Entrypoint: `uv run evaluate training.checkpoint_dir=... ` to score a saved checkpoint."""

from __future__ import annotations

from pathlib import Path

import hydra
import mlflow
import torch
import torch.nn as nn
from dotenv import load_dotenv
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mlops.data.dataset import build_dataset
from mlops.models.factory import build_model
from mlops.training.loop import run_epoch


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    load_dotenv()

    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model).to(device)

    ckpt_path = Path(cfg.training.checkpoint_dir) / "model.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    test_ds = build_dataset(cfg.data, "val")
    loader = DataLoader(test_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    loss, acc = run_epoch(model, loader, device, nn.CrossEntropyLoss())
    print(f"eval_loss={loss:.4f} eval_acc={acc:.4f}")

    mlflow.set_tracking_uri(cfg.tracking.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.tracking.mlflow.experiment_name)
    with mlflow.start_run(run_name=f"eval-{cfg.tracking.mlflow.run_name or 'manual'}"):
        mlflow.log_metrics({"eval_loss": loss, "eval_acc": acc})


if __name__ == "__main__":
    main()
