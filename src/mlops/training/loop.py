"""Training loop with MLflow experiment and model tracking."""

from __future__ import annotations

from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mlops.augmentations.pipeline import EpochAugmentationScheduler
from mlops.data.dataset import build_dataset


def run_epoch(model, loader, device, criterion, optimizer=None) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if is_train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def train(cfg, model: nn.Module) -> dict:
    device = torch.device(
        cfg.training.device if torch.cuda.is_available() or cfg.training.device == "cpu" else "cpu"
    )
    model.to(device)

    train_ds = build_dataset(cfg.data, "train")
    val_ds = build_dataset(cfg.data, "val")
    aug_scheduler = EpochAugmentationScheduler(cfg.augmentation)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    criterion = nn.CrossEntropyLoss()

    checkpoint_dir = Path(cfg.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.tracking.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.tracking.mlflow.experiment_name)

    last_metrics = {}
    with mlflow.start_run(run_name=cfg.tracking.mlflow.run_name):
        mlflow.log_params(
            {
                "model": cfg.model.name,
                "dataset": cfg.data.name,
                "epochs": cfg.training.epochs,
                "lr": cfg.training.lr,
                "batch_size": cfg.data.batch_size,
                "seed": cfg.seed,
            }
        )

        for epoch in range(cfg.training.epochs):
            train_ds.set_transform(aug_scheduler.for_epoch(epoch))
            val_ds.set_transform(aug_scheduler.for_epoch(epoch))

            train_loader = DataLoader(
                train_ds, batch_size=cfg.data.batch_size, shuffle=True, num_workers=cfg.data.num_workers
            )
            val_loader = DataLoader(
                val_ds, batch_size=cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers
            )

            train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, device, criterion)

            last_metrics = {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            mlflow.log_metrics(last_metrics, step=epoch)

            if epoch % cfg.training.log_every == 0 or epoch == cfg.training.epochs - 1:
                print(
                    f"epoch {epoch:03d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
                )

        ckpt_path = checkpoint_dir / "model.pt"
        torch.save(model.state_dict(), ckpt_path)
        mlflow.log_artifact(str(ckpt_path))

        input_example = torch.zeros(1, 3, cfg.data.image_size, cfg.data.image_size)
        mlflow.pytorch.log_model(
            model, name="model", input_example=input_example, serialization_format="pickle"
        )

    return last_metrics
