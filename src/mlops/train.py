"""Entrypoint: `uv run train` or `python -m mlops.train [overrides...]`."""

from __future__ import annotations

import random

import hydra
import numpy as np
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from mlops.models.factory import build_model
from mlops.training.loop import train as run_training


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    load_dotenv()
    print(OmegaConf.to_yaml(cfg))

    _seed_everything(cfg.seed)
    model = build_model(cfg.model)
    metrics = run_training(cfg, model)
    print("final metrics:", metrics)


if __name__ == "__main__":
    main()
