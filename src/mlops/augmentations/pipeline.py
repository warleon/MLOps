"""Per-epoch configurable augmentation pipelines built on albumentations."""

from __future__ import annotations

from dataclasses import dataclass

import albumentations as A
from omegaconf import DictConfig, OmegaConf


def _build_transform(name: str, params: dict) -> A.BasicTransform:
    try:
        cls = getattr(A, name)
    except AttributeError as exc:
        raise ValueError(f"Unknown albumentations transform: {name}") from exc
    return cls(**params)


def build_compose(transforms_cfg: list) -> A.Compose:
    transforms = [
        _build_transform(t["name"], OmegaConf.to_container(t.get("params", {}), resolve=True))
        for t in transforms_cfg
    ]
    return A.Compose(transforms)


@dataclass
class _Stage:
    epoch_start: int
    compose: A.Compose


class EpochAugmentationScheduler:
    """Picks an albumentations pipeline based on the current epoch.

    Config shape (see configs/augmentation/*.yaml):

        stages:
          - epoch_start: 0
            transforms: [{name: HorizontalFlip, params: {p: 0.5}}, ...]
          - epoch_start: 10
            transforms: [...]

    The stage with the highest `epoch_start` <= current epoch is used.
    """

    def __init__(self, cfg: DictConfig):
        stages = sorted(cfg.stages, key=lambda s: s["epoch_start"])
        if not stages or stages[0]["epoch_start"] != 0:
            raise ValueError("augmentation config must define a stage with epoch_start: 0")
        self._stages = [_Stage(s["epoch_start"], build_compose(s["transforms"])) for s in stages]

    def for_epoch(self, epoch: int) -> A.Compose:
        current = self._stages[0].compose
        for stage in self._stages:
            if stage.epoch_start <= epoch:
                current = stage.compose
            else:
                break
        return current
