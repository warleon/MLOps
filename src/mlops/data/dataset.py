"""Datasets. Swap `SyntheticImageDataset` for a real one reading from DVC-tracked data."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import torch
from torch.utils.data import Dataset


class TransformSwappableDataset(Dataset):
    """Base class exposing `set_transform`, used by the epoch-aware augmentation scheduler."""

    def set_transform(self, transform: A.Compose) -> None:
        self.transform = transform


class SyntheticImageDataset(TransformSwappableDataset):
    """Deterministic random-image dataset for smoke-testing the pipeline without real data."""

    def __init__(self, num_samples: int, image_size: int, num_classes: int, seed: int = 0):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.transform: A.Compose | None = None
        self._rng = np.random.default_rng(seed)
        self._images = self._rng.integers(
            0, 256, size=(num_samples, image_size, image_size, 3), dtype=np.uint8
        )
        self._labels = self._rng.integers(0, num_classes, size=num_samples)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        image = self._images[idx]
        label = int(self._labels[idx])
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float()
        return image, label


class ImageFolderDataset(TransformSwappableDataset):
    """Reads <root>/<class_name>/*.jpg, intended for data pulled via `dvc pull`."""

    def __init__(self, root: str | Path):
        import cv2

        self._cv2 = cv2
        self.root = Path(root)
        self.classes = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: list[tuple[Path, int]] = []
        for class_name in self.classes:
            for path in (self.root / class_name).glob("*"):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((path, self.class_to_idx[class_name]))
        self.transform: A.Compose | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = self._cv2.cvtColor(self._cv2.imread(str(path)), self._cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float()
        return image, label


def build_dataset(cfg, split: str) -> TransformSwappableDataset:
    if cfg.name == "synthetic":
        n = cfg.synthetic.train_samples if split == "train" else cfg.synthetic.val_samples
        return SyntheticImageDataset(
            num_samples=n, image_size=cfg.image_size, num_classes=cfg.num_classes, seed=hash(split) % 2**31
        )
    if cfg.name == "image_folder":
        return ImageFolderDataset(root=Path(cfg.root) / split)
    raise ValueError(f"Unknown dataset: {cfg.name}")
