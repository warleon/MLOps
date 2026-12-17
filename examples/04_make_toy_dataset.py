"""Generates a tiny on-disk dataset at data/raw/toy_images/{train,val}/<class>/*.png
so configs/data/image_folder.yaml has something real to read, demonstrating the
`ImageFolderDataset` path (as opposed to the synthetic in-memory dataset used by
every other example). Not meant to train anything useful — just big enough to
exercise the dataset/DVC code paths end to end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "data" / "raw" / "toy_images"
CLASSES = ["cat", "dog", "bird"]
IMAGE_SIZE = 64
SPLITS = {"train": 8, "val": 3}  # images per class


def main() -> None:
    rng = np.random.default_rng(0)
    for split, per_class in SPLITS.items():
        for class_name in CLASSES:
            class_dir = ROOT / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                pixels = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(class_dir / f"{i:03d}.png")
    print(f"wrote toy dataset to {ROOT}")


if __name__ == "__main__":
    main()
