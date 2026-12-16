"""Model construction from config."""

from __future__ import annotations

import torch.nn as nn
import torchvision.models as tvm


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(cfg) -> nn.Module:
    if cfg.name == "simple_cnn":
        return SimpleCNN(num_classes=cfg.num_classes)
    if cfg.name == "resnet18":
        model = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if cfg.pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, cfg.num_classes)
        return model
    raise ValueError(f"Unknown model: {cfg.name}")
