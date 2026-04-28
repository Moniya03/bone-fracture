from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision import models


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build binary classifier from config."""
    model_cfg = config.get("model", {})
    backbone = str(model_cfg.get("backbone", "resnet50")).lower()
    pretrained = bool(model_cfg.get("pretrained", True))
    freeze_backbone = bool(model_cfg.get("freeze_backbone", False))
    num_outputs = int(model_cfg.get("num_outputs", 1))

    if num_outputs != 1:
        raise ValueError("Day 2 supports binary classification only: model.num_outputs must be 1")

    if backbone == "resnet50":
        return build_resnet50(pretrained=pretrained, freeze_backbone=freeze_backbone, num_outputs=num_outputs)

    raise ValueError(f"Unsupported backbone for Day 2: {backbone!r}. Use 'resnet50'.")


def build_resnet50(*, pretrained: bool, freeze_backbone: bool, num_outputs: int = 1) -> nn.Module:
    """Build ResNet-50 with one-logit binary classification head."""
    try:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
    except AttributeError:
        model = models.resnet50(pretrained=pretrained)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_outputs)
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable}


def logits_to_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits.view(-1))
