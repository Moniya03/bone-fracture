from __future__ import annotations

import torch

from bone_fracture.models import build_model, count_parameters


def test_resnet50_binary_forward_shape():
    config = {
        "model": {
            "backbone": "resnet50",
            "pretrained": False,
            "freeze_backbone": False,
            "num_outputs": 1,
        }
    }
    model = build_model(config)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, 224, 224))
    assert tuple(output.shape) == (2, 1)


def test_freeze_backbone_keeps_head_trainable():
    config = {
        "model": {
            "backbone": "resnet50",
            "pretrained": False,
            "freeze_backbone": True,
            "num_outputs": 1,
        }
    }
    model = build_model(config)
    counts = count_parameters(model)
    assert counts["total"] > counts["trainable"]
    assert model.fc.weight.requires_grad
    assert model.fc.bias.requires_grad
