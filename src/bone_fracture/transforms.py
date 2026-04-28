from __future__ import annotations

from typing import Any

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(config: dict[str, Any], split: str):
    """Build train/valid transforms for ImageNet-pretrained CNNs."""
    image_size = int(config.get("image", {}).get("size", 224))
    transform_cfg = config.get("transforms", {})

    steps = [
        transforms.Resize((image_size, image_size)),
    ]

    if split == "train":
        rotation_degrees = float(transform_cfg.get("rotation_degrees", 0))
        if rotation_degrees > 0:
            steps.append(transforms.RandomRotation(degrees=rotation_degrees))

        if bool(transform_cfg.get("horizontal_flip", False)):
            steps.append(transforms.RandomHorizontalFlip(p=0.5))

        brightness = float(transform_cfg.get("brightness", 0))
        contrast = float(transform_cfg.get("contrast", 0))
        if brightness > 0 or contrast > 0:
            steps.append(
                transforms.ColorJitter(
                    brightness=brightness if brightness > 0 else 0,
                    contrast=contrast if contrast > 0 else 0,
                )
            )

    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)
