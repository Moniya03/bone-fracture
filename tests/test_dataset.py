from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from bone_fracture.datasets import MuraDataset, parse_label
from bone_fracture.transforms import build_transforms


def create_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (32, 32), color=128).save(path)


def test_parse_label_positive_negative():
    assert parse_label("MURA-v1.1/train/XR_WRIST/patient0001/study1_positive/image1.png") == 1
    assert parse_label("MURA-v1.1/train/XR_WRIST/patient0002/study1_negative/image1.png") == 0


def test_mura_dataset_from_csv_returns_tensor(tmp_path: Path):
    root = tmp_path / "MURA-v1.1"
    positive = root / "train" / "XR_WRIST" / "patient0001" / "study1_positive" / "image1.png"
    negative = root / "train" / "XR_WRIST" / "patient0002" / "study1_negative" / "image1.png"
    create_image(positive)
    create_image(negative)

    csv_path = root / "train_image_paths.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["MURA-v1.1/train/XR_WRIST/patient0001/study1_positive/image1.png"])
        writer.writerow(["MURA-v1.1/train/XR_WRIST/patient0002/study1_negative/image1.png"])

    config = {"image": {"size": 224}, "transforms": {}}
    dataset = MuraDataset(root, split="train", transform=build_transforms(config, "valid"))

    image, label = dataset[0]
    assert len(dataset) == 2
    assert tuple(image.shape) == (3, 224, 224)
    assert label in {0, 1}
    assert dataset.class_counts() == {0: 1, 1: 1}
