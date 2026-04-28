#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bone_fracture.config import apply_overrides, load_config
from bone_fracture.datasets import build_dataset
from bone_fracture.transforms import build_transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check MURA dataset loading and batch shapes.")
    parser.add_argument("--config", default="configs/baseline.yaml", help="YAML config path")
    parser.add_argument("--data-root", default=None, help="Override MURA root path")
    parser.add_argument("--split", default="train", choices=["train", "valid", "validation", "val"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--subset-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(
        config,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )

    split = args.split
    batch_size = int(args.batch_size or config.get("training", {}).get("batch_size", 32))
    num_workers = int(args.num_workers if args.num_workers is not None else config.get("training", {}).get("num_workers", 0))

    transform = build_transforms(config, split="valid" if split in {"valid", "validation", "val"} else "train")
    dataset = build_dataset(config, split=split, transform=transform, subset_size=args.subset_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    images, labels = next(iter(loader))

    print("Dataset check OK")
    print(f"data_root: {config['paths']['data_root']}")
    print(f"split: {split}")
    print(f"dataset_length: {len(dataset)}")
    print(f"class_counts: {dataset.class_counts()}")
    print(f"batch_images_shape: {tuple(images.shape)}")
    print(f"batch_labels_shape: {tuple(labels.shape)}")
    print(f"batch_labels: {labels.tolist()}")
    print(f"image_dtype: {images.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
