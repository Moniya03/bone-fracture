#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bone_fracture.config import apply_overrides, load_config
from bone_fracture.datasets import build_dataset
from bone_fracture.models import build_model, count_parameters
from bone_fracture.train_loop import (
    build_optimizer,
    build_scheduler,
    get_device,
    save_checkpoint,
    save_metrics,
    set_seed,
    timestamp,
    train_one_epoch,
    validate_one_epoch,
)
from bone_fracture.transforms import build_transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train binary fracture classifier.")
    parser.add_argument("--config", default="configs/baseline.yaml", help="YAML config path")
    parser.add_argument("--data-root", default=None, help="Override MURA root path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train/valid batch size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override dataloader workers")
    parser.add_argument("--subset-size", type=int, default=None, help="Use first N samples per split for smoke run")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", default=None, help="Force device, e.g. cuda or cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(
        config,
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        seed=args.seed,
    )

    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(args.device)

    training_cfg = config.get("training", {})
    validation_cfg = config.get("validation", {})
    epochs = int(args.epochs if args.epochs is not None else training_cfg.get("epochs", 1))
    train_batch_size = int(training_cfg.get("batch_size", 32))
    valid_batch_size = int(validation_cfg.get("batch_size", train_batch_size))
    num_workers = int(training_cfg.get("num_workers", 0))
    output_dir = Path(config.get("paths", {}).get("output_dir", "outputs"))
    run_id = timestamp()

    train_transform = build_transforms(config, split="train")
    valid_transform = build_transforms(config, split="valid")
    train_dataset = build_dataset(config, split="train", transform=train_transform, subset_size=args.subset_size)
    valid_dataset = build_dataset(config, split="valid", transform=valid_transform, subset_size=args.subset_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=valid_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    criterion = nn.BCEWithLogitsLoss()

    print_run_summary(
        config=config,
        device=device,
        epochs=epochs,
        train_len=len(train_dataset),
        valid_len=len(valid_dataset),
        train_counts=train_dataset.class_counts(),
        valid_counts=valid_dataset.class_counts(),
        parameter_counts=count_parameters(model),
        output_dir=output_dir,
    )

    best_valid_loss = float("inf")
    history: list[dict[str, Any]] = []
    best_checkpoint_path = output_dir / "checkpoints" / "best.pt"
    last_checkpoint_path = output_dir / "checkpoints" / "last.pt"
    metrics_path = output_dir / "metrics" / f"train_{run_id}.json"

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        valid_metrics = validate_one_epoch(model, valid_loader, criterion, device)

        if scheduler is not None:
            scheduler.step(valid_metrics["loss"])

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "valid": valid_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_record)

        print(
            f"epoch={epoch}/{epochs} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"valid_loss={valid_metrics['loss']:.4f} valid_acc={valid_metrics['accuracy']:.4f}"
        )

        save_checkpoint(
            last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            epoch=epoch,
            metrics=epoch_record,
        )

        if valid_metrics["loss"] <= best_valid_loss:
            best_valid_loss = valid_metrics["loss"]
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                epoch=epoch,
                metrics=epoch_record,
            )

        save_metrics(
            metrics_path,
            {
                "run_id": run_id,
                "config": config,
                "history": history,
                "best_valid_loss": best_valid_loss,
                "best_checkpoint": str(best_checkpoint_path),
                "last_checkpoint": str(last_checkpoint_path),
            },
        )

    print(f"Saved best checkpoint: {best_checkpoint_path}")
    print(f"Saved metrics: {metrics_path}")
    return 0


def print_run_summary(
    *,
    config: dict[str, Any],
    device: torch.device,
    epochs: int,
    train_len: int,
    valid_len: int,
    train_counts: dict[int, int],
    valid_counts: dict[int, int],
    parameter_counts: dict[str, int],
    output_dir: Path,
) -> None:
    print("Training run")
    print(f"data_root: {config['paths']['data_root']}")
    print(f"output_dir: {output_dir}")
    print(f"device: {device}")
    print(f"epochs: {epochs}")
    print(f"train_len: {train_len} class_counts={train_counts}")
    print(f"valid_len: {valid_len} class_counts={valid_counts}")
    print(f"model: {config.get('model', {}).get('backbone', 'resnet50')}")
    print(f"parameters: {parameter_counts}")


if __name__ == "__main__":
    raise SystemExit(main())
