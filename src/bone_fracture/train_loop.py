from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    training_cfg = config.get("training", {})
    lr = float(training_cfg.get("learning_rate", 1e-4))
    weight_decay = float(training_cfg.get("weight_decay", 1e-5))
    optimizer_name = str(training_cfg.get("optimizer", "adamw")).lower()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    if optimizer_name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    scheduler_name = str(config.get("training", {}).get("scheduler", "reduce_on_plateau")).lower()
    if scheduler_name in {"none", "null", ""}:
        return None
    if scheduler_name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    raise ValueError(f"Unsupported scheduler: {scheduler_name!r}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images).view(-1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.numel()
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        predictions = (torch.sigmoid(logits) >= 0.5).long()
        correct += int((predictions.cpu() == labels.long().cpu()).sum())

    return summarize_loss_accuracy(total_loss, correct, total_samples)


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().to(device)
        logits = model(images).view(-1)
        loss = criterion(logits, labels)

        batch_size = labels.numel()
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        predictions = (torch.sigmoid(logits) >= 0.5).long()
        correct += int((predictions.cpu() == labels.long().cpu()).sum())

    return summarize_loss_accuracy(total_loss, correct, total_samples)


def summarize_loss_accuracy(total_loss: float, correct: int, total_samples: int) -> dict[str, float]:
    if total_samples == 0:
        return {"loss": 0.0, "accuracy": 0.0, "samples": 0.0}
    return {
        "loss": total_loss / total_samples,
        "accuracy": correct / total_samples,
        "samples": float(total_samples),
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    config: dict[str, Any],
    epoch: int,
    metrics: dict[str, Any],
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
        "epoch": epoch,
        "metrics": metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, checkpoint_path)


def save_metrics(path: str | Path, metrics: dict[str, Any]) -> None:
    metrics_path = Path(path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
