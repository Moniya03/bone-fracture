from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return data


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of base with nested updates applied."""
    result = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def apply_overrides(
    config: dict[str, Any],
    *,
    data_root: str | None = None,
    output_dir: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    image_size: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Apply common CLI overrides without mutating the input config."""
    updates: dict[str, Any] = {}

    if data_root is not None:
        updates.setdefault("paths", {})["data_root"] = data_root
    if output_dir is not None:
        updates.setdefault("paths", {})["output_dir"] = output_dir
    if batch_size is not None:
        updates.setdefault("training", {})["batch_size"] = batch_size
        updates.setdefault("validation", {})["batch_size"] = batch_size
    if num_workers is not None:
        updates.setdefault("training", {})["num_workers"] = num_workers
    if image_size is not None:
        updates.setdefault("image", {})["size"] = image_size
    if seed is not None:
        updates.setdefault("project", {})["seed"] = seed

    return deep_update(config, updates)


def get_path(config: dict[str, Any], section: str, key: str) -> Path:
    """Read a path config value as Path with clear error."""
    try:
        value = config[section][key]
    except KeyError as exc:
        raise KeyError(f"Missing config value: {section}.{key}") from exc
    return Path(value)
