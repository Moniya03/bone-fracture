from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VALID_SPLITS = {"train", "valid", "validation", "val"}


@dataclass(frozen=True)
class MuraSample:
    image_path: Path
    label: int
    split: str
    body_part: str | None = None
    study: str | None = None


class MuraDataset(Dataset):
    """MURA image dataset with CSV-first discovery and directory fallback."""

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        transform=None,
        subset_size: int | None = None,
    ) -> None:
        normalized_split = normalize_split(split)
        self.data_root = Path(data_root).expanduser()
        self.split = normalized_split
        self.transform = transform

        if not self.data_root.exists():
            raise FileNotFoundError(
                f"MURA data root does not exist: {self.data_root}. "
                "Pass --data-root or update configs/baseline.yaml."
            )

        samples = discover_mura_samples(self.data_root, normalized_split)
        if subset_size is not None:
            if subset_size <= 0:
                raise ValueError("subset_size must be positive when provided")
            samples = samples[:subset_size]

        if not samples:
            raise ValueError(f"No MURA samples found for split={split!r} under {self.data_root}")

        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.image_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, sample.label

    def class_counts(self) -> dict[int, int]:
        counts = Counter(sample.label for sample in self.samples)
        return {0: counts.get(0, 0), 1: counts.get(1, 0)}


class MuraDatasetWithMetadata(MuraDataset):
    """MURA dataset variant that also returns sample metadata."""

    def __getitem__(self, index: int):
        image, label = super().__getitem__(index)
        sample = self.samples[index]
        metadata = {
            "image_path": str(sample.image_path),
            "split": sample.split,
            "body_part": sample.body_part,
            "study": sample.study,
        }
        return image, label, metadata


def normalize_split(split: str) -> str:
    value = split.lower()
    if value not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got {split!r}")
    return "valid" if value in {"validation", "val"} else value


def discover_mura_samples(data_root: Path, split: str) -> list[MuraSample]:
    csv_path = find_split_csv(data_root, split)
    if csv_path is not None:
        return read_samples_from_csv(data_root, csv_path, split)
    return scan_samples_from_directories(data_root, split)


def find_split_csv(data_root: Path, split: str) -> Path | None:
    candidates = [
        data_root / f"{split}_image_paths.csv",
        data_root / f"{split}_labeled_studies.csv",
    ]
    if split == "valid":
        candidates.extend(
            [
                data_root / "valid_image_paths.csv",
                data_root / "valid_labeled_studies.csv",
                data_root / "validation_image_paths.csv",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def read_samples_from_csv(data_root: Path, csv_path: Path, split: str) -> list[MuraSample]:
    samples: list[MuraSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            raw_path = row[0].strip()
            if not raw_path or raw_path.lower() in {"path", "image_path"}:
                continue

            path = resolve_mura_path(data_root, raw_path)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not path.exists():
                raise FileNotFoundError(f"CSV image path not found: {raw_path} -> {path}")

            label = parse_label(raw_path)
            samples.append(
                MuraSample(
                    image_path=path,
                    label=label,
                    split=split,
                    body_part=parse_body_part(raw_path),
                    study=parse_study(raw_path),
                )
            )
    return samples


def resolve_mura_path(data_root: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate

    joined = data_root / candidate
    if joined.exists():
        return joined

    parts = candidate.parts
    if parts and parts[0] == data_root.name:
        stripped = data_root.joinpath(*parts[1:])
        if stripped.exists():
            return stripped
        return stripped

    return joined


def scan_samples_from_directories(data_root: Path, split: str) -> list[MuraSample]:
    split_dir = data_root / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"No CSV found and split directory does not exist: {split_dir}. "
            "Expected MURA CSV files or train/valid folders."
        )

    samples: list[MuraSample] = []
    for path in sorted(iter_image_paths(split_dir)):
        label = parse_label(str(path))
        samples.append(
            MuraSample(
                image_path=path,
                label=label,
                split=split,
                body_part=parse_body_part(str(path)),
                study=parse_study(str(path)),
            )
        )
    return samples


def iter_image_paths(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def parse_label(path_text: str) -> int:
    text = path_text.lower()
    positive_tokens = ("positive", "abnormal", "fracture")
    negative_tokens = ("negative", "normal", "no_fracture")

    is_positive = any(token in text for token in positive_tokens)
    is_negative = any(token in text for token in negative_tokens)

    if is_positive and not is_negative:
        return 1
    if is_negative and not is_positive:
        return 0
    if is_positive and is_negative:
        raise ValueError(f"Ambiguous label in path: {path_text}")
    raise ValueError(
        f"Could not infer label from path: {path_text}. "
        "Expected positive/negative or abnormal/normal in path."
    )


def parse_body_part(path_text: str) -> str | None:
    for part in Path(path_text).parts:
        if part.upper().startswith("XR_"):
            return part.upper()
    return None


def parse_study(path_text: str) -> str | None:
    for part in Path(path_text).parts:
        if part.lower().startswith("study"):
            return part
    return None


def build_dataset(config: dict[str, Any], split: str, transform=None, subset_size: int | None = None) -> MuraDataset:
    data_root = config.get("paths", {}).get("data_root")
    if not data_root:
        raise KeyError("Missing config paths.data_root")
    return MuraDataset(data_root=data_root, split=split, transform=transform, subset_size=subset_size)
