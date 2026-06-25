from __future__ import annotations

import json
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            base[key] = deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike[str] | list[str]) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    with open(root / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = [path] if isinstance(path, (str, os.PathLike)) else path
    for item in paths:
        item_path = Path(item)
        if item_path.name == "default.yaml":
            continue
        with open(item_path, "r", encoding="utf-8") as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    return cfg


def save_json(obj: Mapping[str, Any], path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def resolve_data_path(path: str | os.PathLike[str], data_root: str | os.PathLike[str] | None = None) -> str:
    """Resolve dataset files for local and AutoDL server layouts."""

    raw = Path(path).expanduser()
    if raw.is_absolute():
        return str(raw)
    if raw.exists():
        return str(raw)

    root_value = os.environ.get("MGLC_DATA_ROOT") or data_root
    if root_value:
        root = Path(root_value).expanduser()
        parts = raw.parts
        rel = Path(*parts[1:]) if parts and parts[0] == "data" else raw
        candidate = root / rel
        if candidate.exists():
            return str(candidate)
        if root.exists():
            stem = rel.stem.lower()
            matches = [p for p in root.rglob("*") if p.is_file() and p.stem.lower() == stem]
            if matches:
                return str(matches[0])
        return str(candidate)
    return str(raw)


def resolve_output_dir(path: str | os.PathLike[str]) -> str:
    return str(Path(os.environ.get("MGLC_OUTPUT_DIR", str(path))).expanduser())


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)
