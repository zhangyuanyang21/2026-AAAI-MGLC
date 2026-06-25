from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


VIEW_KEY_CANDIDATES = ("X", "x", "data", "features", "views", "X_list")
LABEL_KEY_CANDIDATES = ("Y", "y", "label", "labels", "gt", "truth", "target")


class MultiViewDataset(Dataset):
    def __init__(self, views: list[np.ndarray], labels: np.ndarray | None = None):
        if not views:
            raise ValueError("At least one view is required.")
        n = views[0].shape[0]
        for idx, view in enumerate(views):
            if view.shape[0] != n:
                raise ValueError(f"View {idx} has {view.shape[0]} rows, expected {n}.")
        self.views = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.views[0].shape[0]

    @property
    def input_dims(self) -> list[int]:
        return [int(v.shape[1]) for v in self.views]

    @property
    def num_views(self) -> int:
        return len(self.views)

    @property
    def num_clusters(self) -> int | None:
        if self.labels is None:
            return None
        return int(torch.unique(self.labels).numel())

    def __getitem__(self, index: int) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        label = torch.tensor(-1, dtype=torch.long) if self.labels is None else self.labels[index]
        return [view[index] for view in self.views], label, torch.tensor(index, dtype=torch.long)


def _as_2d_float(array: Any) -> np.ndarray:
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D view matrix, got shape {array.shape}.")
    return array.astype(np.float32)


def _normalize_views(views: list[np.ndarray], mode: str) -> list[np.ndarray]:
    if mode in ("none", None):
        return views
    out = []
    for view in views:
        if mode == "minmax":
            lo = view.min(axis=0, keepdims=True)
            hi = view.max(axis=0, keepdims=True)
            out.append((view - lo) / (hi - lo + 1e-8))
        elif mode == "l2":
            out.append(view / (np.linalg.norm(view, axis=1, keepdims=True) + 1e-8))
        elif mode == "standard":
            mean = view.mean(axis=0, keepdims=True)
            std = view.std(axis=0, keepdims=True)
            out.append((view - mean) / (std + 1e-8))
        else:
            raise ValueError(f"Unknown normalization mode: {mode}")
    return out


def _extract_labels(mapping: dict[str, Any], key: str | None) -> np.ndarray | None:
    keys = [key] if key else LABEL_KEY_CANDIDATES
    for candidate in keys:
        if candidate and candidate in mapping:
            labels = np.asarray(mapping[candidate]).squeeze()
            labels = labels.astype(np.int64)
            if labels.size and labels.min() == 1:
                labels = labels - 1
            return labels
    return None


def _mat_cell_to_views(cell: Any) -> list[np.ndarray]:
    arr = np.asarray(cell)
    if arr.dtype == object:
        return [_as_2d_float(arr.flat[i]) for i in range(arr.size)]
    if arr.ndim == 3:
        return [_as_2d_float(arr[i]) for i in range(arr.shape[0])]
    return [_as_2d_float(arr)]


def _load_mat(path: Path, views_key: str | None) -> dict[str, Any]:
    try:
        return {k: v for k, v in sio.loadmat(path).items() if not k.startswith("__")}
    except NotImplementedError:
        out: dict[str, Any] = {}
        with h5py.File(path, "r") as f:
            for key in f.keys():
                out[key] = np.array(f[key]).T
        return out


def _extract_views(mapping: dict[str, Any], key: str | None) -> list[np.ndarray]:
    if key:
        if key not in mapping:
            raise KeyError(f"views_key={key!r} not found in dataset.")
        return _mat_cell_to_views(mapping[key])
    for candidate in VIEW_KEY_CANDIDATES:
        if candidate in mapping:
            return _mat_cell_to_views(mapping[candidate])
    numbered = []
    for key_name, value in sorted(mapping.items()):
        if key_name.lower().startswith(("x", "view")):
            try:
                numbered.append(_as_2d_float(value))
            except ValueError:
                pass
    if numbered:
        return numbered
    matrices = []
    for key_name, value in mapping.items():
        if key_name in LABEL_KEY_CANDIDATES:
            continue
        try:
            matrices.append(_as_2d_float(value))
        except ValueError:
            pass
    if matrices:
        return matrices
    raise KeyError("Could not infer view matrices. Pass data.views_key in the config.")


def load_multiview_dataset(
    path: str | Path,
    views_key: str | None = None,
    labels_key: str | None = None,
    normalize: str = "standard",
) -> MultiViewDataset:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mat":
        mapping = _load_mat(path, views_key)
        views = _extract_views(mapping, views_key)
        labels = _extract_labels(mapping, labels_key)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            mapping = {k: data[k] for k in data.files}
        views = _extract_views(mapping, views_key)
        labels = _extract_labels(mapping, labels_key)
    elif suffix in (".pkl", ".pickle"):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            views = _extract_views(obj, views_key)
            labels = _extract_labels(obj, labels_key)
        elif isinstance(obj, (list, tuple)):
            views = [_as_2d_float(v) for v in obj[0]]
            labels = None if len(obj) < 2 else np.asarray(obj[1]).squeeze().astype(np.int64)
        else:
            raise TypeError(f"Unsupported pickle payload: {type(obj)!r}")
    else:
        raise ValueError(f"Unsupported dataset extension: {suffix}")
    views = _normalize_views(views, normalize)
    return MultiViewDataset(views, labels)
