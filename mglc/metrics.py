from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    true_ids = np.unique(y_true)
    pred_ids = np.unique(y_pred)
    true_map = {label: i for i, label in enumerate(true_ids)}
    pred_map = {label: i for i, label in enumerate(pred_ids)}
    mat = np.zeros((len(pred_ids), len(true_ids)), dtype=np.int64)
    for pred, true in zip(y_pred, y_true):
        mat[pred_map[pred], true_map[true]] += 1
    row, col = linear_sum_assignment(mat.max() - mat)
    return float(mat[row, col].sum() / len(y_true))


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_ids = np.unique(y_true)
    true_map = {label: i for i, label in enumerate(true_ids)}
    mapped_true = np.asarray([true_map[label] for label in y_true], dtype=np.int64)
    total = 0
    for cluster in np.unique(y_pred):
        labels = mapped_true[y_pred == cluster]
        if labels.size:
            total += np.bincount(labels).max()
    return float(total / len(y_true))


def evaluate_clustering(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "pur": purity_score(y_true, y_pred),
    }
