"""Confusion matrix, IoU and F1 (extends the Lab 6-7 confusion-matrix homework)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def confusion_matrix(pred: np.ndarray, target: np.ndarray, n: int, ignore: int = 255) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    pred, target = np.asarray(pred).ravel(), np.asarray(target).ravel()
    m = (target != ignore) & (target < n) & (pred < n)
    return np.bincount(n * target[m].astype(np.int64) + pred[m], minlength=n * n).reshape(n, n)


def scores(cm: np.ndarray, names: list[str]) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    true_n, pred_n = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (true_n + pred_n - tp)
        f1 = 2 * tp / (true_n + pred_n)
        precision = tp / pred_n
        recall = tp / true_n
    present = true_n > 0
    return {
        "overall_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mIoU": float(np.nanmean(iou[present])) if present.any() else float("nan"),
        "mean_F1": float(np.nanmean(f1[present])) if present.any() else float("nan"),
        "per_class": {
            name: {"IoU": _f(iou[i]), "F1": _f(f1[i]), "precision": _f(precision[i]),
                   "recall": _f(recall[i]), "support": int(true_n[i])}
            for i, name in enumerate(names)
        },
    }


def _f(v) -> float | None:
    return None if np.isnan(v) else round(float(v), 4)


def top_confusions(cm: np.ndarray, names: list[str], k: int = 5) -> list[dict]:
    """Most frequent off-diagonal mistakes, like the 'which digits are confused' table in Lab 6-7."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0][:k]
    return [{"true": names[t], "predicted": names[p], "count": int(off[t, p])} for t, p in idx if off[t, p] > 0]


def plot_confusion(cm: np.ndarray, names: list[str], path: str | Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 2, 1.1 * len(names) + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
