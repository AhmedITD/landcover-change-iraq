"""PyTorch Dataset over the .npz patches (same Dataset/DataLoader pattern as Lab 6-7)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .patches import read_index


def normalize(x: np.ndarray, stats: dict) -> np.ndarray:
    """int16 (C,H,W) -> float32 standardized; no-data pixels (all zero) -> 0."""
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    nodata = (x == 0).all(axis=0)
    out = (x.astype(np.float32) - mean) / std
    out[:, nodata] = 0.0
    return out


class PatchDataset(Dataset):
    def __init__(self, patch_dir: str | Path, split: str, stats: dict, ignore_index: int = 255,
                 augment: bool = False, rows: list[dict] | None = None):
        self.dir = Path(patch_dir)
        self.rows = rows if rows is not None else read_index(self.dir / "index.csv", split)
        self.stats = stats
        self.ignore = ignore_index
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        d = np.load(self.dir / self.rows[i]["file"])
        raw, y = d["x"], d["y"].astype(np.int64)
        y[(raw == 0).all(axis=0)] = self.ignore
        x = normalize(raw, self.stats)
        if self.augment:  # rotation and flips: satellite images have no "up"
            k = np.random.randint(4)
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
