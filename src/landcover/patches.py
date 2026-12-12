  """Cut full-scene arrays into 256x256 patches with a geographic train/val/test split.

Why geographic: neighbouring patches look alike, so a random split leaks the
test area into training and inflates accuracy. The scene is divided into
blocks (block_size pixels, ~10 km); every block goes wholly to one split, and
patches never cross a block edge. Both years use the same block assignment, so
a location is in the same split for 2018 and 2025.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

INDEX_FIELDS = ["file", "split", "year", "row", "col", "valid_fraction"]


def assign_blocks(height: int, width: int, block: int, ratios: dict, seed: int) -> dict[tuple[int, int], str]:
    """Map (block_row, block_col) -> split name, shuffled with a fixed seed."""
    blocks = [(r, c) for r in range(-(-height // block)) for c in range(-(-width // block))]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    n = len(blocks)
    n_val = max(1, round(n * ratios["val"])) if n >= 3 else 0
    n_test = max(1, round(n * ratios["test"])) if n >= 3 else 0
    out = {}
    for rank, i in enumerate(order):
        split = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
        out[blocks[i]] = split
    return out


def tile_origins(height: int, width: int, size: int, stride: int, block: int):
    """Top-left corners of patches that fit in the scene and stay inside one block."""
    for r in range(0, height - size + 1, stride):
        for c in range(0, width - size + 1, stride):
            if r // block == (r + size - 1) // block and c // block == (c + size - 1) // block:
                yield r, c


def valid_mask(image: np.ndarray, label: np.ndarray, ignore: int) -> np.ndarray:
    """A pixel is usable when it has imagery (not all-zero) and a label."""
    return (image != 0).any(axis=0) & (label != ignore)


def make_patches(image: np.ndarray, label: np.ndarray, year: int, out_dir: str | Path, cfg: dict,
                 blocks: dict | None = None) -> list[dict]:
    """image (C,H,W) int16, label (H,W) uint8 -> .npz files. Returns index rows."""
    pcfg = cfg["patches"]
    ignore = cfg["labels"]["ignore_index"]
    size, stride, block = pcfg["size"], pcfg["stride"], pcfg["block_size"]
    _, h, w = image.shape
    if label.shape != (h, w):
        raise ValueError(f"image {image.shape} and label {label.shape} are not on the same grid")
    blocks = blocks or assign_blocks(h, w, block, pcfg["split"], pcfg["seed"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r, c in tile_origins(h, w, size, stride, block):
        x = image[:, r:r + size, c:c + size]
        y = label[r:r + size, c:c + size]
        frac = float(valid_mask(x, y, ignore).mean())
        if frac < pcfg["min_valid_fraction"]:
            continue
        name = f"{year}_r{r:05d}_c{c:05d}.npz"
        np.savez_compressed(out_dir / name, x=x.astype(np.int16), y=y.astype(np.uint8))
        rows.append({"file": name, "split": blocks[(r // block, c // block)], "year": year,
                     "row": r, "col": c, "valid_fraction": round(frac, 3)})
    return rows


def write_index(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_index(path: str | Path, split: str | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r["split"] == split]


def channel_stats(patch_dir: str | Path, rows: list[dict], ignore: int) -> dict:
    """Per-channel mean/std over valid pixels of the training patches."""
    patch_dir = Path(patch_dir)
    total = sq = None
    count = 0
    for row in rows:
        d = np.load(patch_dir / row["file"])
        x = d["x"].astype(np.float64)
        m = valid_mask(d["x"], d["y"], ignore)
        v = x[:, m]
        if total is None:
            total = np.zeros(x.shape[0])
            sq = np.zeros(x.shape[0])
        total += v.sum(axis=1)
        sq += (v ** 2).sum(axis=1)
        count += v.shape[1]
    if not count:
        raise ValueError("no valid training pixels")
    mean = total / count
    std = np.sqrt(np.maximum(sq / count - mean ** 2, 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist(), "pixels": int(count)}


def class_counts(patch_dir: str | Path, rows: list[dict], n_classes: int) -> list[int]:
    counts = np.zeros(n_classes, dtype=np.int64)
    for row in rows:
        y = np.load(Path(patch_dir) / row["file"])["y"]
        counts += np.bincount(y[y < n_classes].ravel(), minlength=n_classes)
    return counts.tolist()


def save_json(obj, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
