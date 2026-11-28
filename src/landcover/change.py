"""Post-classification change detection between two years.

A pixel counts only when both years have imagery and the model is confident
in both (>= min_confidence). Low-confidence pixels are left out instead of
being reported as change: that removes most false "changes" caused by
classification noise.
"""
from __future__ import annotations

import numpy as np

NO_DATA = 255


def change_codes(cls_a: np.ndarray, cls_b: np.ndarray, conf_a: np.ndarray, conf_b: np.ndarray,
                 valid: np.ndarray, n_classes: int, min_conf: float) -> np.ndarray:
    """Per-pixel code = from_class * n_classes + to_class (diagonal = unchanged), 255 = excluded."""
    ok = valid & (conf_a >= min_conf) & (conf_b >= min_conf)
    codes = np.full(cls_a.shape, NO_DATA, dtype=np.uint8)
    codes[ok] = cls_a[ok].astype(np.uint8) * n_classes + cls_b[ok].astype(np.uint8)
    return codes


def transition_matrix(codes: np.ndarray, n_classes: int, pixel_km2: float) -> np.ndarray:
    """km2 that went from class i (row, year A) to class j (column, year B)."""
    v = codes[codes != NO_DATA].astype(np.int64)
    return np.bincount(v, minlength=n_classes ** 2).reshape(n_classes, n_classes) * pixel_km2


def area_table(tm: np.ndarray, names: list[str], year_a, year_b) -> list[dict]:
    a, b = tm.sum(1), tm.sum(0)
    rows = []
    for i, name in enumerate(names):
        rows.append({"class": name, f"{year_a}_km2": round(float(a[i]), 4), f"{year_b}_km2": round(float(b[i]), 4),
                     "change_km2": round(float(b[i] - a[i]), 4),
                     "change_pct": round(100 * (b[i] - a[i]) / a[i], 2) if a[i] > 0 else None})
    return rows


def summary(tm: np.ndarray, codes: np.ndarray, names: list[str], top: int = 10) -> dict:
    total = tm.sum()
    changed = total - np.trace(tm)
    off = tm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off.ravel())[::-1][:top]
    n = len(names)
    return {
        "analysed_km2": round(float(total), 4),
        "changed_km2": round(float(changed), 4),
        "changed_pct": round(100 * float(changed / total), 3) if total else None,
        "excluded_pixels": int((codes == NO_DATA).sum()),
        "top_transitions": [
            {"from": names[k // n], "to": names[k % n], "km2": round(float(off.flat[k]), 4)}
            for k in order if off.flat[k] > 0
        ],
    }


def change_preview(codes: np.ndarray, n_classes: int, colors: list[str]) -> np.ndarray:
    """RGB image: changed pixels in the colour of their NEW class, unchanged grey, excluded black."""
    rgb = np.zeros(codes.shape + (3,), dtype=np.uint8)
    valid = codes != NO_DATA
    frm, to = codes // n_classes, codes % n_classes
    rgb[valid & (frm == to)] = (200, 200, 200)
    for k, color in enumerate(colors):
        c = tuple(int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        rgb[valid & (frm != to) & (to == k)] = c
    return rgb
