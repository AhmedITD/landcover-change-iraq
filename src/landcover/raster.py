"""Small rasterio helpers (rasterio is imported lazily so the rest of the code
and the tests run without it)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read(path: str | Path) -> tuple[np.ndarray, dict]:
    """Return (array (bands, H, W), profile)."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read(), src.profile.copy()


def write(path: str | Path, array: np.ndarray, profile: dict, nodata=None, colormap: dict | None = None) -> None:
    import rasterio

    if array.ndim == 2:
        array = array[None]
    profile = profile.copy()
    profile.update(count=array.shape[0], dtype=str(array.dtype), compress="deflate")
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile["tiled"] = False
    profile["nodata"] = nodata
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array)
        if colormap:
            dst.write_colormap(1, colormap)


def pixel_area_km2(profile: dict) -> float:
    t = profile["transform"]
    return abs(t.a * t.e) / 1e6


def same_grid(p1: dict, p2: dict) -> bool:
    return (p1["width"], p1["height"], p1["crs"], tuple(p1["transform"])[:6]) == (
        p2["width"], p2["height"], p2["crs"], tuple(p2["transform"])[:6])


def hex_to_rgba(color: str) -> tuple[int, int, int, int]:
    color = color.lstrip("#")
    return (int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16), 255)
