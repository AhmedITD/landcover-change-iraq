"""Display helpers: true-colour previews, coloured class maps, reprojection to
lat/lon for web maps, and the PDF report."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def hex_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def true_color(image: np.ndarray, band_names: list[str], lo: float = 2, hi: float = 98) -> np.ndarray:
    """(C,H,W) int16 Sentinel-2 -> (H,W,3) uint8 using B4,B3,B2 with a percentile stretch."""
    rgb = np.stack([image[band_names.index(b)] for b in ("B4", "B3", "B2")]).astype(np.float32)
    valid = (image != 0).any(axis=0)
    out = np.zeros(rgb.shape[1:] + (3,), dtype=np.uint8)
    if not valid.any():
        return out
    for i in range(3):
        a, b = np.percentile(rgb[i][valid], [lo, hi])
        out[..., i] = (np.clip((rgb[i] - a) / max(b - a, 1), 0, 1) * 255).astype(np.uint8)
    out[~valid] = 0
    return out


def colorize(classes: np.ndarray, colors: list[str], nodata: int = 255) -> np.ndarray:
    """(H,W) class indices -> (H,W,4) RGBA, transparent where nodata."""
    rgba = np.zeros(classes.shape + (4,), dtype=np.uint8)
    for k, c in enumerate(colors):
        rgba[classes == k] = (*hex_rgb(c), 255)
    rgba[classes == nodata, 3] = 0
    return rgba


def change_rgba(codes: np.ndarray, n_classes: int, colors: list[str], show_unchanged: bool = False) -> np.ndarray:
    """Changed pixels in the colour of their new class; unchanged faint grey or transparent."""
    rgba = np.zeros(codes.shape + (4,), dtype=np.uint8)
    valid = codes != 255
    frm, to = codes // n_classes, codes % n_classes
    if show_unchanged:
        rgba[valid & (frm == to)] = (180, 180, 180, 90)
    for k, c in enumerate(colors):
        rgba[valid & (frm != to) & (to == k)] = (*hex_rgb(c), 255)
    return rgba


def confidence_rgba(conf: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """0..1 confidence -> red (low) to green (high)."""
    import matplotlib

    rgba = (matplotlib.colormaps["RdYlGn"](np.clip(conf, 0, 1)) * 255).astype(np.uint8)
    rgba[~valid, 3] = 0
    return rgba


def downsample(arr: np.ndarray, max_side: int) -> np.ndarray:
    """Nearest-neighbour stride downsample of (H,W,...) so the longer side <= max_side."""
    step = max(1, int(np.ceil(max(arr.shape[:2]) / max_side)))
    return arr[::step, ::step]


def wgs84_bounds(profile: dict) -> list[list[float]]:
    """[[south, west], [north, east]] of a projected raster, for folium overlays."""
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds

    left, bottom, right, top = array_bounds(profile["height"], profile["width"], profile["transform"])
    west, south, east, north = transform_bounds(profile["crs"], "EPSG:4326", left, bottom, right, top)
    return [[south, west], [north, east]]


def to_wgs84(arr: np.ndarray, profile: dict, max_side: int = 1600) -> tuple[np.ndarray, list[list[float]]]:
    """Reproject an (H,W,bands) uint8 image to EPSG:4326 (nearest) for a web map overlay."""
    from rasterio.transform import array_bounds
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    src = np.moveaxis(arr, -1, 0) if arr.ndim == 3 else arr[None]
    h, w = profile["height"], profile["width"]
    scale = max(1.0, max(h, w) / max_side)
    left, bottom, right, top = array_bounds(h, w, profile["transform"])
    dst_t, dw, dh = calculate_default_transform(profile["crs"], "EPSG:4326", w, h, left, bottom, right, top,
                                                dst_width=int(w / scale), dst_height=int(h / scale))
    dst = np.zeros((src.shape[0], dh, dw), dtype=src.dtype)
    for i in range(src.shape[0]):
        reproject(src[i], dst[i], src_transform=profile["transform"], src_crs=profile["crs"],
                  dst_transform=dst_t, dst_crs="EPSG:4326", resampling=Resampling.nearest)
    west, north = dst_t.c, dst_t.f
    east, south = west + dst_t.a * dw, north + dst_t.e * dh
    out = np.moveaxis(dst, 0, -1)
    return (out if arr.ndim == 3 else out[..., 0]), [[south, west], [north, east]]


def pdf_report(path: str | Path, title: str, previews: list[tuple[str, np.ndarray]], area_rows: list[dict],
               transition: np.ndarray, names: list[str], summary: dict, colors: list[str]) -> None:
    """A short PDF: maps, area table, transition matrix."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Patch

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle(title, fontsize=16)
        n = len(previews)
        for i, (label, img) in enumerate(previews):
            ax = fig.add_subplot(2, (n + 1) // 2, i + 1)
            ax.imshow(img)
            ax.set_title(label)
            ax.axis("off")
        fig.legend(handles=[Patch(color=c, label=nm) for nm, c in zip(names, colors)],
                   loc="lower center", ncol=len(names))
        pdf.savefig(fig)
        plt.close(fig)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.7, 8.3))
        fig.suptitle(f"{summary['changed_km2']} km² changed of {summary['analysed_km2']} km² "
                     f"({summary['changed_pct']}%)", fontsize=14)
        ax1.axis("off")
        cols = list(area_rows[0])
        t = ax1.table(cellText=[[r[c] for c in cols] for r in area_rows], colLabels=cols, loc="center")
        t.scale(1, 1.6)
        ax1.set_title("Area per class (km²)")
        im = ax2.imshow(transition, cmap="Blues")
        for i in range(len(names)):
            for j in range(len(names)):
                ax2.text(j, i, f"{transition[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax2.set_xticks(range(len(names)), names, rotation=45)
        ax2.set_yticks(range(len(names)), names)
        ax2.set_xlabel(f"to ({summary['year_b']})")
        ax2.set_ylabel(f"from ({summary['year_a']})")
        ax2.set_title("Transition matrix (km²)")
        fig.colorbar(im, ax=ax2, shrink=0.6)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
