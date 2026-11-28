"""Load configs/config.yaml and expose a few derived values."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

DW_CLASSES = [
    "water", "trees", "grass", "flooded_vegetation", "crops",
    "shrub_and_scrub", "built", "bare", "snow_and_ice",
]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    used = []
    for c in cfg["classes"]:
        for dw in c["dw"]:
            if dw not in DW_CLASSES:
                raise ValueError(f"Unknown Dynamic World class '{dw}' in class '{c['name']}'")
            used.append(dw)
    dupes = {d for d in used if used.count(d) > 1}
    if dupes:
        raise ValueError(f"Dynamic World classes mapped twice: {sorted(dupes)}")
    if len(cfg["classes"]) >= cfg["labels"]["ignore_index"]:
        raise ValueError("Too many classes for the ignore index")


def class_names(cfg: dict) -> list[str]:
    return [c["name"] for c in cfg["classes"]]


def class_colors(cfg: dict) -> list[str]:
    return [c["color"] for c in cfg["classes"]]


def band_names(cfg: dict) -> list[str]:
    """Channel order of the exported Sentinel-2 GeoTIFF."""
    return list(cfg["sentinel2"]["bands"]) + list(cfg["sentinel2"]["indices"])


def path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def raster_name(cfg: dict, kind: str, year: int) -> str:
    """File name used both for the Earth Engine export and on disk, e.g. s2_baghdad_green_belt_2018."""
    return f"{kind}_{cfg['aoi']['name']}_{year}"
