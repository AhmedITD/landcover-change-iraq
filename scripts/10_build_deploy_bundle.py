"""Build deploy/: the small set of files the hosted dashboard needs.

    python scripts/10_build_deploy_bundle.py

The raw Sentinel-2 composites are ~700 MB each, too big to host. This writes
a 3-band (B4, B3, B2) preview decimated to the dashboard's display size, and
copies the class/confidence maps and metrics of the deep models. The
Dockerfile copies deploy/outputs -> outputs and deploy/preview -> data/preview.
"""
from __future__ import annotations

import shutil

import numpy as np
import rasterio
from rasterio.enums import Resampling

from _common import ROOT  # noqa: F401  (puts src/ on the path)
from landcover.config import band_names, load_config, path, raster_name

MODELS = ["unet", "unet_resnet34", "unet_resnet34_scratch"]
DISPLAY = 1400  # same as dashboard/app.py
MODEL_FILES = ["test_metrics.json", "confusion_matrix.png", "history.csv"]


def main() -> None:
    cfg = load_config()
    out, raw = path(cfg, "outputs"), path(cfg, "raw")
    dst = ROOT / "deploy"
    if dst.exists():
        shutil.rmtree(dst)

    prev = dst / "preview"
    prev.mkdir(parents=True)
    bands = band_names(cfg)
    rgb = [bands.index(b) + 1 for b in ("B4", "B3", "B2")]
    for year in cfg["years"]:
        src_p = raw / f"{raster_name(cfg, 's2', year)}.tif"
        with rasterio.open(src_p) as src:
            factor = max(1, int(np.ceil(max(src.height, src.width) / DISPLAY)))
            h, w = src.height // factor, src.width // factor
            arr = src.read(rgb, out_shape=(3, h, w), resampling=Resampling.nearest)
            prof = src.profile.copy()
            prof.update(count=3, height=h, width=w, compress="deflate", tiled=False,
                        transform=src.transform * src.transform.scale(src.width / w, src.height / h))
            prof.pop("blockxsize", None), prof.pop("blockysize", None)
        p = prev / f"s2rgb_{cfg['aoi']['name']}_{year}.tif"
        with rasterio.open(p, "w", **prof) as d:
            d.write(arr)
        print(p.relative_to(ROOT), arr.shape)

    for m in MODELS:
        (dst / "outputs" / m / "maps").mkdir(parents=True)
        for f in (out / m / "maps").glob("*.tif"):
            shutil.copy2(f, dst / "outputs" / m / "maps" / f.name)
        for f in MODEL_FILES:
            if (out / m / f).exists():
                shutil.copy2(out / m / f, dst / "outputs" / m / f)
    shutil.copy2(out / "comparison.csv", dst / "outputs" / "comparison.csv")

    total = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    print(f"deploy/ written: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
