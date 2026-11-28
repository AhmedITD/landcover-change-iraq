"""Step 2: cut the exported GeoTIFFs into 256x256 training patches.

    python scripts/02_make_patches.py

Reads data/raw/s2_<aoi>_<year>.tif and dw_<aoi>_<year>.tif for every year in
the config and writes data/patches/*.npz, index.csv (file, split, year, ...),
stats.json (per-band mean/std of the training split) and class_counts.json.
"""
import argparse

import _common  # noqa: F401

from landcover import raster
from landcover.config import band_names, class_names, load_config, path, raster_name
from landcover.patches import (assign_blocks, channel_stats, class_counts, make_patches,
                               save_json, write_index)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    raw, out = path(cfg, "raw"), path(cfg, "patches")
    pcfg, ignore = cfg["patches"], cfg["labels"]["ignore_index"]

    rows, blocks, ref_profile = [], None, None
    for year in cfg["years"]:
        img, img_prof = raster.read(raw / f"{raster_name(cfg, 's2', year)}.tif")
        lab, lab_prof = raster.read(raw / f"{raster_name(cfg, 'dw', year)}.tif")
        if img.shape[0] != len(band_names(cfg)):
            raise SystemExit(f"{year}: expected {len(band_names(cfg))} bands {band_names(cfg)}, got {img.shape[0]}")
        if not raster.same_grid(img_prof, lab_prof):
            raise SystemExit(f"{year}: Sentinel-2 and label rasters are not on the same grid")
        if ref_profile is None:
            ref_profile = img_prof
            blocks = assign_blocks(img.shape[1], img.shape[2], pcfg["block_size"], pcfg["split"], pcfg["seed"])
        elif not raster.same_grid(ref_profile, img_prof):
            raise SystemExit(f"{year} is on a different grid from {cfg['years'][0]}; re-export with the same config")
        year_rows = make_patches(img, lab[0], year, out, cfg, blocks)
        print(f"{year}: {len(year_rows)} patches")
        rows += year_rows

    write_index(rows, out / "index.csv")
    train_rows = [r for r in rows if r["split"] == "train"]
    stats = channel_stats(out, train_rows, ignore)
    stats["bands"] = band_names(cfg)
    save_json(stats, out / "stats.json")
    counts = {s: dict(zip(class_names(cfg), class_counts(out, [r for r in rows if r["split"] == s], len(cfg["classes"]))))
              for s in ("train", "val", "test")}
    save_json(counts, out / "class_counts.json")

    for s in ("train", "val", "test"):
        print(f"{s:5s} {sum(r['split'] == s for r in rows):5d} patches   pixels per class {counts[s]}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
