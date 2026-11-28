"""Step 8: evaluate a class map against hand-labelled points (the honest test).

    python scripts/08_eval_manual.py --model unet_resnet34 --year 2025 \
        --points data/manual/points_2025.csv

points CSV columns: lon,lat,class   (class = name from config: built, vegetation, water, bare)
Draw them in QGIS or the Earth Engine code editor on top of high-resolution
imagery, export as CSV (WGS84). Use --map to evaluate any other class GeoTIFF,
e.g. the Dynamic World label raster, to compare against the labels we trained on.
"""
import argparse
import csv
import json

import _common  # noqa: F401
import numpy as np

from landcover.config import class_names, load_config, path, raster_name
from landcover.metrics import confusion_matrix, plot_confusion, scores, top_confusions


def sample(tif, lons, lats) -> np.ndarray:
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(tif) as src:
        xs, ys = transform("EPSG:4326", src.crs, lons, lats)
        return np.array([v[0] for v in src.sample(zip(xs, ys))])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--model", help="evaluate outputs/<model>/maps/class_<aoi>_<year>.tif")
    p.add_argument("--map", help="or any class GeoTIFF (band 1 = class index)")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--points", required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    names, n, ignore = class_names(cfg), len(cfg["classes"]), cfg["labels"]["ignore_index"]
    if args.map:
        tif, out = args.map, path(cfg, "outputs") / "manual_eval"
    elif args.model:
        out = path(cfg, "outputs") / args.model
        tif = out / "maps" / f"{raster_name(cfg, 'class', args.year)}.tif"
    else:
        raise SystemExit("give --model or --map")

    with open(args.points, encoding="utf-8-sig") as f:
        pts = list(csv.DictReader(f))
    unknown = {r["class"] for r in pts} - set(names)
    if unknown:
        raise SystemExit(f"unknown classes in points file: {unknown}; expected {names}")
    lons = [float(r["lon"]) for r in pts]
    lats = [float(r["lat"]) for r in pts]
    truth = np.array([names.index(r["class"]) for r in pts])
    pred = sample(tif, lons, lats)

    inside = pred != ignore
    print(f"{len(pts)} points, {int((~inside).sum())} fall on no-data and are skipped")
    cm = confusion_matrix(pred[inside], truth[inside], n, ignore)
    result = scores(cm, names)
    result["top_confusions"] = top_confusions(cm, names)
    result["points"] = int(inside.sum())
    out.mkdir(parents=True, exist_ok=True)
    stem = f"manual_eval_{args.year}"
    with open(out / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot_confusion(cm, names, out / f"{stem}.png", f"Manual points {args.year}  OA {result['overall_accuracy']:.3f}")
    print(f"OA {result['overall_accuracy']:.4f}  mIoU {result['mIoU']:.4f}  mean F1 {result['mean_F1']:.4f}")


if __name__ == "__main__":
    main()
