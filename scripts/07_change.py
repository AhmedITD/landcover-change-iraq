"""Step 7: change map, transition matrix and areas between two years.

    python scripts/07_change.py --model unet_resnet34                 # first and last config year
    python scripts/07_change.py --model unet_resnet34 --from 2018 --to 2025 --min-conf 0.7

Writes to outputs/<model>/change_<a>_<b>/:
  change.tif           code = from*n + to per pixel (diagonal = unchanged), 255 = excluded
  change_preview.png   changed pixels in the colour of their new class
  transition_km2.csv   rows = class in year A, columns = class in year B
  areas.csv            km2 per class in both years and the difference
  summary.json         changed area and the largest transitions
"""
import argparse
import csv

import _common  # noqa: F401

from landcover import raster
from landcover.change import area_table, change_codes, change_preview, summary, transition_matrix
from landcover.config import class_colors, class_names, load_config, path, raster_name
from landcover.patches import save_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--from", dest="year_a", type=int)
    p.add_argument("--to", dest="year_b", type=int)
    p.add_argument("--min-conf", type=float)
    args = p.parse_args()
    cfg = load_config(args.config)
    a, b = args.year_a or cfg["years"][0], args.year_b or cfg["years"][-1]
    min_conf = args.min_conf if args.min_conf is not None else cfg["change"]["min_confidence"]
    names, n = class_names(cfg), len(cfg["classes"])
    maps = path(cfg, "outputs") / args.model / "maps"
    out = path(cfg, "outputs") / args.model / f"change_{a}_{b}"

    cls_a, prof = raster.read(maps / f"{raster_name(cfg, 'class', a)}.tif")
    cls_b, prof_b = raster.read(maps / f"{raster_name(cfg, 'class', b)}.tif")
    conf_a, _ = raster.read(maps / f"{raster_name(cfg, 'conf', a)}.tif")
    conf_b, _ = raster.read(maps / f"{raster_name(cfg, 'conf', b)}.tif")
    if not raster.same_grid(prof, prof_b):
        raise SystemExit("the two class maps are on different grids")
    cls_a, cls_b, conf_a, conf_b = cls_a[0], cls_b[0], conf_a[0] / 100, conf_b[0] / 100
    valid = (cls_a != 255) & (cls_b != 255)

    codes = change_codes(cls_a, cls_b, conf_a, conf_b, valid, n, min_conf)
    tm = transition_matrix(codes, n, raster.pixel_area_km2(prof))
    raster.write(out / "change.tif", codes, prof, nodata=255)

    with open(out / "transition_km2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"{a} \\ {b}"] + names)
        for i, name in enumerate(names):
            w.writerow([name] + [round(v, 4) for v in tm[i]])
    rows = area_table(tm, names, a, b)
    with open(out / "areas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = summary(tm, codes, names)
    s.update(year_a=a, year_b=b, min_confidence=min_conf)
    save_json(s, out / "summary.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(out / "change_preview.png", change_preview(codes, n, class_colors(cfg)))

    print(f"{a} -> {b}: {s['changed_km2']} km2 changed of {s['analysed_km2']} km2 analysed ({s['changed_pct']}%)")
    for t in s["top_transitions"][:5]:
        print(f"  {t['from']:6s} -> {t['to']:6s} {t['km2']:9.3f} km2")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
