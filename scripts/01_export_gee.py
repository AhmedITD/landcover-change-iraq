"""Step 1: export Sentinel-2 composites and Dynamic World labels to Google Drive.

    python scripts/01_export_gee.py --dry-run            # check scene counts, export nothing
    python scripts/01_export_gee.py                      # start the export tasks
    python scripts/01_export_gee.py --worldcover --monthly-ndvi

First time on a machine add --authenticate. Watch progress at
https://code.earthengine.google.com/tasks, then download the files from the
Drive folder into data/raw/. If Earth Engine splits a big export into several
tiles (name-0000000000-0000000000.tif ...), merge them before step 2:
    python -c "import rasterio.merge as m; m.merge(['a.tif','b.tif'], dst_path='out.tif')"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from landcover import gee  # noqa: E402
from landcover.config import band_names, load_config, raster_name  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--years", type=int, nargs="+", help="override config years")
    parser.add_argument("--dry-run", action="store_true", help="print scene counts only")
    parser.add_argument("--authenticate", action="store_true")
    parser.add_argument("--worldcover", action="store_true", help="also export ESA WorldCover 2021 labels")
    parser.add_argument("--monthly-ndvi", action="store_true", help="also export 12 monthly NDVI bands per year")
    args = parser.parse_args()

    cfg = load_config(args.config)
    years = args.years or cfg["years"]
    project = cfg["project"]["gee_project"]
    if project.startswith("YOUR-"):
        sys.exit("Set project.gee_project in configs/config.yaml to your Earth Engine Cloud project id.")

    gee.initialize(project, authenticate=args.authenticate)
    aoi = gee.aoi_geometry(cfg)
    print(f"AOI {cfg['aoi']['name']} {cfg['aoi']['bbox']}  area {aoi.area(1).divide(1e6).getInfo():.0f} km2")
    print(f"Season {cfg['season']['start']} .. {cfg['season']['end']}   bands {band_names(cfg)}")

    tasks = []  # (name, task)

    def export(image, name):
        tasks.append((name, gee.export_to_drive(image, name, cfg, aoi)))

    for year in years:
        s2, n_s2 = gee.s2_composite(cfg, aoi, year)
        dw, n_dw = gee.dynamic_world_labels(cfg, aoi, year)
        n_s2, n_dw = n_s2.getInfo(), n_dw.getInfo()
        print(f"{year}: {n_s2} Sentinel-2 scenes, {n_dw} Dynamic World images")
        if n_s2 == 0 or n_dw == 0:
            print(f"  ! no data for {year}, skipping")
            continue
        if n_s2 < 5:
            print("  ! few scenes: the composite may have cloud gaps; consider widening the season")
        if args.dry_run:
            continue
        export(s2, raster_name(cfg, "s2", year))
        export(dw, raster_name(cfg, "dw", year))
        if args.monthly_ndvi:
            export(gee.monthly_ndvi(cfg, aoi, year), raster_name(cfg, "ndvi_monthly", year))

    if args.worldcover and not args.dry_run:
        export(gee.worldcover_labels(cfg, aoi), raster_name(cfg, "wc", 2021))

    for name, t in tasks:
        print(f"started {name}  id={t.id}")
    if tasks:
        print(f"\n{len(tasks)} task(s) running -> Drive folder '{cfg['project']['drive_folder']}'.")
        print("Track them at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
