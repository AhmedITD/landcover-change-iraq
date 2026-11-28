"""Step 6: classify whole scenes with a trained model.

    python scripts/06_predict.py --model unet_resnet34            # every year in config
    python scripts/06_predict.py --model unet_resnet34 --years 2025

Writes outputs/<model>/maps/class_<aoi>_<year>.tif (uint8, 255 = no data,
coloured legend embedded) and conf_<aoi>_<year>.tif (uint8, confidence x 100).
"""
import argparse

import _common  # noqa: F401
import numpy as np

from landcover import raster
from landcover.config import class_colors, load_config, path, raster_name
from landcover.engine import get_device
from landcover.predict import load_checkpoint, predict_scene


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--years", type=int, nargs="+")
    args = p.parse_args()
    cfg = load_config(args.config)
    out = path(cfg, "outputs") / args.model
    device = get_device()
    model, ckpt = load_checkpoint(out / "best.pt", device)
    n = len(ckpt["class_names"])
    colormap = {i: raster.hex_to_rgba(c) for i, c in enumerate(class_colors(cfg))}

    for year in args.years or cfg["years"]:
        image, profile = raster.read(path(cfg, "raw") / f"{raster_name(cfg, 's2', year)}.tif")
        classes, conf, nodata = predict_scene(model, image, ckpt["stats"], n, cfg["predict"]["tile"],
                                              cfg["predict"]["stride"], device)
        classes[nodata] = 255
        conf_u8 = np.round(conf * 100).astype(np.uint8)
        conf_u8[nodata] = 0
        raster.write(out / "maps" / f"{raster_name(cfg, 'class', year)}.tif", classes, profile, nodata=255,
                     colormap=colormap)
        raster.write(out / "maps" / f"{raster_name(cfg, 'conf', year)}.tif", conf_u8, profile, nodata=0)
        share = np.bincount(classes[~nodata], minlength=n) / max((~nodata).sum(), 1)
        print(f"{year}: " + "  ".join(f"{c} {s:.1%}" for c, s in zip(ckpt["class_names"], share)))


if __name__ == "__main__":
    main()
