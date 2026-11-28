"""Google Earth Engine side: build the images we export.

For each year we export two GeoTIFFs on the same 10 m grid:
  s2_<aoi>_<year>.tif  int16, bands = config sentinel2.bands + indices (indices x index_scale)
                       0 in every band = no data (masked by clouds everywhere in the season)
  dw_<aoi>_<year>.tif  uint8, band 1 = label (class index, 255 = ignore)
                              band 2 = confidence x 100 (share of DW images agreeing on the label)
Optional:
  ndvi_monthly_<aoi>_<year>.tif  int16, 12 bands, monthly median NDVI x index_scale, -32768 = no data
  wc_<aoi>_2021.tif              uint8, ESA WorldCover 2021 mapped to our classes (label check)
"""
from __future__ import annotations

import ee

from .config import DW_CLASSES

CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
DYNAMIC_WORLD = "GOOGLE/DYNAMICWORLD/V1"
WORLDCOVER = "ESA/WorldCover/v200"

# ESA WorldCover codes translated to the nearest Dynamic World class, so the
# same class mapping in config.yaml applies to both products.
WORLDCOVER_TO_DW = {
    10: "trees", 20: "shrub_and_scrub", 30: "grass", 40: "crops", 50: "built",
    60: "bare", 70: "snow_and_ice", 80: "water", 90: "flooded_vegetation",
    95: "trees", 100: "grass",
}

INDEX_FORMULAS = {
    "NDVI": ("B8", "B4"),    # vegetation
    "NDBI": ("B11", "B8"),   # built-up
    "MNDWI": ("B3", "B11"),  # open water (modified NDWI)
    "NDWI": ("B3", "B8"),
}


def initialize(project: str, authenticate: bool = False) -> None:
    if authenticate:
        ee.Authenticate()
    ee.Initialize(project=project)


def aoi_geometry(cfg: dict) -> ee.Geometry:
    return ee.Geometry.Rectangle(cfg["aoi"]["bbox"], proj="EPSG:4326", geodesic=False)


def season_range(year: int, season: dict) -> tuple[ee.Date, ee.Date]:
    start = ee.Date(f"{year}-{season['start']}")
    end = ee.Date(f"{year}-{season['end']}").advance(1, "day")  # filterDate end is exclusive
    return start, end


def _cloud_masked_s2(cfg: dict, aoi: ee.Geometry, start: ee.Date, end: ee.Date) -> ee.ImageCollection:
    s2cfg = cfg["sentinel2"]
    threshold = s2cfg["cloud_score_threshold"]
    col = (
        ee.ImageCollection(s2cfg["collection"])
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", s2cfg["max_cloudy_pct"]))
        .linkCollection(ee.ImageCollection(CLOUD_SCORE_PLUS), ["cs_cdf"])
    )
    return col.map(lambda img: img.updateMask(img.select("cs_cdf").gte(threshold)))


def add_indices(image: ee.Image, indices: list[str]) -> ee.Image:
    for name in indices:
        a, b = INDEX_FORMULAS[name]
        image = image.addBands(image.normalizedDifference([a, b]).rename(name))
    return image


def s2_composite(cfg: dict, aoi: ee.Geometry, year: int) -> tuple[ee.Image, ee.Number]:
    """Median composite of cloud-masked scenes in the season, plus scene count."""
    s2cfg = cfg["sentinel2"]
    start, end = season_range(year, cfg["season"])
    col = _cloud_masked_s2(cfg, aoi, start, end)
    median = add_indices(col.select(s2cfg["bands"]).median(), s2cfg["indices"])
    bands = median.select(s2cfg["bands"]).toInt16()
    indices = median.select(s2cfg["indices"]).multiply(s2cfg["index_scale"]).round().toInt16()
    # clip first, then unmask: pixels outside the AOI or cloudy all season become 0 (= no data)
    image = bands.addBands(indices).clip(aoi).unmask(0)
    return image, col.size()


def _grouped(cfg: dict, probs_by_dw: ee.Image) -> ee.Image:
    """Sum Dynamic World class probabilities into our classes (one band per class)."""
    return ee.Image.cat([
        probs_by_dw.select(c["dw"]).reduce(ee.Reducer.sum()).rename(c["name"])
        for c in cfg["classes"]
    ])


def _argmax(image: ee.Image) -> ee.Image:
    return image.toArray().arrayArgmax().arrayGet([0])


def _finish_labels(cfg: dict, label: ee.Image, confidence: ee.Image) -> ee.Image:
    ignore = cfg["labels"]["ignore_index"]
    label = label.where(confidence.lt(cfg["labels"]["dw_min_agreement"]), ignore)
    return (
        label.unmask(ignore).toUint8().rename("label")
        .addBands(confidence.multiply(100).round().unmask(0).toUint8().rename("confidence"))
    )


def dynamic_world_labels(cfg: dict, aoi: ee.Geometry, year: int) -> tuple[ee.Image, ee.Number]:
    """Season labels from Dynamic World by temporal agreement, plus image count.

    Each DW image votes for its top class (after grouping into our classes); the
    label is the most frequent vote and confidence is the share of images that
    agree with it. Averaging the probabilities instead flattens them: on the
    Baghdad AOI only 17% of pixels reached 0.6 that way, against 79% reaching
    0.7 agreement.
    """
    start, end = season_range(year, cfg["season"])
    col = ee.ImageCollection(DYNAMIC_WORLD).filterBounds(aoi).filterDate(start, end)
    votes = col.map(lambda img: _argmax(_grouped(cfg, img)).updateMask(img.select("label").mask()).rename("vote"))
    # clip before labelling so pixels outside the AOI become ignore (255), never class 0
    mode = votes.reduce(ee.Reducer.mode()).clip(aoi)
    agreement = votes.map(lambda v: v.eq(mode)).mean()
    return _finish_labels(cfg, mode, agreement), col.size()


def worldcover_labels(cfg: dict, aoi: ee.Geometry) -> ee.Image:
    """ESA WorldCover 2021 as one-hot 'probabilities' in DW order, then our mapping."""
    wc = ee.ImageCollection(WORLDCOVER).first().select("Map")
    # several WorldCover codes can map to one DW class (10 and 95 -> trees), so OR them together
    bands = []
    for dw in DW_CLASSES:
        codes = [code for code, name in WORLDCOVER_TO_DW.items() if name == dw]
        band = ee.Image(0)
        for code in codes:
            band = band.Or(wc.eq(code))
        bands.append(band.toFloat().rename(dw))
    one_hot = ee.Image.cat(bands).updateMask(wc.mask()).clip(aoi)
    grouped = _grouped(cfg, one_hot)
    # one-hot input: confidence is 1 where the WorldCover class maps to one of ours, else 0 (ignored)
    return _finish_labels(cfg, _argmax(grouped), grouped.reduce(ee.Reducer.max()))


def monthly_ndvi(cfg: dict, aoi: ee.Geometry, year: int) -> ee.Image:
    """12-band monthly NDVI, for the optional RNN extension (crops vs orchards)."""
    scale = cfg["sentinel2"]["index_scale"]
    months = []
    for m in range(1, 13):
        start = ee.Date.fromYMD(year, m, 1)
        col = _cloud_masked_s2(cfg, aoi, start, start.advance(1, "month"))
        ndvi = col.map(lambda img: img.normalizedDifference(["B8", "B4"])).median()
        months.append(ndvi.multiply(scale).round().toInt16().clip(aoi).unmask(-32768).rename(f"NDVI_{m:02d}"))
    return ee.Image.cat(months)


def export_to_drive(image: ee.Image, name: str, cfg: dict, aoi: ee.Geometry) -> ee.batch.Task:
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=name,
        folder=cfg["project"]["drive_folder"],
        fileNamePrefix=name,
        region=aoi,
        scale=cfg["aoi"]["scale"],
        crs=cfg["aoi"]["crs"],
        maxPixels=int(1e10),
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    return task
