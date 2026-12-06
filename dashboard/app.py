"""Land cover change dashboard.

    streamlit run dashboard/app.py

Reads what the pipeline wrote: data/raw/s2_*.tif (true colour) and
outputs/<model>/maps/class_*.tif + conf_*.tif. Change, areas and the
transition matrix are recomputed live for the chosen confidence threshold.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from landcover.change import area_table, change_codes, summary, transition_matrix  # noqa: E402
from landcover.config import band_names, class_colors, class_names, load_config, path, raster_name  # noqa: E402
from landcover.viz import (change_rgba, colorize, confidence_rgba, downsample, pdf_report,  # noqa: E402
                           to_wgs84, true_color, wgs84_bounds)

DISPLAY = 1400  # longest side of on-screen previews, pixels

st.set_page_config(page_title="Land cover change · Iraq", layout="wide")
cfg = load_config()
NAMES, COLORS, N = class_names(cfg), class_colors(cfg), len(cfg["classes"])
NAMES_AR = [c["name_ar"] for c in cfg["classes"]]
OUT, RAW = path(cfg, "outputs"), path(cfg, "raw")


# ---------- data loading (cached) ----------
@st.cache_data(show_spinner=False)
def read_raster(p: str, indexes=None, factor: int = 1):
    """Read (optionally decimated) bands; returns (array, profile with matching transform)."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(p) as src:
        idx = indexes or list(range(1, src.count + 1))
        h, w = src.height // factor, src.width // factor
        arr = src.read(idx, out_shape=(len(idx), h, w), resampling=Resampling.nearest)
        prof = src.profile.copy()
        prof.update(height=h, width=w, transform=src.transform * src.transform.scale(src.width / w, src.height / h))
    return arr, prof


@st.cache_data(show_spinner=False)
def true_color_preview(year: int):
    p = RAW / f"{raster_name(cfg, 's2', year)}.tif"
    if not p.exists():
        # hosted version: 3-band preview written by scripts/10_build_deploy_bundle.py
        pv = RAW.parent / "preview" / f"s2rgb_{cfg['aoi']['name']}_{year}.tif"
        if not pv.exists():
            return None, None
        arr, prof = read_raster(str(pv))
        return true_color(arr, ["B4", "B3", "B2"]), prof
    import rasterio
    with rasterio.open(p) as src:
        factor = max(1, int(np.ceil(max(src.height, src.width) / DISPLAY)))
    bands = band_names(cfg)
    arr, prof = read_raster(str(p), [bands.index(b) + 1 for b in ("B4", "B3", "B2")], factor)
    return true_color(arr, ["B4", "B3", "B2"]), prof


@st.cache_data(show_spinner=False)
def load_maps(model: str, year: int):
    maps = OUT / model / "maps"
    cls, prof = read_raster(str(maps / f"{raster_name(cfg, 'class', year)}.tif"))
    conf, _ = read_raster(str(maps / f"{raster_name(cfg, 'conf', year)}.tif"))
    return cls[0], conf[0].astype(np.float32) / 100, prof


def available():
    out = {}
    for d in sorted(OUT.glob("*/maps")):
        years = sorted(int(p.stem.rsplit("_", 1)[1]) for p in d.glob(f"class_{cfg['aoi']['name']}_*.tif"))
        if len(years) >= 2:
            out[d.parent.name] = years
    return out


def _png_b64(img: np.ndarray) -> str:
    import base64

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def compare_slider(img1: np.ndarray, img2: np.ndarray, label1: str, label2: str, width: int = 900) -> None:
    """Before/after slider in plain HTML (no CDN, works offline at the presentation)."""
    import streamlit.components.v1 as components

    height = int(width * img1.shape[0] / img1.shape[1])
    components.html(f"""
    <style>
      .cmp {{position:relative;width:{width}px;height:{height}px;overflow:hidden;user-select:none;font-family:sans-serif}}
      .cmp img {{position:absolute;top:0;left:0;width:{width}px;height:{height}px;image-rendering:pixelated}}
      .cmp .top {{clip-path:inset(0 50% 0 0)}}
      .cmp .bar {{position:absolute;top:0;left:50%;width:3px;height:100%;background:#fff;box-shadow:0 0 4px #000}}
      .cmp .lab {{position:absolute;top:8px;padding:3px 8px;background:rgba(0,0,0,.6);color:#fff;font-size:13px;border-radius:3px}}
      .cmp input {{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0}}
    </style>
    <div class="cmp">
      <img src="data:image/png;base64,{_png_b64(img2)}">
      <img class="top" id="t" src="data:image/png;base64,{_png_b64(img1)}">
      <div class="bar" id="b"></div>
      <div class="lab" style="left:8px">{label1}</div><div class="lab" style="right:8px">{label2}</div>
      <input type="range" min="0" max="100" value="50"
        oninput="t.style.clipPath='inset(0 '+(100-this.value)+'% 0 0)';b.style.left=this.value+'%'">
    </div>""", height=height + 10, width=width + 10)


def geotiff_bytes(array: np.ndarray, profile: dict, nodata) -> bytes:
    from rasterio.io import MemoryFile

    prof = profile.copy()
    prof.update(driver="GTiff", count=1, dtype=str(array.dtype), nodata=nodata, compress="deflate")
    with MemoryFile() as mem:
        with mem.open(**prof) as dst:
            dst.write(array, 1)
        return mem.read()


# ---------- sidebar ----------
st.sidebar.title("خريطة تغيّر الغطاء الأرضي")
st.sidebar.caption("Project 21 · Sentinel-2 · Iraq")
models = available()
if not models:
    st.error("No class maps found. Run scripts/06_predict.py for at least two years first.")
    st.stop()

DEFAULT_MODEL = "unet"  # best test mIoU (0.916), see outputs/comparison.csv
model = st.sidebar.selectbox("Model", list(models), index=list(models).index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0)
years = models[model]
st.sidebar.text_input("Region", cfg["aoi"]["name"], disabled=True)
c1, c2 = st.sidebar.columns(2)
year_a = c1.selectbox("From", years, index=0)
year_b = c2.selectbox("To", years, index=len(years) - 1)
min_conf = st.sidebar.slider("Min confidence (both years)", 0.0, 0.95, float(cfg["change"]["min_confidence"]), 0.05,
                             help="A pixel counts only if the model is at least this sure in both years.")
show_unchanged = st.sidebar.checkbox("Show unchanged pixels on the change map", False)
st.sidebar.markdown("**Classes**")
for nm, ar, c in zip(NAMES, NAMES_AR, COLORS):
    st.sidebar.markdown(f"<span style='color:{c}'>■</span> {nm} · {ar}", unsafe_allow_html=True)

if year_a == year_b:
    st.warning("Pick two different years.")
    st.stop()

# ---------- compute ----------
with st.spinner("Loading maps..."):
    cls_a, conf_a, prof = load_maps(model, year_a)
    cls_b, conf_b, _ = load_maps(model, year_b)
    valid = (cls_a != 255) & (cls_b != 255)
    codes = change_codes(cls_a, cls_b, conf_a, conf_b, valid, N, min_conf)
    pixel_km2 = abs(prof["transform"].a * prof["transform"].e) / 1e6
    tm = transition_matrix(codes, N, pixel_km2)
    areas = area_table(tm, NAMES, year_a, year_b)
    summ = summary(tm, codes, NAMES)
    summ.update(year_a=year_a, year_b=year_b, min_confidence=min_conf)
    rgb_a, rgb_prof = true_color_preview(year_a)
    rgb_b, _ = true_color_preview(year_b)

st.title(f"Land cover change {year_a} → {year_b}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Area analysed", f"{summ['analysed_km2']:,.1f} km²")
m2.metric("Changed", f"{summ['changed_km2']:,.1f} km²", f"{summ['changed_pct']}%", delta_color="off")
top = summ["top_transitions"][0] if summ["top_transitions"] else None
m3.metric("Largest transition", f"{top['km2']:,.1f} km²" if top else "-", f"{top['from']} → {top['to']}" if top else None,
          delta_color="off")
built = next((r for r in areas if r["class"] == "built"), None)
if built:
    m4.metric("Built-up change", f"{built['change_km2']:+,.1f} km²", f"{built['change_pct']}%" if built["change_pct"] is not None else None)

cls_a_s, cls_b_s = downsample(cls_a, DISPLAY), downsample(cls_b, DISPLAY)
codes_s, conf_a_s, conf_b_s = downsample(codes, DISPLAY), downsample(conf_a, DISPLAY), downsample(conf_b, DISPLAY)
img_cls_a, img_cls_b = colorize(cls_a_s, COLORS), colorize(cls_b_s, COLORS)
img_change = change_rgba(codes_s, N, COLORS, show_unchanged)

tab_cmp, tab_map, tab_area, tab_conf, tab_model, tab_export = st.tabs(
    ["Compare", "Map", "Areas & transitions", "Confidence", "Model", "Export"])

with tab_cmp:
    st.caption("Drag across the image to compare the two years.")
    if rgb_a is not None and rgb_b is not None:
        compare_slider(rgb_a, rgb_b, f"Sentinel-2 {year_a}", f"Sentinel-2 {year_b}")
    else:
        st.info("True-colour images not found in data/raw.")
    compare_slider(img_cls_a[..., :3], img_cls_b[..., :3], f"Classes {year_a}", f"Classes {year_b}")
    st.image(img_change, caption=f"Change {year_a} → {year_b}: changed pixels shown in the colour of their NEW class",
             width=900)

with tab_map:
    import folium
    from streamlit_folium import st_folium

    (s, w), (n, e) = wgs84_bounds(prof)
    fmap = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=11, tiles="OpenStreetMap",control_scale=True)
    folium.TileLayer("Esri.WorldImagery", name="Esri imagery (today)").add_to(fmap)
    # overlays use the downsampled arrays with a matching (coarser) profile, never full resolution
    step = max(1, int(np.ceil(max(cls_a.shape) / DISPLAY)))
    small = prof.copy()
    small.update(height=cls_a_s.shape[0], width=cls_a_s.shape[1], transform=prof["transform"] * prof["transform"].scale(step, step))
    layers = []
    if rgb_a is not None:
        layers += [(f"Sentinel-2 {year_a}", rgb_a, rgb_prof, False), (f"Sentinel-2 {year_b}", rgb_b, rgb_prof, False)]
    layers += [(f"Classes {year_a}", img_cls_a, small, False),
               (f"Classes {year_b}", img_cls_b, small, False),
               ("Confidence " + str(year_b), confidence_rgba(conf_b_s, cls_b_s != 255), small, False),
               ("Change", img_change, small, True)]
    for name, img, p, shown in layers:
        if img.shape[:2] != (p["height"], p["width"]):
            continue
        arr, bounds = to_wgs84(img, p, DISPLAY)
        folium.raster_layers.ImageOverlay(arr, bounds=bounds, name=name, opacity=0.85, show=shown,
                                          mercator_project=True).add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    st_folium(fmap, height=650, use_container_width=True, returned_objects=[])

with tab_area:
    df = pd.DataFrame(areas).set_index("class")
    st.subheader("Area per class (km²)")
    st.dataframe(df, use_container_width=True)
    st.bar_chart(df[[f"{year_a}_km2", f"{year_b}_km2"]])
    st.subheader("Transition matrix (km²): rows = class in " + str(year_a) + ", columns = class in " + str(year_b))
    tdf = pd.DataFrame(tm, index=NAMES, columns=NAMES).round(2)
    st.dataframe(tdf.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)
    st.subheader("Largest transitions")
    st.dataframe(pd.DataFrame(summ["top_transitions"]), use_container_width=True, hide_index=True)

with tab_conf:
    st.caption("Highest class probability per pixel (red = unsure, green = sure). "
               "Low-confidence pixels are left out of the change statistics.")
    c1, c2 = st.columns(2)
    c1.image(confidence_rgba(conf_a_s, cls_a_s != 255), caption=f"Confidence {year_a}", use_container_width=True)
    c2.image(confidence_rgba(conf_b_s, cls_b_s != 255), caption=f"Confidence {year_b}", use_container_width=True)
    excluded = valid & ~((conf_a >= min_conf) & (conf_b >= min_conf))
    st.write(f"{excluded.sum() * pixel_km2:,.1f} km² excluded at threshold {min_conf:.2f}.")

with tab_model:
    mdir = OUT / model
    metrics = mdir / "test_metrics.json"
    if metrics.exists():
        res = json.loads(metrics.read_text())
        a, b, c = st.columns(3)
        a.metric("Test mIoU", f"{res['mIoU']:.3f}")
        b.metric("Overall accuracy", f"{res['overall_accuracy']:.3f}")
        c.metric("Mean F1", f"{res['mean_F1']:.3f}")
        st.dataframe(pd.DataFrame(res["per_class"]).T, use_container_width=True)
    if (mdir / "confusion_matrix.png").exists():
        st.image(str(mdir / "confusion_matrix.png"), width=520)
    if (mdir / "history.csv").exists():
        h = pd.read_csv(mdir / "history.csv").set_index("epoch")
        st.line_chart(h[["train_loss", "val_loss"]])
        st.line_chart(h[["val_mIoU"]])
    comp = OUT / "comparison.csv"
    if comp.exists():
        st.subheader("All models")
        st.dataframe(pd.read_csv(comp), use_container_width=True, hide_index=True)

with tab_export:
    st.download_button("Change map (GeoTIFF)", geotiff_bytes(codes, prof, 255),
                       f"change_{cfg['aoi']['name']}_{year_a}_{year_b}.tif", "image/tiff")
    st.caption(f"Pixel value = from_class × {N} + to_class (diagonal = unchanged), 255 = excluded. Classes: "
               + ", ".join(f"{i}={n}" for i, n in enumerate(NAMES)))
    st.download_button(f"Class map {year_b} (GeoTIFF)", geotiff_bytes(cls_b, prof, 255),
                       f"class_{cfg['aoi']['name']}_{year_b}.tif", "image/tiff")
    if st.button("Build PDF report"):
        buf = io.BytesIO()
        previews = ([(f"Sentinel-2 {year_a}", rgb_a), (f"Sentinel-2 {year_b}", rgb_b)] if rgb_a is not None else [])
        previews += [(f"Classes {year_a}", img_cls_a), (f"Classes {year_b}", img_cls_b), ("Change", img_change)]
        pdf_report(buf, f"Land cover change {cfg['aoi']['name']} {year_a}-{year_b} ({model})",
                   previews, areas, tm, NAMES, summ, COLORS)
        st.download_button("Download PDF", buf.getvalue(), f"report_{year_a}_{year_b}.pdf", "application/pdf")
    st.download_button("Areas (CSV)", pd.DataFrame(areas).to_csv(index=False), f"areas_{year_a}_{year_b}.csv", "text/csv")
