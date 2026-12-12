"""Figures for the technical report (report/figures/*.png).

    python report/make_figures.py

Reads only what the pipeline wrote (outputs/, data/patches/, deploy/preview/).
Labels are in English on purpose: matplotlib does not shape Arabic text.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NAMES = ["built", "vegetation", "water", "bare"]
LABELS = ["Built-up", "Vegetation", "Water", "Bare"]
COLORS = ["#c4281b", "#397d49", "#419bdf", "#a59b8f"]
MODELS = [("random_forest", "Random Forest"), ("mlp", "Pixel MLP"), ("unet", "U-Net (scratch)"),
          ("unet_resnet34_scratch", "ResNet34 U-Net\n(random init)"), ("unet_resnet34", "ResNet34 U-Net\n(ImageNet)")]
INK, SOFT, GRID = "#1d2b27", "#5b6662", "#e4e0d6"
ACCENT, MUTED = "#b84a24", "#9fb3ad"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK, "legend.frameon": False,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
})


def save(fig, name):
    if name.endswith(".jpg"):  # photo-like figures: JPEG keeps the PDF small
        fig.savefig(FIG / name, pil_kwargs={"quality": 86})
    else:
        fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", name)


def read(p, band=1, factor=4):
    with rasterio.open(p) as s:
        h, w = s.height // factor, s.width // factor
        return s.read(band, out_shape=(h, w), resampling=rasterio.enums.Resampling.nearest)


def stretch(rgb):
    out = np.zeros_like(rgb, dtype=np.float32)
    for i in range(3):
        b = rgb[i].astype(np.float32)
        v = b[b > 0]
        lo, hi = np.percentile(v, (2, 98))
        out[i] = np.clip((b - lo) / (hi - lo), 0, 1)
    return np.moveaxis(out, 0, -1) ** 0.9


metrics = {k: json.load(open(OUT / k / "test_metrics.json")) for k, _ in MODELS}

# 1. Study area: true colour 2018 / 2025
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
for ax, y in zip(axes, (2018, 2025)):
    with rasterio.open(ROOT / "deploy" / "preview" / f"s2rgb_baghdad_green_belt_{y}.tif") as s:
        ax.imshow(stretch(s.read()))
    ax.set_title(f"Sentinel-2 true colour, Apr-Jun {y}")
    ax.set_axis_off()
fig.tight_layout()
save(fig, "f01_true_colour.jpg")

# 2. Dynamic World labels with ignored pixels
cmap = ListedColormap(COLORS + ["#ffffff"])
fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
for ax, y in zip(axes, (2018, 2025)):
    lab = read(ROOT / "data" / "raw" / f"dw_baghdad_green_belt_{y}.tif")
    lab = np.where(lab == 255, 4, lab)
    ax.imshow(lab, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    ax.set_title(f"Training labels {y} (Dynamic World vote)")
    ax.set_axis_off()
fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, LABELS)] +
           [Patch(facecolor="#ffffff", edgecolor=SOFT, label="Ignored (agreement < 0.7)")],
           loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "f02_labels.png")

# 3. Class distribution per split
counts = json.load(open(ROOT / "data" / "patches" / "class_counts.json"))
fig, ax = plt.subplots(figsize=(8, 3.4))
splits = ["train", "val", "test"]
x = np.arange(len(splits))
left = np.zeros(len(splits))
for i, n in enumerate(NAMES):
    tot = np.array([sum(counts[s].values()) for s in splits])
    share = np.array([counts[s][n] for s in splits]) / tot * 100
    ax.barh(x, share, left=left, color=COLORS[i], label=LABELS[i], height=0.6)
    for xi, (l, v) in enumerate(zip(left, share)):
        if v > 4:
            ax.text(l + v / 2, xi, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    left += share
ax.set_yticks(x, [f"{s}\n({sum(counts[s].values()) / 1e6:.1f} M px)" for s in splits])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of labelled pixels (%)")
ax.grid(axis="y", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
save(fig, "f03_class_distribution.png")

# 4. Model comparison: mIoU and OA
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(MODELS))
miou = [metrics[k]["mIoU"] for k, _ in MODELS]
oa = [metrics[k]["overall_accuracy"] for k, _ in MODELS]
best = int(np.argmax(miou))
b1 = ax.bar(x - 0.2, miou, 0.38, color=[ACCENT if i == best else "#6d8f86" for i in x], label="mIoU")
b2 = ax.bar(x + 0.2, oa, 0.38, color=[GRID] * len(x), edgecolor="#b9b3a5", label="Overall accuracy")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.008, f"{r.get_height():.3f}", ha="center",
                fontsize=8.5, color=INK)
ax.set_xticks(x, [n for _, n in MODELS])
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Score on test split")
ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(color="#6d8f86", label="mIoU"), Patch(facecolor=GRID, edgecolor="#b9b3a5", label="Overall accuracy")],
          loc="upper left")
save(fig, "f04_model_comparison.png")

# 5. Per-class IoU per model
fig, ax = plt.subplots(figsize=(9, 3.8))
w = 0.16
shades = ["#cfc9bb", "#a9b8b2", ACCENT, "#7c9a91", "#3f6158"]
for j, (k, n) in enumerate(MODELS):
    vals = [metrics[k]["per_class"][c]["IoU"] for c in NAMES]
    ax.bar(np.arange(4) + (j - 2) * w, vals, w, color=shades[j], label=n.replace("\n", " "))
ax.set_xticks(np.arange(4), LABELS)
ax.set_ylim(0, 1.05)
ax.set_ylabel("IoU on test split")
ax.grid(axis="x", visible=False)
ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
save(fig, "f05_per_class_iou.png")

# 6. Confusion matrices (row-normalised): MLP vs U-Net
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
for ax, (k, title) in zip(axes, [("mlp", "Pixel MLP"), ("unet", "U-Net from scratch")]):
    cm = np.array(metrics[k]["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True) * 100
    ax.imshow(cmn, cmap="Greens", vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.1f}", ha="center", va="center", fontsize=9.5,
                    color="white" if cmn[i, j] > 55 else INK)
    ax.set_xticks(range(4), LABELS, rotation=20)
    ax.set_yticks(range(4), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference (Dynamic World)")
    ax.set_title(f"{title}  (mIoU {metrics[k]['mIoU']:.3f})")
    ax.grid(False)
fig.tight_layout()
save(fig, "f06_confusion.png")

# 7. Training curves
hist = {}
for k in ["mlp", "unet", "unet_resnet34_scratch", "unet_resnet34"]:
    with open(OUT / k / "history.csv") as f:
        hist[k] = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
style = {"mlp": ("#b9b3a5", "Pixel MLP"), "unet": (ACCENT, "U-Net (scratch)"),
         "unet_resnet34_scratch": ("#7c9a91", "ResNet34 U-Net (random)"), "unet_resnet34": ("#2f4f47", "ResNet34 U-Net (ImageNet)")}
for k, h in hist.items():
    c, n = style[k]
    axes[0].plot([int(r["epoch"]) for r in h], [float(r["val_mIoU"]) for r in h], "-o", ms=3, color=c, label=n, lw=1.8)
axes[0].set_title("Validation mIoU per epoch")
axes[0].set_xlabel("Epoch")
axes[0].legend(fontsize=8.5)
h = hist["unet"]
ep = [int(r["epoch"]) for r in h]
axes[1].plot(ep, [float(r["train_loss"]) for r in h], "-o", ms=3, color=INK, label="train loss")
axes[1].plot(ep, [float(r["val_loss"]) for r in h], "-o", ms=3, color=ACCENT, label="validation loss")
ax2 = axes[1].twinx()
ax2.plot(ep, [float(r["lr"]) * 1000 for r in h], "--", color=MUTED, label="learning rate (x1e-3)")
ax2.set_ylabel("learning rate (x1e-3)", color=SOFT)
ax2.grid(False)
ax2.spines["right"].set_visible(True)
axes[1].set_title("U-Net: CE + Dice loss and cosine schedule")
axes[1].set_xlabel("Epoch")
l1, n1 = axes[1].get_legend_handles_labels()
l2, n2 = ax2.get_legend_handles_labels()
axes[1].legend(l1 + l2, n1 + n2, fontsize=8.5, loc="upper right")
fig.tight_layout()
save(fig, "f07_training_curves.png")

# 8. Class maps + change map (U-Net)
maps = OUT / "unet" / "maps"
c18 = read(maps / "class_baghdad_green_belt_2018.tif")
c25 = read(maps / "class_baghdad_green_belt_2025.tif")
f18 = read(maps / "conf_baghdad_green_belt_2018.tif") / 100
f25 = read(maps / "conf_baghdad_green_belt_2025.tif") / 100
fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
for ax, a, t in zip(axes[:2], (c18, c25), ("Predicted classes 2018", "Predicted classes 2025")):
    ax.imshow(np.where(a == 255, 4, a), cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    ax.set_title(t)
    ax.set_axis_off()
ok = (c18 != 255) & (c25 != 255) & (f18 >= 0.6) & (f25 >= 0.6)
changed = ok & (c18 != c25)
rgba = np.ones(c18.shape + (4,), dtype=np.float32)
rgba[..., :3] = 0.93
rgba[ok & ~changed, :3] = 0.80
for i, col in enumerate(COLORS):
    m = changed & (c25 == i)
    rgba[m, :3] = matplotlib.colors.to_rgb(col)
axes[2].imshow(rgba, interpolation="nearest")
axes[2].set_title("Change 2018 -> 2025 (colour = new class)")
axes[2].set_axis_off()
fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, LABELS)] +
           [Patch(color="#cccccc", label="Unchanged"), Patch(facecolor="#ededed", edgecolor=SOFT, label="Excluded / low confidence")],
           loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "f08_maps.png")

# 9. Area per class 2018 vs 2025
areas = list(csv.DictReader(open(OUT / "unet" / "change_2018_2025" / "areas.csv")))
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(4)
a18 = [float(r["2018_km2"]) for r in areas]
a25 = [float(r["2025_km2"]) for r in areas]
ax.bar(x - 0.2, a18, 0.38, color=[c + "66" for c in COLORS], edgecolor=COLORS, label="2018")
ax.bar(x + 0.2, a25, 0.38, color=COLORS, label="2025")
for i, r in enumerate(areas):
    d = float(r["change_km2"])
    ax.text(i, max(a18[i], a25[i]) + 18, f"{d:+.1f} km²\n({float(r['change_pct']):+.1f}%)", ha="center", fontsize=8.5,
            color=INK, fontweight="bold")
ax.set_xticks(x, LABELS)
ax.set_ylim(0, 880)
ax.set_ylabel("Area (km²)")
ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(facecolor="#c4281b66", edgecolor="#c4281b", label="2018 (light)"),
                   Patch(color="#c4281b", label="2025 (solid)")], loc="upper left")
save(fig, "f09_areas.png")

# 10. Transition matrix
rows = list(csv.reader(open(OUT / "unet" / "change_2018_2025" / "transition_km2.csv")))
tm = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
fig, ax = plt.subplots(figsize=(5.6, 4.4))
off = tm.copy()
ax.imshow(np.log1p(tm), cmap="YlOrBr")
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{tm[i, j]:.1f}", ha="center", va="center", fontsize=10,
                color="white" if tm[i, j] > 200 else INK, fontweight="bold" if i != j and tm[i, j] > 40 else None)
ax.set_xticks(range(4), LABELS)
ax.set_yticks(range(4), LABELS)
ax.set_xlabel("Class in 2025")
ax.set_ylabel("Class in 2018")
ax.set_title("Transition matrix (km²), U-Net")
ax.grid(False)
save(fig, "f10_transitions.png")

# 0. Cover image: 2025 true colour, centre crop, no axes
with rasterio.open(ROOT / "deploy" / "preview" / "s2rgb_baghdad_green_belt_2025.tif") as s:
    img = stretch(s.read())
h, w = img.shape[:2]
crop = img[int(h * 0.22):int(h * 0.22) + int(w * 0.62), :]
plt.imsave(FIG / "f00_cover.jpg", np.clip(crop, 0, 1), pil_kwargs={"quality": 86})
print("wrote f00_cover.jpg")

# 11. Feature importance (Random Forest)
fi = metrics["random_forest"]["feature_importance"]
fig, ax = plt.subplots(figsize=(8, 3.2))
k = list(fi)
v = [fi[b] for b in k]
ax.bar(k, v, color=["#6d8f86" if b in ("NDVI", "NDBI", "MNDWI") else "#b9b3a5" for b in k])
ax.set_ylabel("Gini importance")
ax.grid(axis="x", visible=False)
ax.set_title("Random Forest feature importance (grey = bands, green = indices)")
save(fig, "f11_feature_importance.png")
