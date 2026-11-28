"""Step 9: one table comparing every trained model (the results chapter).

    python scripts/09_compare.py

Reads outputs/*/test_metrics.json and writes outputs/comparison.csv and
outputs/comparison.png (per-class IoU per model).
"""
import argparse
import csv
import json

import _common  # noqa: F401
import numpy as np

from landcover.config import class_names, load_config, path

ORDER = ["random_forest", "mlp", "unet", "unet_resnet34_scratch", "unet_resnet34", "deeplabv3plus"]
LABELS = {
    "random_forest": "Random Forest (baseline)",
    "mlp": "MLP per pixel (Lab 6-7)",
    "unet": "U-Net from scratch",
    "unet_resnet34_scratch": "U-Net ResNet34, random init",
    "unet_resnet34": "U-Net ResNet34, ImageNet pretrained",
    "deeplabv3plus": "DeepLabV3+ ResNet34",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    out, names = path(cfg, "outputs"), class_names(cfg)

    found = {d.parent.name: json.loads(d.read_text()) for d in out.glob("*/test_metrics.json")}
    models = [m for m in ORDER if m in found] + sorted(set(found) - set(ORDER))
    if not models:
        raise SystemExit("no outputs/*/test_metrics.json yet")

    rows = []
    for m in models:
        r = found[m]
        row = {"model": LABELS.get(m, m), "key": m, "mIoU": round(r["mIoU"], 4),
               "overall_accuracy": round(r["overall_accuracy"], 4), "mean_F1": round(r["mean_F1"], 4)}
        for n in names:
            row[f"IoU_{n}"] = r["per_class"][n]["IoU"]
        rows.append(row)
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / len(rows)
    x = np.arange(len(names) + 1)
    for i, r in enumerate(rows):
        vals = [r[f"IoU_{n}"] or 0 for n in names] + [r["mIoU"]]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=r["model"])
    ax.set_xticks(x, names + ["mIoU"])
    ax.set_ylabel("IoU on test blocks")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)

    for r in rows:
        print(f"{r['model']:40s} mIoU {r['mIoU']:.4f}  OA {r['overall_accuracy']:.4f}  F1 {r['mean_F1']:.4f}")
    print(f"written {out / 'comparison.csv'}")


if __name__ == "__main__":
    main()
