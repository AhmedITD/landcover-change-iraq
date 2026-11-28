"""Step 3: Random Forest baseline on per-pixel band values + indices.

    python scripts/03_train_rf.py

This is the method most Baghdad land-cover studies use, so it is the bar the
deep models have to beat. Results go to outputs/random_forest/.
"""
import argparse
import json

import _common  # noqa: F401
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from landcover.config import class_names, load_config, path
from landcover.dataset import normalize
from landcover.metrics import confusion_matrix, plot_confusion, scores, top_confusions
from landcover.patches import load_json, read_index, valid_mask


def pixels(patch_dir, rows, stats, ignore):
    for r in rows:
        d = np.load(patch_dir / r["file"])
        m = valid_mask(d["x"], d["y"], ignore)
        yield normalize(d["x"], stats)[:, m].T, d["y"][m]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    rf_cfg, ignore = cfg["random_forest"], cfg["labels"]["ignore_index"]
    names, n = class_names(cfg), len(cfg["classes"])
    patch_dir = path(cfg, "patches")
    out = path(cfg, "outputs") / "random_forest"
    out.mkdir(parents=True, exist_ok=True)
    stats = load_json(patch_dir / "stats.json")
    rng = np.random.default_rng(cfg["patches"]["seed"])

    # balanced sample: up to pixels_per_class pixels of each class
    xs, ys = zip(*pixels(patch_dir, read_index(patch_dir / "index.csv", "train"), stats, ignore))
    X, Y = np.concatenate(xs), np.concatenate(ys)
    keep = np.concatenate([rng.permutation(np.flatnonzero(Y == k))[:rf_cfg["pixels_per_class"]] for k in range(n)])
    print(f"training on {len(keep)} pixels ({np.bincount(Y[keep], minlength=n).tolist()} per class)")
    rf = RandomForestClassifier(n_estimators=rf_cfg["n_estimators"], n_jobs=-1, random_state=0,
                                class_weight="balanced")
    rf.fit(X[keep], Y[keep])
    del X, Y

    cm = np.zeros((n, n), dtype=np.int64)
    budget = rf_cfg["max_test_pixels"]
    for x, y in pixels(patch_dir, read_index(patch_dir / "index.csv", "test"), stats, ignore):
        if budget <= 0:
            break
        x, y = x[:budget], y[:budget]
        budget -= len(y)
        cm += confusion_matrix(rf.predict(x), y, n, ignore)

    result = scores(cm, names)
    result["top_confusions"] = top_confusions(cm, names)
    result["feature_importance"] = dict(zip(stats["bands"], np.round(rf.feature_importances_, 4).tolist()))
    with open(out / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot_confusion(cm, names, out / "confusion_matrix.png", f"Random Forest  mIoU {result['mIoU']:.3f}")
    joblib.dump(rf, out / "model.joblib")
    print(f"test mIoU {result['mIoU']:.4f}  OA {result['overall_accuracy']:.4f}")
    print("most confused:", result["top_confusions"][:3])


if __name__ == "__main__":
    main()
