"""Step 5: evaluate a trained model on the held-out test blocks (Dynamic World labels).

    python scripts/05_evaluate.py --model unet_resnet34

Writes outputs/<model>/test_metrics.json and confusion_matrix.png.
For the honest evaluation against hand-drawn labels use 08_eval_manual.py.
"""
import argparse
import json

import _common  # noqa: F401
from torch.utils.data import DataLoader

from landcover.config import load_config, path
from landcover.dataset import PatchDataset
from landcover.engine import evaluate, get_device
from landcover.losses import DiceCELoss
from landcover.metrics import plot_confusion, top_confusions
from landcover.predict import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--model", required=True, help="folder name under outputs/")
    args = p.parse_args()
    cfg = load_config(args.config)
    out = path(cfg, "outputs") / args.model
    device = get_device()
    model, ckpt = load_checkpoint(out / "best.pt", device)
    names, ignore = ckpt["class_names"], cfg["labels"]["ignore_index"]

    ds = PatchDataset(path(cfg, "patches"), "test", ckpt["stats"], ignore)
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"])
    result, cm = evaluate(model, loader, DiceCELoss(len(names), ignore).to(device), device, len(names), names, ignore)
    result["top_confusions"] = top_confusions(cm, names)
    result["confusion_matrix"] = cm.tolist()
    result["checkpoint_epoch"] = ckpt["epoch"]

    with open(out / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot_confusion(cm, names, out / "confusion_matrix.png", f"{args.model}  test mIoU {result['mIoU']:.3f}")
    print(f"{len(ds)} test patches  mIoU {result['mIoU']:.4f}  OA {result['overall_accuracy']:.4f}  "
          f"mean F1 {result['mean_F1']:.4f}")
    for name, s in result["per_class"].items():
        print(f"  {name:8s} IoU {s['IoU']}  F1 {s['F1']}  support {s['support']}")
    print("most confused:", result["top_confusions"][:3])


if __name__ == "__main__":
    main()
