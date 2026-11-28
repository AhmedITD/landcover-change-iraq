"""Step 4: train a segmentation model.

    python scripts/04_train.py --model mlp
    python scripts/04_train.py --model unet
    python scripts/04_train.py --model unet_resnet34          # main model
    python scripts/04_train.py --model unet_resnet34 --epochs 2 --limit 20   # quick check

Saves outputs/<model>/best.pt (best validation mIoU), history.csv and config used.
"""
import argparse
import csv

import _common  # noqa: F401
import torch
from torch.utils.data import DataLoader

from landcover.config import class_names, load_config, path
from landcover.dataset import PatchDataset
from landcover.engine import fit, get_device, seed_everything
from landcover.losses import DiceCELoss
from landcover.models import MODEL_NAMES, build_model
from landcover.patches import load_json, save_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--model", choices=MODEL_NAMES)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--limit", type=int, help="use only N train/val patches (debugging)")
    args = p.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    model_name = args.model or tcfg["model"]
    epochs = args.epochs or tcfg["epochs"]
    batch_size = args.batch_size or tcfg["batch_size"]
    lr = args.lr or tcfg["lr"]
    ignore, names = cfg["labels"]["ignore_index"], class_names(cfg)
    n = len(names)
    seed_everything(tcfg["seed"])
    device = get_device()

    patch_dir = path(cfg, "patches")
    stats = load_json(patch_dir / "stats.json")
    train_ds = PatchDataset(patch_dir, "train", stats, ignore, augment=True)
    val_ds = PatchDataset(patch_dir, "val", stats, ignore)
    if args.limit:
        train_ds.rows, val_ds.rows = train_ds.rows[:args.limit], val_ds.rows[:args.limit]
    kw = dict(batch_size=batch_size, num_workers=tcfg["num_workers"], pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > batch_size, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    print(f"{model_name} on {device}: {len(train_ds)} train / {len(val_ds)} val patches")

    in_channels = len(stats["mean"])
    model = build_model(model_name, in_channels, n).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = DiceCELoss(n, ignore, tcfg["dice_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out = path(cfg, "outputs") / model_name
    out.mkdir(parents=True, exist_ok=True)

    def save_best(epoch, val):
        torch.save({"model_name": model_name, "in_channels": in_channels, "class_names": names,
                    "stats": stats, "epoch": epoch, "val": val, "state_dict": model.state_dict()},
                   out / "best.pt")

    history = fit(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, epochs,
                  n, names, ignore, on_best=save_best)
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    save_json(cfg, out / "config_used.json")
    best = max(history, key=lambda r: r["val_mIoU"])
    print(f"best val mIoU {best['val_mIoU']} at epoch {best['epoch']} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
