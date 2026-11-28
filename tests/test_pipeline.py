"""End-to-end check on a synthetic scene (no Earth Engine, no rasterio needed).

    python -m pytest -q          or          python tests/test_pipeline.py
"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from landcover.change import area_table, change_codes, summary, transition_matrix  # noqa: E402
from landcover.config import band_names, class_names, load_config  # noqa: E402
from landcover.dataset import PatchDataset  # noqa: E402
from landcover.engine import evaluate, fit, seed_everything  # noqa: E402
from landcover.losses import DiceCELoss  # noqa: E402
from landcover.metrics import confusion_matrix, scores, top_confusions  # noqa: E402
from landcover.models import PixelMLP, UNet, build_model  # noqa: E402
from landcover.patches import (assign_blocks, channel_stats, make_patches, read_index,  # noqa: E402
                               tile_origins, write_index)
from landcover.predict import predict_scene  # noqa: E402

CFG = load_config()
N = len(CFG["classes"])
C = len(band_names(CFG))
IGNORE = CFG["labels"]["ignore_index"]


def synthetic_scene(h=512, w=512, seed=0):
    """Label = blocky random classes; each class has its own spectral signature + noise."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, N, size=(h // 32, w // 32))
    label = np.kron(coarse, np.ones((32, 32), dtype=int)).astype(np.uint8)
    signatures = rng.integers(500, 4000, size=(N, C))
    image = signatures[label].transpose(2, 0, 1) + rng.normal(0, 150, size=(C, h, w))
    image = np.clip(image, 1, 30000).astype(np.int16)
    image[:, :10, :10] = 0           # a no-data corner
    label[100:110, 100:140] = IGNORE  # low-confidence strip
    return image, label


def small_cfg():
    cfg = copy.deepcopy(CFG)
    cfg["patches"].update(size=64, stride=64, block_size=128)
    return cfg


def test_config():
    assert class_names(CFG) == ["built", "vegetation", "water", "bare"]
    assert C == 13


def test_tiles_stay_inside_blocks():
    for r, c in tile_origins(500, 700, 64, 32, 128):
        assert r // 128 == (r + 63) // 128 and c // 128 == (c + 63) // 128
        assert r + 64 <= 500 and c + 64 <= 700


def test_block_split_is_complete_and_deterministic():
    a = assign_blocks(1000, 1000, 128, CFG["patches"]["split"], 1)
    b = assign_blocks(1000, 1000, 128, CFG["patches"]["split"], 1)
    assert a == b and set(a.values()) == {"train", "val", "test"} and len(a) == 64


def test_metrics():
    t = np.array([0, 0, 1, 1, 2, IGNORE])
    p = np.array([0, 1, 1, 1, 2, 0])
    cm = confusion_matrix(p, t, 3)
    assert cm.sum() == 5 and cm[0, 1] == 1
    s = scores(cm, ["a", "b", "c"])
    assert abs(s["overall_accuracy"] - 0.8) < 1e-9
    assert abs(s["per_class"]["b"]["IoU"] - 2 / 3) < 1e-4
    assert top_confusions(cm, ["a", "b", "c"])[0] == {"true": "a", "predicted": "b", "count": 1}


def test_loss_ignores_pixels_and_backprops():
    logits = torch.randn(2, N, 16, 16, requires_grad=True)
    target = torch.randint(0, N, (2, 16, 16))
    target[0, :4] = IGNORE
    loss = DiceCELoss(N, IGNORE)(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None
    assert DiceCELoss(N, IGNORE)(logits, torch.full((2, 16, 16), IGNORE)).item() == 0.0


def test_models_output_shape():
    x = torch.randn(2, C, 64, 64)
    assert PixelMLP(C, N)(x).shape == (2, N, 64, 64)
    assert UNet(C, N, base=8)(x).shape == (2, N, 64, 64)
    assert build_model("mlp", C, N)(x).shape == (2, N, 64, 64)


def test_change_logic():
    a = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    b = np.array([[0, 0], [2, 1]], dtype=np.uint8)
    conf = np.array([[0.9, 0.9], [0.9, 0.4]])
    valid = np.ones((2, 2), bool)
    codes = change_codes(a, b, conf, np.full((2, 2), 0.9), valid, N, 0.6)
    assert codes[1, 1] == 255                    # low confidence excluded
    assert codes[0, 1] == 1 * N + 0              # vegetation -> built
    tm = transition_matrix(codes, N, 0.0001)     # 10 m pixel = 0.0001 km2
    assert abs(tm.sum() - 0.0003) < 1e-12 and abs(tm[1, 0] - 0.0001) < 1e-12
    rows = area_table(tm, class_names(CFG), 2018, 2025)
    assert rows[0]["change_km2"] == 0.0001
    s = summary(tm, codes, class_names(CFG))
    assert s["top_transitions"][0] == {"from": "vegetation", "to": "built", "km2": 0.0001}


def test_end_to_end_training_and_prediction():
    seed_everything(0)
    cfg = small_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = []
        image, label = synthetic_scene()
        blocks = assign_blocks(*label.shape, 128, cfg["patches"]["split"], 0)
        for year in (2018, 2025):
            rows += make_patches(image, label, year, tmp, cfg, blocks)
        write_index(rows, tmp / "index.csv")
        assert {r["split"] for r in rows} == {"train", "val", "test"}
        # the same location lands in the same split in both years
        by_loc = {}
        for r in rows:
            by_loc.setdefault((r["row"], r["col"]), set()).add(r["split"])
        assert all(len(s) == 1 for s in by_loc.values())

        stats = channel_stats(tmp, read_index(tmp / "index.csv", "train"), IGNORE)
        train = PatchDataset(tmp, "train", stats, IGNORE, augment=True)
        val = PatchDataset(tmp, "val", stats, IGNORE)
        x, y = train[0]
        assert x.shape == (C, 64, 64) and x.dtype == torch.float32 and y.dtype == torch.int64

        names = class_names(cfg)
        for model in (PixelMLP(C, N), UNet(C, N, base=8)):
            loss_fn = DiceCELoss(N, IGNORE)
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            hist = fit(model, DataLoader(train, batch_size=8, shuffle=True), DataLoader(val, batch_size=8),
                       loss_fn, opt, None, "cpu", 4, N, names, IGNORE, log=lambda *_: None)
            assert hist[-1]["train_loss"] < hist[0]["train_loss"]
            res, cm = evaluate(model, DataLoader(val, batch_size=8), loss_fn, "cpu", N, names, IGNORE)
            assert cm.sum() > 0
        # the per-pixel MLP should learn the synthetic spectral signatures well
        mlp = PixelMLP(C, N)
        opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
        fit(mlp, DataLoader(train, batch_size=8, shuffle=True), DataLoader(val, batch_size=8),
            DiceCELoss(N, IGNORE), opt, None, "cpu", 6, N, names, IGNORE, log=lambda *_: None)
        res, _ = evaluate(mlp, DataLoader(val, batch_size=8), DiceCELoss(N, IGNORE), "cpu", N, names, IGNORE)
        assert res["overall_accuracy"] > 0.9, res["overall_accuracy"]

        classes, conf, nodata = predict_scene(mlp.eval(), image[:, :200, :300], stats, N, tile=64, stride=48)
        assert classes.shape == (200, 300) and nodata[:10, :10].all() and not nodata[50:, 50:].any()
        assert 0 <= conf.min() and conf.max() <= 1.0001
        agree = (classes == label[:200, :300])[(~nodata) & (label[:200, :300] != IGNORE)].mean()
        assert agree > 0.9, agree


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
