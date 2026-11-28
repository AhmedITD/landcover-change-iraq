"""Run a trained model over a whole scene with overlapping tiles."""
from __future__ import annotations

import numpy as np
import torch

from .dataset import normalize
from .models import build_model


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # trained weights are inside the checkpoint, so no ImageNet download
    model = build_model(ckpt["model_name"], ckpt["in_channels"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile + 1, stride))
    if s[-1] != length - tile:
        s.append(length - tile)
    return s


@torch.no_grad()
def predict_scene(model, image: np.ndarray, stats: dict, n_classes: int, tile: int = 256, stride: int = 192,
                  device="cpu", batch_size: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """image (C,H,W) int16 -> (class map uint8, confidence float32, no-data mask bool).

    Softmax outputs of overlapping tiles are averaged, which removes tile-edge artefacts.
    Confidence = highest averaged class probability of the pixel.
    """
    _, h, w = image.shape
    nodata = (image == 0).all(axis=0)
    pad_h, pad_w = max(0, tile - h), max(0, tile - w)
    x_all = normalize(image, stats)
    if pad_h or pad_w:
        x_all = np.pad(x_all, ((0, 0), (0, pad_h), (0, pad_w)))
    H, W = x_all.shape[1:]
    probs = np.zeros((n_classes, H, W), dtype=np.float32)
    weight = np.zeros((H, W), dtype=np.float32)

    coords = [(r, c) for r in _starts(H, tile, stride) for c in _starts(W, tile, stride)]
    for i in range(0, len(coords), batch_size):
        batch = coords[i:i + batch_size]
        x = torch.from_numpy(np.stack([x_all[:, r:r + tile, c:c + tile] for r, c in batch])).to(device)
        p = model(x).softmax(1).cpu().numpy()
        for (r, c), pi in zip(batch, p):
            probs[:, r:r + tile, c:c + tile] += pi
            weight[r:r + tile, c:c + tile] += 1

    probs = probs[:, :h, :w] / np.maximum(weight[:h, :w], 1)
    classes = probs.argmax(0).astype(np.uint8)
    confidence = probs.max(0)
    return classes, confidence, nodata
