"""Paneles imagen | referencia | predicción | errores para imágenes de un split.

Uso: python scripts/visualize.py --run m1_segformer_t3_dev500_s0 [--split test] [--n 6]
Escribe PNG en $OUT_ROOT/results/<run>/vis/.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from weedseg.datasets import build_dataset
from weedseg.datasets.labels import IGNORE
from weedseg.evaluate import sliding_window
from weedseg.models import build_model

# Sin naranja ni azul-naranja.
COLORS = {"soil": (0, 0, 0), "crop": (40, 160, 60), "weed": (200, 40, 40), "nlw": (230, 210, 40),
          "blw": (200, 40, 160)}


def overlay(img, mask, classes, alpha=0.65):
    out = img.copy()
    for i, c in enumerate(classes):
        if c == "soil":
            continue
        k = mask == i
        out[k] = ((1 - alpha) * img[k] + alpha * np.array(COLORS[c])).astype(np.uint8)
    out[mask == IGNORE] = (0.5 * img[mask == IGNORE] + 0.5 * np.array([128, 128, 128])).astype(np.uint8)
    return out


def label(panel, text):
    cv2.putText(panel, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.putText(panel, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 2, cv2.LINE_AA)
    return panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    run = Path(os.path.expanduser(os.environ.get("OUT_ROOT", "~/weedseg_runs"))) / "results" / args.run
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ds = build_dataset(cfg, args.split, train=False)
    device = torch.device("cuda")
    model = build_model(cfg, len(ds.classes)).to(device).eval()
    model.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)["model"])

    # Imágenes con más maleza (las más informativas), entre las del split.
    weed_ids = [i for i, c in enumerate(ds.classes) if c not in ("soil", "crop")]
    scores = []
    for j, name in enumerate(ds.names):
        _, m = ds.load(name)
        scores.append((np.isin(m, weed_ids).sum(), j))
    picks = [j for _, j in sorted(scores, reverse=True)[:args.n]]

    out_dir = run / "vis"
    out_dir.mkdir(exist_ok=True)
    e = cfg["eval"]
    for j in picks:
        b = ds[j]
        img, gt = ds.load(b["name"])
        probs = sliding_window(model, b["image"][None].to(device), len(ds.classes), e["window"], e["stride"],
                               e["batch"])
        pred = probs.argmax(0).cpu().numpy().astype(np.uint8)
        err = img.copy() // 3
        valid = gt != IGNORE
        err[valid & (pred != gt) & (gt != 0)] = (230, 40, 40)   # planta no detectada o mal clasificada
        err[valid & (pred != gt) & (gt == 0)] = (60, 120, 230)  # falso positivo sobre suelo
        panels = [label(img.copy(), "Imagen"), label(overlay(img, gt, ds.classes), "Referencia"),
                  label(overlay(img, pred, ds.classes), "Prediccion"),
                  label(err, "Errores (rojo: planta, azul: suelo)")]
        grid = np.concatenate([np.concatenate(panels[:2], 1), np.concatenate(panels[2:], 1)], 0)
        grid = cv2.resize(grid, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{b['name']}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out_dir / f"{b['name']}.jpg")


if __name__ == "__main__":
    main()
