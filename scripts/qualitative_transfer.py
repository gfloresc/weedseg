"""Figura cualitativa de transferencia: WE3DS y WeedsGalore (CC BY 4.0) con referencia y predicciones a escala nativa
de modelos entrenados en CropAndWeed (random, semilla 0), más DINOv3 ajustado con 10 imágenes del destino.

Las imágenes se eligen al azar (semilla fija) entre las de test que contienen la clase de interés: una de WE3DS con
maíz, una de WE3DS con gramíneas y dos de WeedsGalore (val+test, nunca vistas en el ajuste).

Uso (GPU):  python -m scripts.qualitative_transfer --out fig_qualitative_transfer.pdf
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Patch

from scripts.qualitative_figure import CLASS_COLORS, iou, overlay
from scripts.phase1_report import style
from weedseg.datasets.external import WE3DS, WeedsGalore
from weedseg.evaluate import sliding_window
from weedseg.models import build_model

CROP = 640
COLUMNS = [("m1_segformer_t3_random_s0", "SegFormer-B2"), ("m6_segformer_b5_t3_random_s0", "SegFormer-B5"),
           ("m3_dinov3b_frozen_t3_random_s0", "DINOv3 (frozen)"),
           ("t_m3_cnw_k10_t3_{ds}_s0", "DINOv3 + 10 target labels")]


def pick(ds, cls, n, seed, frac=0.003):
    rng = np.random.default_rng(seed)
    c = [k for k, name in enumerate(ds.names) if (ds.load(name)[1] == cls).mean() > frac]
    return sorted(rng.choice(c, size=min(n, len(c)), replace=False).tolist())


def crop(gt, cls):
    if min(gt.shape) <= CROP:
        return slice(None), slice(None)
    ys, xs = np.nonzero(gt == cls)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - CROP // 2, 0, gt.shape[0] - CROP))
    x0 = int(np.clip(cx - CROP // 2, 0, gt.shape[1] - CROP))
    return slice(y0, y0 + CROP), slice(x0, x0 + CROP)


@torch.no_grad()
def predict(run: Path, ds, idx, device):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    model = build_model(cfg, 4).to(device).eval()
    model.load_state_dict(torch.load(run / "ckpt/best.pt", map_location="cpu", weights_only=False)["model"])
    e = cfg["eval"]
    out = {}
    for k in idx:
        img = ds[k]["image"][None].to(device)
        out[k] = sliding_window(model, img, 4, e["window"], e["stride"], e["batch"],
                                torch.bfloat16).argmax(0).cpu().numpy().astype(np.uint8)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.expanduser(os.environ.get("OUT_ROOT", "~/weedseg_runs")) + "/results")
    ap.add_argument("--data", default=os.path.expanduser(os.environ.get("DATA_ROOT", "~/datasets")))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fig_qualitative_transfer.pdf")
    args = ap.parse_args()
    style()
    device = torch.device("cuda")
    res, data = Path(args.results), Path(args.data)
    sets = [("we3ds", "WE3DS", WE3DS(data / "we3ds", "test"), [(1, 1), (2, 1)]),
            ("weedsgalore", "WeedsGalore", WeedsGalore(data / "weedsgalore/weedsgalore-dataset", "valtest"),
             [(2, 2)])]
    rows = []  # (etiqueta, rgb, gt, {col: pred}, clase de recorte)
    for key, label, ds, wants in sets:
        idx = []
        for cls, n in wants:
            idx += [(k, cls) for k in pick(ds, cls, n, args.seed)]
        preds = {c: predict(res / run.format(ds=key), ds, [k for k, _ in idx], device) for run, c in COLUMNS}
        for k, cls in idx:
            rgb, gt = ds.load(ds.names[k])
            rows.append((label, rgb, gt, {c: preds[c][k] for c in preds}, cls))
    ncol = 2 + len(COLUMNS)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.2 * ncol, 1.25 * len(rows) + 0.35))
    titles = ["Image", "Reference"] + [c for _, c in COLUMNS]
    for r, (label, rgb, gt, preds, cls) in enumerate(rows):
        ys, xs = crop(gt, cls)
        g = gt[ys, xs]
        panels, notes = [rgb[ys, xs], overlay(rgb[ys, xs], g)], ["", ""]
        for _, c in COLUMNS:
            p = preds[c][ys, xs].copy()
            p[g == 255] = 255
            panels.append(overlay(rgb[ys, xs], p))
            notes.append(" / ".join(f"{iou(p, g, k):.2f}" for k in (1, 2, 3) if (g == k).any()))
        for c, (ax, im, note) in enumerate(zip(axes[r], panels, notes)):
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if note:
                ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=5.2, color="white",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7))
            if r == 0:
                ax.set_title(titles[c], fontsize=6.3)
        axes[r][0].set_ylabel(label, fontsize=6.5)
    handles = [Patch(fc=CLASS_COLORS[1], label="maize"), Patch(fc=CLASS_COLORS[2], label="NLW"),
               Patch(fc=CLASS_COLORS[3], label="BLW"), Patch(fc="#5a5a5a", label="ignored")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.15, h_pad=0.15)
    fig.savefig(args.out, dpi=300)
    print("guardado", args.out)


if __name__ == "__main__":
    main()
