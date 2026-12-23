"""Figura cualitativa: recortes de test con referencia y predicciones de varios modelos (mejor checkpoint, T3).

Las imágenes se eligen al azar (semilla fija) entre las de test con NLW y BLW presentes, no a mano. Cada recorte
se centra en la maleza; sobre cada predicción se anota el IoU de NLW/BLW dentro del recorte.

Uso (requiere GPU y los best.pt de la matriz):
  python -m scripts.qualitative_figure --splits set_exp2app lighting_diffuse2sunny --per-split 2 \
      --out paper/figures/fig_qualitative.pdf
"""
import argparse
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Patch

from scripts.phase1_report import MODELS, SPLITS, style
from weedseg.datasets import build_dataset
from weedseg.evaluate import sliding_window
from weedseg.models import build_model

CLASS_COLORS = {1: "#1a9850", 2: "#e7298a", 3: "#3b8bd9"}  # maíz, NLW, BLW (sin naranja)
CROP = 640


def overlay(rgb, mask):
    out = rgb.astype(np.float32) * 0.55
    for c, hexcol in CLASS_COLORS.items():
        col = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        m = mask == c
        out[m] = 0.25 * rgb[m] + 0.75 * col
    out[mask == 255] = 0.5 * out[mask == 255] + 0.5 * 90
    return out.clip(0, 255).astype(np.uint8)


def iou(pred, gt, c):
    v = gt != 255
    i = ((pred == c) & (gt == c) & v).sum()
    u = (((pred == c) | (gt == c)) & v).sum()
    return i / u if u else float("nan")


def pick(ds, n, seed):
    rng = np.random.default_rng(seed)
    cands = []
    for k, name in enumerate(ds.names):
        _, gt = ds.load(name)
        valid = (gt != 255).sum()
        if (gt == 2).sum() > 0.002 * valid and (gt == 3).sum() > 0.002 * valid:
            cands.append(k)
    return sorted(rng.choice(cands, size=min(n, len(cands)), replace=False).tolist())


def crop_box(gt):
    ys, xs = np.nonzero((gt == 2) | (gt == 3))
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - CROP // 2, 0, gt.shape[0] - CROP))
    x0 = int(np.clip(cx - CROP // 2, 0, gt.shape[1] - CROP))
    return slice(y0, y0 + CROP), slice(x0, x0 + CROP)


@torch.no_grad()
def predict(run: Path, names, device):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ds = build_dataset(cfg, "test", train=False)
    model = build_model(cfg, len(ds.classes)).to(device).eval()
    model.load_state_dict(torch.load(run / "ckpt/best.pt", map_location="cpu", weights_only=False)["model"])
    e = cfg["eval"]
    preds = {}
    for name in names:
        k = ds.names.index(name)
        img = ds[k]["image"][None].to(device)
        preds[name] = sliding_window(model, img, len(ds.classes), e["window"], e["stride"], e["batch"],
                                     torch.bfloat16).argmax(0).cpu().numpy().astype(np.uint8)
    del model
    torch.cuda.empty_cache()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.expanduser(os.environ.get("OUT_ROOT", "~/weedseg_runs")) + "/results")
    ap.add_argument("--splits", nargs="+", default=["set_exp2app", "lighting_diffuse2sunny"])
    ap.add_argument("--models", nargs="+", default=["m1_segformer", "m3_dinov3b_frozen", "m4_dinov3b_lora",
                                                    "m5_mambavision_t"])
    ap.add_argument("--per-split", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="paper/figures/fig_qualitative.pdf")
    args = ap.parse_args()
    style()
    device = torch.device("cuda")
    res = Path(args.results)
    rows = []  # (split, name, rgb, gt, {model: pred})
    for sp in args.splits:
        cfg = yaml.safe_load((res / f"{args.models[0]}_t3_{sp}_s0/config.yaml").read_text())
        ds = build_dataset(cfg, "test", train=False)
        names = [ds.names[k] for k in pick(ds, args.per_split, args.seed)]
        preds = {m: predict(res / f"{m}_t3_{sp}_s0", names, device) for m in args.models}
        for name in names:
            rgb, gt = ds.load(name)
            rows.append((sp, name, rgb, gt, {m: preds[m][name] for m in args.models}))
    ncol = 2 + len(args.models)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(1.18 * ncol, 1.22 * len(rows) + 0.35))
    titles = ["Image", "Reference"] + [MODELS[m][0] for m in args.models]
    for r, (sp, name, rgb, gt, preds) in enumerate(rows):
        ys, xs = crop_box(gt)
        panels = [rgb[ys, xs], overlay(rgb[ys, xs], gt[ys, xs])]
        notes = ["", ""]
        for m in args.models:
            p = preds[m][ys, xs].copy()
            p[gt[ys, xs] == 255] = 255
            panels.append(overlay(rgb[ys, xs], p))
            notes.append(f"{iou(p, gt[ys, xs], 2):.2f} / {iou(p, gt[ys, xs], 3):.2f}")
        for c, (ax, im, note) in enumerate(zip(axes[r], panels, notes)):
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if note:
                ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=5.5, color="white",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.7))
            if r == 0:
                ax.set_title(titles[c], fontsize=6.5)
        axes[r][0].set_ylabel(SPLITS[sp].replace("\n", " "), fontsize=6.5)
    handles = [Patch(fc=CLASS_COLORS[1], label="maize"), Patch(fc=CLASS_COLORS[2], label="NLW"),
               Patch(fc=CLASS_COLORS[3], label="BLW"), Patch(fc="#5a5a5a", label="ignored")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.15, h_pad=0.15)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print("guardado", args.out, [(r[0], r[1]) for r in rows])


if __name__ == "__main__":
    main()
