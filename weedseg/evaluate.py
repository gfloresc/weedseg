"""Evaluación por ventana deslizante sobre la imagen completa.

Uso: python -m weedseg.evaluate --config configs/x.yaml --ckpt <ruta.pt> [--split test] [--out metrics.json]
"""
import argparse
import json
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from weedseg.datasets import build_dataset
from weedseg.datasets.labels import IGNORE
from weedseg.models import build_model
from weedseg.utils.config import load_config
from weedseg.utils.metrics import ConfusionMatrix
from weedseg.utils.object_metrics import ObjectCounter


def _starts(size: int, window: int, stride: int) -> list[int]:
    if size <= window:
        return [0]
    n = math.ceil((size - window) / stride) + 1
    return sorted({min(i * stride, size - window) for i in range(n)})


@torch.no_grad()
def sliding_window(model, image: torch.Tensor, num_classes: int, window: int, stride: int, batch: int,
                   amp_dtype=torch.bfloat16) -> torch.Tensor:
    """image: [1,3,H,W] en GPU. Devuelve probabilidades promediadas [C,H,W]."""
    _, _, H, W = image.shape
    ph, pw = max(0, window - H), max(0, window - W)
    if ph or pw:
        image = F.pad(image, (0, pw, 0, ph))
    Hp, Wp = image.shape[-2:]
    coords = [(y, x) for y in _starts(Hp, window, stride) for x in _starts(Wp, window, stride)]
    probs = torch.zeros(num_classes, Hp, Wp, device=image.device)
    count = torch.zeros(1, Hp, Wp, device=image.device)
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        crops = torch.cat([image[:, :, y:y + window, x:x + window] for y, x in cs])
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(crops).float().softmax(1)
        for (y, x), p in zip(cs, out):
            probs[:, y:y + window, x:x + window] += p
            count[:, y:y + window, x:x + window] += 1
    return (probs / count)[:, :H, :W]


@torch.no_grad()
def evaluate(model, dataset, cfg: dict, device, max_images: int | None = None, objects: bool = False,
             scale: float = 1.0, per_image: bool = False, degrade: float = 1.0) -> dict:
    """scale != 1: la imagen se reescala antes de la ventana deslizante y las probabilidades vuelven a la resolución
    de la máscara, así las métricas (y los umbrales de tamaño por planta) se miden siempre en píxeles originales.
    degrade < 1: la imagen se reduce por ese factor y se vuelve a ampliar a su tamaño (pierde detalle pero conserva el
    tamaño aparente de las plantas)."""
    e = cfg["eval"]
    model.eval()
    nc = len(dataset.classes)
    cm = ConfusionMatrix(nc, IGNORE)
    cm_vi = None  # segunda máscara opcional (p. ej. vegetación sin etiqueta ignorada), misma predicción
    objs = ObjectCounter(dataset.classes, IGNORE) if objects else None
    per_img = []  # matriz de confusión por imagen (aplanada), para intervalos bootstrap sobre imágenes
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg["train"]["num_workers"],
                        pin_memory=True)
    amp = torch.bfloat16 if cfg["train"].get("amp", "bf16") == "bf16" else None
    times = []
    torch.cuda.reset_peak_memory_stats(device)
    for i, b in enumerate(loader):
        if max_images is not None and i >= max_images:
            break
        img = b["image"].to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if degrade != 1.0:
            size = img.shape[-2:]
            img = F.interpolate(img, scale_factor=degrade, mode="bilinear", align_corners=False, antialias=degrade < 1)
            img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)
        if scale != 1.0:
            H, W = img.shape[-2:]
            img = F.interpolate(img, scale_factor=scale, mode="bilinear", align_corners=False, antialias=scale < 1)
        probs = sliding_window(model, img, nc, e["window"], e["stride"], e["batch"], amp)
        if scale != 1.0:
            probs = F.interpolate(probs[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        pred = probs.argmax(0)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
        cm.update(pred.cpu(), b["mask"][0])
        if "mask_vi" in b:
            cm_vi = cm_vi or ConfusionMatrix(nc, IGNORE)
            cm_vi.update(pred.cpu(), b["mask_vi"][0])
        if per_image:
            ci = ConfusionMatrix(nc, IGNORE)
            ci.update(pred.cpu(), b["mask"][0])
            per_img.append((b["name"][0], ci.mat.flatten().tolist()))
        if objs is not None:
            objs.update(pred.cpu().numpy(), b["mask"][0].numpy())
    res = cm.compute(dataset.classes)
    if cm_vi is not None:
        res["veg_ignore"] = cm_vi.compute(dataset.classes)
    if objs is not None:
        res["objects"] = objs.compute()
    if per_image:
        res["per_image"] = per_img
    warm = times[2:] if len(times) > 4 else times  # descarta las primeras (calentamiento de cuDNN)
    res.update({"n_images": len(times), "infer_ms_per_image": 1000 * sum(warm) / len(warm),
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated(device) / 2 ** 20,
                "window": e["window"], "stride": e["stride"], "scale": scale, "degrade": degrade})
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--opts", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    device = torch.device("cuda")
    ds = build_dataset(cfg, args.split, train=False)
    model = build_model(cfg, len(ds.classes)).to(device)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    res = evaluate(model, ds, cfg, device, objects=True)
    txt = json.dumps(res, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
