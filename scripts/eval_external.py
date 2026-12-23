"""Evalúa corridas ya entrenadas en CropAndWeed sobre un dataset externo, sin reentrenar, a varias escalas.

Uso: python scripts/eval_external.py --dataset weedsgalore --root <dir> --split test --scales 1 2 3 \
         --runs <results>/m1_*_t3_random_s* ...
Escribe <run>/ext_<dataset>_<split>.json con {escala: métricas}. Omite las escalas ya evaluadas.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weedseg.datasets.external import ACRE, WE3DS, WeedsGalore  # noqa: E402
from weedseg.evaluate import evaluate  # noqa: E402
from weedseg.models import build_model  # noqa: E402

DATASETS = {"weedsgalore": WeedsGalore, "we3ds": WE3DS, "acre": ACRE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0])
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    ds = DATASETS[args.dataset](args.root, args.split)
    print(f"{args.dataset}/{args.split}: {len(ds)} imágenes", flush=True)
    for run in map(Path, args.runs):
        if not (run / "metrics.json").exists():
            print(f"{run.name}: sin metrics.json, se omite", flush=True)
            continue
        out = run / f"ext_{args.dataset}_{args.split}.json"
        res = json.loads(out.read_text()) if out.exists() else {}
        todo = [s for s in args.scales if f"{s:g}" not in res]
        if not todo:
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        cfg["train"]["num_workers"] = min(cfg["train"]["num_workers"], 4)
        model = build_model(cfg, len(ds.classes)).to(device)
        model.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)["model"])
        for s in todo:
            r = evaluate(model, ds, cfg, device, objects=True, scale=s)
            res[f"{s:g}"] = r
            out.write_text(json.dumps(res, indent=2))
            pc = r["per_class"]
            print(f"{run.name} x{s:g}: mIoU {r['miou']:.3f} crop {pc['crop']['iou']:.3f} nlw {pc['nlw']['iou']:.3f} "
                  f"blw {pc['blw']['iou']:.3f}" + (f" | sin verde no etiquetado: mIoU {r['veg_ignore']['miou']:.3f}"
                                                   if "veg_ignore" in r else ""), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
