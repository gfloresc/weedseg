"""Reanálisis de revisión sobre el test de CropAndWeed con checkpoints ya entrenados (no reentrena).

--objects     métrica por planta corregida (v2: sin aciertos en píxeles ignorados; umbrales 0.25/0.5/0.75)
              -> <run>/objects_v2_test.json
--resolution  resolución sintética: s in {0.75, 0.5, 0.25}; 'scale' = inferencia a resolución reducida (cambia el
              tamaño aparente), 'degrade' = reducir y volver a ampliar (solo pierde detalle). Siempre se mide contra
              la máscara original. -> <run>/resolution_test.json

Uso: python scripts/eval_extra.py --objects --runs <results>/m1_*_t3_random_s?
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weedseg.datasets import build_dataset  # noqa: E402
from weedseg.evaluate import evaluate  # noqa: E402
from weedseg.models import build_model  # noqa: E402

FACTORS = (0.75, 0.5, 0.25)


def summary(r: dict) -> dict:
    keep = ("miou", "per_class", "confusion", "classes")
    return {k: r[k] for k in keep if k in r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--objects", action="store_true")
    ap.add_argument("--resolution", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    for run in map(Path, args.runs):
        todo_obj = args.objects and not (run / "objects_v2_test.json").exists()
        todo_res = args.resolution and not (run / "resolution_test.json").exists()
        if not (todo_obj or todo_res) or not (run / "metrics.json").exists():
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        cfg["train"]["num_workers"] = min(cfg["train"]["num_workers"], 4)
        ds = build_dataset(cfg, cfg["data"].get("test_split", "test"), train=False)
        model = build_model(cfg, len(ds.classes)).to(device)
        model.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)["model"])
        if todo_obj:
            r = evaluate(model, ds, cfg, device, objects=True)
            (run / "objects_v2_test.json").write_text(json.dumps({"miou": r["miou"], "objects": r["objects"]}))
            print(f"{run.name}: objetos v2 listos (mIoU {r['miou']:.4f})", flush=True)
        if todo_res:
            out = {"1": summary(evaluate(model, ds, cfg, device))}
            for s in FACTORS:
                out[f"scale_{s}"] = summary(evaluate(model, ds, cfg, device, scale=s))
                out[f"degrade_{s}"] = summary(evaluate(model, ds, cfg, device, degrade=s))
            (run / "resolution_test.json").write_text(json.dumps(out))
            print(f"{run.name}: resolución lista " +
                  " ".join(f"{k}={v['miou']:.3f}" for k, v in out.items()), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
