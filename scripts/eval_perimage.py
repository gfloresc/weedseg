"""Re-evalúa en su test de CropAndWeed corridas ya entrenadas y guarda la confusión por imagen (para bootstrap).

Uso: python scripts/eval_perimage.py --runs <results>/m3_*_t3_*_s?   -> <run>/per_image_test.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    for run in map(Path, args.runs):
        out = run / "per_image_test.json"
        if out.exists() or not (run / "metrics.json").exists():
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        cfg["train"]["num_workers"] = min(cfg["train"]["num_workers"], 4)
        ds = build_dataset(cfg, cfg["data"].get("test_split", "test"), train=False)
        model = build_model(cfg, len(ds.classes)).to(device)
        model.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)["model"])
        r = evaluate(model, ds, cfg, device, per_image=True)
        out.write_text(json.dumps({"classes": ds.classes, "miou": r["miou"], "per_image": r["per_image"]}))
        print(f"{run.name}: mIoU {r['miou']:.4f} ({len(r['per_image'])} imágenes)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
