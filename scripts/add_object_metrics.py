"""Agrega la métrica por planta al metrics.json de corridas ya terminadas (re-evalúa test con best.pt).

Uso: python -m scripts.add_object_metrics <run_id> [<run_id> ...]
"""
import json
import os
import sys
from pathlib import Path

import torch
import yaml

from weedseg.datasets import build_dataset
from weedseg.evaluate import evaluate
from weedseg.models import build_model


def main():
    res = Path(os.path.expanduser(os.environ.get("OUT_ROOT", "~/weedseg_runs"))) / "results"
    device = torch.device("cuda")
    for run_id in sys.argv[1:]:
        run = res / run_id
        m = json.loads((run / "metrics.json").read_text())
        if "objects" in m["test"]:
            print(f"{run_id}: ya tiene métrica por planta")
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        ds = build_dataset(cfg, "test", train=False)
        model = build_model(cfg, len(ds.classes)).to(device)
        model.load_state_dict(torch.load(run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)["model"])
        r = evaluate(model, ds, cfg, device, objects=True)
        assert abs(r["miou"] - m["test"]["miou"]) < 1e-3, (r["miou"], m["test"]["miou"])  # misma predicción
        m["test"]["objects"] = r["objects"]
        (run / "metrics.json").write_text(json.dumps(m, indent=2))
        print(run_id, {c: round(v["f1"] or 0, 3) for c, v in r["objects"]["per_class"].items()})
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
