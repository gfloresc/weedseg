"""Agrega results/*/metrics.json en summary.csv (una fila por corrida) y summary_agg.csv (media ± std por config)."""
import json
from pathlib import Path

import pandas as pd


def flatten(m: dict) -> dict:
    row = {k: m[k] for k in ["run_id", "run_name", "model", "treatment", "split", "seed", "iters",
                             "train_time_s"] if k in m}
    t = m["test"]
    row.update({"miou": t["miou"], "dsc_macro": t["dsc_macro"], "infer_ms": t["infer_ms_per_image"],
                "peak_mem_mb": t["peak_gpu_mem_mb"], "train_peak_mem_mb": m.get("train_peak_gpu_mem_mb")})
    for c, v in t["per_class"].items():
        for k in ["iou", "dsc", "precision", "recall"]:
            row[f"{c}_{k}"] = v[k]
    return row


def write_summary(results_dir: str | Path):
    results_dir = Path(results_dir)
    rows = [flatten(json.loads(p.read_text())) for p in sorted(results_dir.glob("*/metrics.json"))]
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "summary.csv", index=False)
    num = df.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    g = num.groupby(df["run_name"])
    agg = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_seeds"))
    agg.to_csv(results_dir / "summary_agg.csv")
