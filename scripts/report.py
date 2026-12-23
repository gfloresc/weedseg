"""Tabla por clase (media ± std entre semillas) a partir de $OUT_ROOT/results/<run_name>_s*/metrics.json.

Uso: python scripts/report.py m1_segformer_t3_dev500 [m1_segformer_t2_dev500 ...] [--split test]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = Path(os.path.expanduser(os.environ.get("OUT_ROOT", "~/weedseg_runs"))) / "results"
    for name in args.runs:
        ms = [json.loads(p.read_text()) for p in sorted(res.glob(f"{name}_s*/metrics.json"))]
        if not ms:
            print(f"{name}: sin resultados")
            continue
        ev = [m[args.split] for m in ms]
        f = lambda xs, d=3: f"{np.mean(xs):.{d}f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0:.{d}f}"
        print(f"\n## {name} ({args.split}, n={len(ms)} semillas: {[m['seed'] for m in ms]})\n")
        print("| Clase | IoU | DSC | Precision | Recall |\n|---|---|---|---|---|")
        for c in ev[0]["classes"]:
            print(f"| {c} | " + " | ".join(f([e["per_class"][c][k] for e in ev])
                                          for k in ["iou", "dsc", "precision", "recall"]) + " |")
        print(f"| **mIoU / DSC macro** | {f([e['miou'] for e in ev])} | {f([e['dsc_macro'] for e in ev])} | | |")
        cm = np.mean([e["confusion_row_norm"] for e in ev], axis=0)
        cls = ev[0]["classes"]
        print("\nConfusión normalizada por fila (media), filas = verdad:\n")
        print("| | " + " | ".join(cls) + " |\n" + "|---" * (len(cls) + 1) + "|")
        for c, row in zip(cls, cm):
            print(f"| {c} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
        print(f"\nEntrenamiento: {f([m['train_time_s'] / 60 for m in ms], 1)} min; "
              f"pico GPU entrenamiento {max(m['train_peak_gpu_mem_mb'] for m in ms):.0f} MB; "
              f"inferencia {f([e['infer_ms_per_image'] for e in ev], 1)} ms/imagen (1920×1088), "
              f"pico GPU inferencia {max(e['peak_gpu_mem_mb'] for e in ev):.0f} MB; "
              f"mejor iteración {[m['best_iter'] for m in ms]}")


if __name__ == "__main__":
    main()
