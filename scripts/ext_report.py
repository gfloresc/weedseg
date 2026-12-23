"""Tabla de transferencia entre datasets: media±std sobre semillas por modelo y escala.

Uso: python scripts/ext_report.py <dir_resultados> <dataset> <split> [patrón_de_corridas ...]
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def ms(xs):
    xs = [x for x in xs if x is not None]  # F1 indefinido si no hay plantas de la clase ni predichas
    if not xs:
        return f"{'n/a':>11s}"
    return f"{st.mean(xs):.3f}±{st.stdev(xs) if len(xs) > 1 else 0:.3f}"


def main():
    root, ds, split = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    pats = sys.argv[4:] or ["*"]
    rows = defaultdict(lambda: defaultdict(list))
    for pat in pats:
        for f in sorted(root.glob(f"{pat}/ext_{ds}_{split}.json")):
            name = f.parent.name.rsplit("_s", 1)[0]
            for scale, r in json.loads(f.read_text()).items():
                pc, ob = r["per_class"], r["objects"]["per_class"]
                v = {"miou": r["miou"], "crop": pc["crop"]["iou"], "nlw": pc["nlw"]["iou"], "blw": pc["blw"]["iou"],
                     "f1_crop": ob["crop"]["f1"], "f1_nlw": ob["nlw"]["f1"], "f1_blw": ob["blw"]["f1"]}
                for k, x in v.items():
                    rows[(name, float(scale))][k].append(x)
    keys = ["miou", "crop", "nlw", "blw", "f1_crop", "f1_nlw", "f1_blw"]
    print(f"{'run':34s} esc n " + " ".join(f"{k:>11s}" for k in keys))
    for (name, scale), v in sorted(rows.items()):
        print(f"{name:34s} {scale:<3g} {len(v['miou'])} " + " ".join(ms(v[k]) for k in keys))


if __name__ == "__main__":
    main()
