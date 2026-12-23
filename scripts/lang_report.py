"""Tabla del método con texto (l1..l7) contra M3 por split: media±std sobre semillas.

Uso: python scripts/lang_report.py <dir_resultados> [salida.csv] [--set A|B]
  --set A: régimen de pocas etiquetas (a_<variante>_f02|f10), --set B: HR / Skeleton Recall sobre M3 (b*).
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

SPLITS = ["random", "session", "set_exp2app", "lighting_sunny2diffuse", "lighting_diffuse2sunny"]
VARIANTS = ["m3_dinov3b_frozen", "l1_names", "l2_expert", "l3_morph", "l4_waffle", "l5_learned", "l6_full",
            "l7_full_learned"]


def row(m):
    t = m["test"]
    o = t["objects"]["per_class"]
    return {"miou": t["miou"], "nlw": t["per_class"]["nlw"]["iou"], "blw": t["per_class"]["blw"]["iou"],
            "f1_nlw": o["nlw"]["f1"], "f1_blw": o["blw"]["f1"], "rec_nlw_s": o["nlw"]["recall_by_size"]["small"]}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--set")]
    global VARIANTS, SPLITS
    if "--set" in " ".join(sys.argv):
        which = sys.argv[sys.argv.index("--set") + 1]
        args = [a for a in args if a != which]
        if which == "A":
            VARIANTS = [f"a_{v}_{f}" for f in ("f02", "f10") for v in ("m3", "l1names", "l2expert", "l4waffle",
                                                                         "l5learned")]
            SPLITS = ["random", "set_exp2app"]
        else:
            VARIANTS = ["m3_dinov3b_frozen", "b1_skel01", "b2_skel03", "b3_skel10", "b4_hr", "l5_learned",
                        "l6_full"]
    root = Path(args[0])
    runs = defaultdict(list)
    for f in root.glob("*/metrics.json"):
        m = json.loads(f.read_text())
        name = m["run_name"]
        for v in VARIANTS:
            for s in SPLITS:
                if name == f"{v}_t3_{s}":
                    runs[(v, s)].append(row(m))
    keys = ["miou", "nlw", "blw", "f1_nlw", "f1_blw", "rec_nlw_s"]
    lines = ["variant,split,n," + ",".join(f"{k},{k}_std" for k in keys)]
    print(f"{'variant':18s} {'split':24s} n  " + " ".join(f"{k:>13s}" for k in keys))
    for s in SPLITS:
        for v in VARIANTS:
            rs = runs.get((v, s), [])
            if not rs:
                continue
            mu = {k: st.mean(r[k] for r in rs) for k in keys}
            sd = {k: st.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0 for k in keys}
            print(f"{v:18s} {s:24s} {len(rs)}  " + " ".join(f"{mu[k]:.3f}±{sd[k]:.3f}" for k in keys))
            lines.append(f"{v},{s},{len(rs)}," + ",".join(f"{mu[k]:.4f},{sd[k]:.4f}" for k in keys))
        print()
    # promedio de los 3 splits con cambio de dominio y brecha random - dominio
    print("Promedio de los 3 splits con cambio de dominio (exp2app, sunny2diffuse, diffuse2sunny) y brecha:")
    for v in VARIANTS:
        dom = [st.mean(r["miou"] for r in runs[(v, s)]) for s in SPLITS[2:] if runs.get((v, s))]
        nlw = [st.mean(r["nlw"] for r in runs[(v, s)]) for s in SPLITS[2:] if runs.get((v, s))]
        if len(dom) == 3 and runs.get((v, "random")):
            rnd = st.mean(r["miou"] for r in runs[(v, "random")])
            print(f"{v:18s} dom mIoU {st.mean(dom):.3f}  dom NLW {st.mean(nlw):.3f}  random {rnd:.3f}  "
                  f"brecha {rnd - st.mean(dom):.3f}")
    if len(args) > 1:
        Path(args[1]).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
