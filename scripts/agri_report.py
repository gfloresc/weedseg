"""Métricas de relevancia agrícola a partir de las matrices de confusión de test (T3, píxeles, media de 3 semillas).

- Maleza omitida: maleza (NLW+BLW) predicha como suelo o maíz / maleza real.
- Maíz expuesto: maíz predicho como maleza / maíz real (exposición potencial del cultivo a tratamiento).
- Suelo tratado: suelo predicho como maleza / suelo real (tratamiento potencialmente innecesario).
- Tipo equivocado: maleza detectada como la otra clase de maleza (NLW<->BLW) / maleza real.
- Falsa maleza: fracción del área predicha como maleza que es suelo o maíz.
Son áreas de píxeles, no dosis de herbicida: eso dependería de la geometría del aspersor.

Uso: python -m scripts.agri_report [--tex paper/tables/tab_agri.tex]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.phase1_report import DOMAIN
from scripts.phase1_report import TAB as ALL  # M1-M11

REPO = Path(__file__).resolve().parents[1]
ROOTS = [REPO / f"results/{p}/runs" for p in ("phase1c", "phase1b", "phase1")]
SOIL, CROP, NLW, BLW = range(4)
W = [NLW, BLW]


def confusions(model: str, split: str):
    out = {}
    for root in ROOTS:
        for f in root.glob(f"{model}_t3_{split}_s[0-9]/metrics.json"):
            out.setdefault(f.parent.name, np.array(json.loads(f.read_text())["test"]["confusion"], float))
    return list(out.values())


def agri(c: np.ndarray) -> dict:
    weed = c[W].sum()
    return {"missed": c[np.ix_(W, [SOIL, CROP])].sum() / weed,
            "crop_exp": c[CROP, W].sum() / c[CROP].sum(),
            "soil_tr": c[SOIL, W].sum() / c[SOIL].sum(),
            "swap": (c[NLW, BLW] + c[BLW, NLW]) / weed,
            "false": c[np.ix_([SOIL, CROP], W)].sum() / c[:, W].sum()}


def summary(model: str, splits) -> dict | None:
    vals = []
    for s in splits:
        cs = confusions(model, s)
        if len(cs) < 3:
            return None
        vals.append({k: np.mean([agri(c)[k] for c in cs]) for k in agri(cs[0])})
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex")
    args = ap.parse_args()
    rows = []
    for m, (lab, *_) in ALL.items():
        r, d = summary(m, ["random"]), summary(m, DOMAIN)
        if r and d:
            rows.append((lab, r, d))
            print(lab, {k: round(100 * v, 3) for k, v in r.items()}, {k: round(100 * v, 3) for k, v in d.items()})
    if args.tex:
        pct = lambda x, n=1: f"{100 * x:.{n}f}"
        lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
                 " & \\multicolumn{2}{c}{Missed weed area (\\%)} & Maize exposed (\\%) & Soil treated (\\%) & "
                 "Wrong weed type (\\%) & False weed (\\%) \\\\",
                 "\\cmidrule(lr){2-3}", "Model & Random & Shift & Shift & Shift & Shift & Shift \\\\", "\\midrule"]
        for lab, r, d in rows:
            if lab.startswith("M9 "):
                lines.append("\\midrule")
            lines.append(f"{lab} & {pct(r['missed'])} & {pct(d['missed'])} & {pct(d['crop_exp'], 2)} & "
                         f"{pct(d['soil_tr'], 3)} & {pct(d['swap'])} & {pct(d['false'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        Path(args.tex).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
