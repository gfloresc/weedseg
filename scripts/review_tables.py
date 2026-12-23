"""Tablas del suplemento añadidas en la revisión (solo números de results/*/runs).

- tab_cover_sens.tex: F1 por planta (v2) de NLW y BLW bajo cambio de dominio con umbral de cobertura 0.25/0.5/0.75.
- tab_resolution.tex: resolución sintética en el test Random (scale = inferencia con la imagen reducida, cambia el
  tamaño aparente; degrade = reducir y volver a ampliar, solo pierde detalle), mIoU, IoU por clase y maíz -> NLW.

Uso: python -m scripts.review_tables
"""
import json
import statistics as st
from pathlib import Path

import numpy as np

from scripts.phase1_report import ALL, CTRL, DOMAIN, TAB

REPO = Path(__file__).resolve().parents[1]
ROOTS = [REPO / f"results/{p}/runs" for p in ("phase1", "phase1c")]
OUT = REPO / "paper/tables"


def runs(model: str, split: str, name: str) -> list[dict]:
    out = []
    for root in ROOTS:
        out += [json.loads(f.read_text()) for f in sorted(root.glob(f"{model}_t3_{split}_s[0-9]/{name}"))]
    return out


def table_cover():
    covers = ["0.25", "0.5", "0.75"]
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{F1$_\\mathrm{NLW}$} & \\multicolumn{3}{c}{F1$_\\mathrm{BLW}$} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             "Model & " + " & ".join(f"{int(float(c) * 100)}\\%" for c in covers * 2) + " \\\\", "\\midrule"]
    for m, (lab, *_) in TAB.items():
        if m == next(iter(CTRL)):
            lines.append("\\midrule")
        rs = [r["objects"] for s in DOMAIN for r in runs(m, s, "objects_v2_test.json")]
        assert len(rs) == 9, (m, len(rs))
        cells = [st.mean(o["by_cover"][c][k]["f1"] or 0.0 for o in rs) for k in ("nlw", "blw") for c in covers]
        lines.append(f"{lab} & " + " & ".join(f"{v:.3f}" for v in cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_cover_sens.tex").write_text("\n".join(lines) + "\n")


def table_resolution():
    keys = [("1", "Native"), ("scale_0.75", "Smaller, $\\times$0.75"), ("scale_0.5", "Smaller, $\\times$0.5"),
            ("scale_0.25", "Smaller, $\\times$0.25"), ("degrade_0.75", "Blurred, $\\times$0.75"),
            ("degrade_0.5", "Blurred, $\\times$0.5"), ("degrade_0.25", "Blurred, $\\times$0.25")]
    models = [m for m in ALL if runs(m, "random", "resolution_test.json")]
    lines = ["\\begin{tabular}{ll" + "c" * 5 + "}", "\\toprule",
             "Model & Test images & mIoU & IoU$_\\mathrm{maize}$ & IoU$_\\mathrm{NLW}$ & IoU$_\\mathrm{BLW}$ & "
             "Maize$\\to$NLW \\\\", "\\midrule"]
    for i, m in enumerate(models):
        rs = runs(m, "random", "resolution_test.json")
        for j, (k, lab) in enumerate(keys):
            v = [r[k] for r in rs]
            conf = np.mean([np.array(x["confusion"], float) / np.array(x["confusion"], float).sum(1, keepdims=True)
                            for x in v], 0)
            cells = [st.mean(x["miou"] for x in v)] + [st.mean(x["per_class"][c]["iou"] for x in v)
                                                       for c in ("crop", "nlw", "blw")] + [conf[1, 2]]
            name = ALL[m][0] if j == 0 else ""
            lines.append(f"{name} & {lab} & " + " & ".join(f"{c:.3f}" for c in cells) + " \\\\")
        if i < len(models) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_resolution.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    table_cover()
    table_resolution()
