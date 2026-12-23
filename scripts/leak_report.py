"""Control de fuga por sesión (ver scripts/make_leak_split.py): mIoU en el test fijo B (mitad de cada sesión de
prueba) sin fuga (corridas `*_t3_session_s?` filtradas a B) y con fuga (`*_t3_sessionleak_s?`), mismo val y mismo
tamaño de train. Diferencia con fuga - sin fuga e intervalo bootstrap pareado sobre sesiones de prueba.

Uso: python -m scripts.leak_report [--boot 2000] [--tex paper/tables/tab_leak.tex]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.phase1c_report import ALL, P1C, by_session, miou

REPO = Path(__file__).resolve().parents[1]
B_TEST = sorted((REPO / "splits/cropandweed_maize/session_leak/test.txt").read_text().split())


def load(model: str, split: str):
    """Confusiones por imagen en B [semilla, n, 4, 4] o None si faltan corridas."""
    runs = sorted(P1C.glob(f"{model}_t3_{split}_s[0-9]/per_image_test.json"))
    if len(runs) < 3:
        return None
    out = []
    for f in runs:
        d = dict((n, np.array(c).reshape(4, 4)) for n, c in json.loads(f.read_text())["per_image"])
        out.append([d[n] for n in B_TEST])
    return np.array(out)


def sg(x: float) -> str:
    return f"{x:+.3f}".replace("-", "$-$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--tex")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for m, (lab, *_ ) in ALL.items():
        clean, leak = load(m, "session"), load(m, "sessionleak")
        if clean is None:
            continue
        mc = [miou(c.sum(0)) for c in clean]
        row = {"model": lab, "clean": np.mean(mc), "clean_sd": np.std(mc, ddof=1)}
        if leak is not None:
            ml = [miou(c.sum(0)) for c in leak]
            cc, cl = by_session(B_TEST, clean), by_session(B_TEST, leak)
            G = cc.shape[1]
            idx = rng.integers(0, G, size=(args.boot, G))
            d = np.array([np.mean([miou(x) for x in cl[:, i].sum(1)]) - np.mean([miou(x) for x in cc[:, i].sum(1)])
                          for i in idx])
            lo, hi = np.percentile(d, [2.5, 97.5])
            row.update(leak=np.mean(ml), leak_sd=np.std(ml, ddof=1), diff=np.mean(ml) - np.mean(mc), lo=lo, hi=hi,
                       p=float((d <= 0).mean()))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    if args.tex and all("leak" in r for r in rows):
        lines = ["\\begin{tabular}{lcccc}", "\\toprule",
                 "Model & No leakage & With leakage & Difference & 95\\% CI \\\\", "\\midrule"]
        for r in rows:
            lines.append(f"{r['model']} & {r['clean']:.3f} $\\pm$ {r['clean_sd']:.3f} & {r['leak']:.3f} $\\pm$ "
                         f"{r['leak_sd']:.3f} & {sg(r['diff'])} & [{sg(r['lo'])}, {sg(r['hi'])}] \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        Path(args.tex).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
