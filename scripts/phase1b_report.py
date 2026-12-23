"""Tablas y figuras de la fase 1b a partir de results/phase1b/runs (métricas; sin imágenes ni pesos):
prototipos de texto (l1..l7), pocas etiquetas (a_*), Skeleton Recall / rama HR (b*) y transferencia entre datasets
(ext_we3ds_*.json, ext_weedsgalore_all.json de los modelos entrenados en el split random).

Uso: python -m scripts.phase1b_report [--out paper]
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.phase1_report import DOMAIN, style
from scripts.phase1_report import ALL, CTRL, TAB, read_metrics

REPO = Path(__file__).resolve().parents[1]
P1 = REPO / "results/phase1/runs"
P1B = REPO / "results/phase1b/runs"
P1C = REPO / "results/phase1c/runs"
# M6 (SegFormer-B5, control de capacidad, fase 1c) se añade a la transferencia y a la escalera de cambios.
MODELS = TAB  # tablas: M1-M11 (M6-M11 solo T3); figuras: solo M1-M8
SPLITS5 = ["random", "session", "set_exp2app", "lighting_sunny2diffuse", "lighting_diffuse2sunny"]


def test_row(m: dict) -> dict:
    t = m["test"]
    o = t["objects"]["per_class"]
    return {"miou": t["miou"], "nlw": t["per_class"]["nlw"]["iou"], "blw": t["per_class"]["blw"]["iou"],
            "f1_nlw": o["nlw"]["f1"] or 0.0, "f1_blw": o["blw"]["f1"] or 0.0,
            "rec_s": o["nlw"]["recall_by_size"]["small"]}


def collect() -> dict:
    """run_name -> lista de filas (una por semilla), de phase1 y phase1b."""
    runs = defaultdict(list)
    for root in (P1, P1B, P1C):
        for f in sorted(root.glob("*/metrics.json")):
            m = read_metrics(f)
            if m["treatment"] == "T3":
                runs[m["run_name"]].append(test_row(m))
    return runs


def mean(runs, name, key):
    return st.mean(r[key] for r in runs[name])


def sd(runs, name, key):
    xs = [r[key] for r in runs[name]]
    return st.stdev(xs) if len(xs) > 1 else 0.0


def summary(runs, prefix):
    """Métricas resumidas de una variante sobre los 5 splits T3."""
    dom = [f"{prefix}_t3_{s}" for s in DOMAIN]
    return {"rand": mean(runs, f"{prefix}_t3_random", "miou"),
            "dom": st.mean(mean(runs, n, "miou") for n in dom),
            "dom_nlw": st.mean(mean(runs, n, "nlw") for n in dom),
            "dom_f1_nlw": st.mean(mean(runs, n, "f1_nlw") for n in dom),
            "rec_s_rand": mean(runs, f"{prefix}_t3_random", "rec_s"),
            "rec_s_e2a": mean(runs, f"{prefix}_t3_set_exp2app", "rec_s")}


def bold_max(vals, d=3):
    best = max(vals)
    return [f"\\textbf{{{v:.{d}f}}}" if abs(v - best) < 5e-4 else f"{v:.{d}f}" for v in vals]


def table_lang(runs, path):
    rows = [("M3 (linear head)", "m3_dinov3b_frozen"), ("L1 class names", "l1_names"),
            ("L2 expert descriptions", "l2_expert"), ("L3 morphology, no context", "l3_morph"),
            ("L4 random words (WaffleCLIP)", "l4_waffle"), ("L5 learned prototypes", "l5_learned"),
            ("L6 expert + HR + skeleton", "l6_full"), ("L7 learned + HR + skeleton", "l7_full_learned")]
    S = [summary(runs, p) for _, p in rows]
    cols = {k: [f"{s[k]:.3f}" for s in S] for k in S[0]}  # sin negritas: las diferencias L1-L5 son ruido
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Variant & mIoU$_\\mathrm{rand}$ & mIoU$_\\mathrm{dom}$ & $\\Delta$ & IoU$_\\mathrm{NLW,dom}$ & "
             "F1$_\\mathrm{NLW,dom}$ & Rec.$_\\mathrm{NLW<32^2}$ (E$\\to$C) \\\\", "\\midrule"]
    for i, (lab, _) in enumerate(rows):
        gap = S[i]["rand"] - S[i]["dom"]
        lines.append(f"{lab} & {cols['rand'][i]} & {cols['dom'][i]} & {gap:.3f} & {cols['dom_nlw'][i]} & "
                     f"{cols['dom_f1_nlw'][i]} & {cols['rec_s_e2a'][i]} \\\\")
        if i in (0, 5):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def table_lowlabel(runs, path):
    var = [("M3 (linear head)", "m3"), ("L1 names", "l1names"), ("L2 expert", "l2expert"),
           ("L4 random words", "l4waffle"), ("L5 learned", "l5learned")]
    cells = [(f, s) for f in ("f02", "f10") for s in ("random", "set_exp2app")]
    lines = ["\\begin{tabular}{l" + "c" * 8 + "}", "\\toprule",
             " & \\multicolumn{4}{c}{2\\% of training images} & \\multicolumn{4}{c}{10\\% of training images} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
             " & \\multicolumn{2}{c}{Random} & \\multicolumn{2}{c}{Exp.$\\to$Comm.} & \\multicolumn{2}{c}{Random} & "
             "\\multicolumn{2}{c}{Exp.$\\to$Comm.} \\\\",
             "Variant" + " & mIoU & F1$_\\mathrm{NLW}$" * 4 + " \\\\", "\\midrule"]
    vals = {}
    for lab, v in var:
        vals[v] = []
        for f, s in cells:
            n = f"a_{v}_{f}_t3_{s}"
            vals[v] += [(mean(runs, n, "miou"), sd(runs, n, "miou")), (mean(runs, n, "f1_nlw"), 0)]
    for lab, v in var:
        out = []
        for j, (m, s) in enumerate(vals[v]):
            out.append(f"{m:.3f}" + (f"$\\pm${s:.3f}" if j % 2 == 0 else ""))
        lines.append(f"{lab} & " + " & ".join(out) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def ext(run_prefix, ds, split):
    """{escala: {métrica: [valores por semilla]}} de los ext_*.json."""
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(list(P1B.glob(f"{run_prefix}*_t3_random_s?/ext_{ds}_{split}.json")) +
                    list(P1C.glob(f"{run_prefix}*_t3_random_s?/ext_{ds}_{split}.json"))):
        for sc, r in json.loads(f.read_text()).items():
            pc, ob = r["per_class"], r["objects"]["per_class"]
            v = out[float(sc)]
            v["miou"].append(r["miou"])
            for c in ("soil", "crop", "nlw", "blw"):
                v[c].append(pc[c]["iou"])
            v["f1_nlw"].append(ob["nlw"]["f1"] or 0.0)
            v["f1_blw"].append(ob["blw"]["f1"] or 0.0)
    return out


def table_skel(runs, path):
    rows = [("None (M3)", "m3_dinov3b_frozen"), ("Skeleton, $w=0.1$", "b1_skel01"),
            ("Skeleton, $w=0.3$", "b2_skel03"), ("Skeleton, $w=1.0$", "b3_skel10"),
            ("HR branch only", "b4_hr")]
    S = [summary(runs, p) for _, p in rows]
    we = []
    for _, p in rows:
        e = ext(p, "we3ds", "test").get(1.0)
        we.append(st.mean(e["nlw"]) if e else float("nan"))
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Addition to M3 & mIoU$_\\mathrm{rand}$ & mIoU$_\\mathrm{dom}$ & IoU$_\\mathrm{NLW,dom}$ & "
             "Rec.$_\\mathrm{NLW<32^2}$ (Rand.) & Rec.$_\\mathrm{NLW<32^2}$ (E$\\to$C) & IoU$_\\mathrm{NLW}$ WE3DS \\\\",
             "\\midrule"]
    for i, (lab, _) in enumerate(rows):
        w = "--" if np.isnan(we[i]) else f"{we[i]:.3f}"
        lines.append(f"{lab} & {S[i]['rand']:.3f} & {S[i]['dom']:.3f} & {S[i]['dom_nlw']:.3f} & "
                     f"{S[i]['rec_s_rand']:.3f} & {S[i]['rec_s_e2a']:.3f} & {w} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def transfer(runs):
    """Por modelo: niveles de cambio de dominio (mIoU medio) y detalle por dataset."""
    res = {}
    for k in MODELS:
        dom = st.mean(mean(runs, f"{k}_t3_{s}", "miou") for s in DOMAIN)
        we = ext(k, "we3ds", "test")[1.0]
        # maíz: del mismo test a escala nativa (incluye las 158 imágenes con maíz); sin elegir la mejor escala
        wm, wm_best = {1.0: we}, 1.0
        wg = ext(k, "weedsgalore", "all")
        wg_best = max(wg, key=lambda s: st.mean(wg[s]["miou"]))
        ac = ext(k, "acre", "all")  # ACRE (robot, Francia): mejor escala por modelo, como WeedsGalore
        ac_best = max(ac, key=lambda s: st.mean(ac[s]["miou"])) if ac else None
        res[k] = {"rand": mean(runs, f"{k}_t3_random", "miou"), "sess": mean(runs, f"{k}_t3_session", "miou"),
                  "dom": dom, "we": we, "wm": wm[wm_best], "wm_s": wm_best, "wg": wg, "wg_best": wg_best,
                  "ac": ac, "ac_best": ac_best}
    return res


def table_transfer(T, path, oracle: bool = False):
    """Escala nativa en ACRE y WeedsGalore (tabla principal); oracle=True: mejor escala por modelo (suplemento)."""
    keys = list(MODELS)
    sc = {k: {"ac": T[k]["ac_best"] if oracle else 1.0, "wg": T[k]["wg_best"] if oracle else 1.0} for k in keys}
    cols = {
        "CnW Rand.": [T[k]["rand"] for k in keys],
        "CnW dom.": [T[k]["dom"] for k in keys],
        "mIoU": [st.mean(T[k]["we"]["miou"]) for k in keys],
        "NLW": [st.mean(T[k]["we"]["nlw"]) for k in keys],
        "BLW": [st.mean(T[k]["we"]["blw"]) for k in keys],
        "Maize": [st.mean(T[k]["wm"]["crop"]) for k in keys],
        "AC mIoU": [st.mean(T[k]["ac"][sc[k]["ac"]]["miou"]) for k in keys],
        "AC NLW": [st.mean(T[k]["ac"][sc[k]["ac"]]["nlw"]) for k in keys],
        "WG mIoU": [st.mean(T[k]["wg"][sc[k]["wg"]]["miou"]) for k in keys],
        "WG maize": [st.mean(T[k]["wg"][sc[k]["wg"]]["crop"]) for k in keys],
    }
    B = {c: bold_max(v) for c, v in cols.items()}
    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{CropAndWeed (in-dataset)} & \\multicolumn{4}{c}{WE3DS (cart RGB)} & "
             "\\multicolumn{2}{c}{ACRE (robot RGB)} & \\multicolumn{2}{c}{WeedsGalore (UAV)} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
             "Model & Random & Shift mean & mIoU & IoU$_\\mathrm{NLW}$ & IoU$_\\mathrm{BLW}$ & IoU$_\\mathrm{maize}$ & "
             "mIoU & IoU$_\\mathrm{NLW}$ & mIoU & IoU$_\\mathrm{maize}$ \\\\", "\\midrule"]
    for i, k in enumerate(keys):
        if k == next(iter(CTRL)):
            lines.append("\\midrule")
        lines.append(f"{MODELS[k][0]} & " + " & ".join(B[c][i] for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def fig_ladder(T, out):
    levels = ["Random\nsplit", "New\nsession", "New field /\nillumination", "New dataset,\ncart RGB\n(WE3DS)",
              "New dataset,\nrobot RGB\n(ACRE)", "New sensor +\nplatform\n(WeedsGalore)"]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    for k, (lab, col, mk) in ALL.items():
        y = [T[k]["rand"], T[k]["sess"], T[k]["dom"], st.mean(T[k]["we"]["miou"]),
             st.mean(T[k]["ac"][1.0]["miou"]), st.mean(T[k]["wg"][1.0]["miou"])]  # escala nativa
        ax.plot(range(6), y, color=col, marker=mk, lw=1.4, ms=5, label=lab)
    ax.set_xticks(range(6), levels, fontsize=7.5)
    ax.set_ylabel("Test mIoU (T3)")
    ax.set_ylim(0.2, 0.85)
    ax.legend(loc="lower left", ncol=1)
    fig.savefig(out / "fig_shift_ladder.pdf")
    plt.close(fig)


def fig_wg_scale(T, out):
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.2), sharex=True)
    for k, (lab, col, mk) in ALL.items():
        wg = T[k]["wg"]
        sc = sorted(wg)
        for ax, key in zip(axs, ("miou", "crop")):
            ax.errorbar(sc, [st.mean(wg[s][key]) for s in sc], [st.stdev(wg[s][key]) for s in sc], color=col,
                        marker=mk, ms=4, lw=1.2, capsize=2, label=lab)
    axs[0].set_ylabel("mIoU")
    axs[1].set_ylabel("Maize IoU")
    for ax in axs:
        ax.set_xlabel("Upsampling factor")
        ax.set_xticks([1, 2, 3, 4])
    # mismos colores y marcadores que fig_shift_ladder (sin leyenda para no tapar las curvas)
    fig.tight_layout()
    fig.savefig(out / "fig_weedsgalore_scale.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper")
    out = REPO / ap.parse_args().out
    style()
    runs = collect()
    table_lang(runs, out / "tables/tab_lang.tex")
    table_lowlabel(runs, out / "tables/tab_lowlabel.tex")
    table_skel(runs, out / "tables/tab_skel.tex")
    T = transfer(runs)
    table_transfer(T, out / "tables/tab_transfer.tex")
    table_transfer(T, out / "tables/tab_transfer_oracle.tex", oracle=True)
    fig_ladder(T, out / "figures")
    fig_wg_scale(T, out / "figures")
    for k in MODELS:
        print(k, f"rand {T[k]['rand']:.3f} dom {T[k]['dom']:.3f} we3ds {st.mean(T[k]['we']['miou']):.3f} "
                 f"maize@{T[k]['wm_s']:g} {st.mean(T[k]['wm']['crop']):.3f} wg@{T[k]['wg_best']:g} "
                 f"{st.mean(T[k]['wg'][T[k]['wg_best']]['miou']):.3f}")


if __name__ == "__main__":
    main()
