"""Tablas (LaTeX y CSV) y figuras de la matriz de la fase 1 a partir de results/phase1/runs/<run_id>/metrics.json.

Uso: python -m scripts.phase1_report [--runs results/phase1/runs] [--out paper]
Escribe paper/tables/*.tex, paper/figures/*.pdf y results/phase1/summary_{runs,agg}.csv.
Estilo de figuras: tipografía tipo LaTeX (Computer Modern), caja completa, leyenda con recuadro
dentro de los ejes, colores sobrios sin naranja; además cada modelo tiene su marcador (legible en gris/CVD).
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MODELS = {  # prefijo de run_name -> (etiqueta, color, marcador); paleta validada para CVD (ΔE OKLab mínimo 11)
    "m1_segformer": ("M1 SegFormer-B2", "#1a1a1a", "o"),
    "m2_deeplabv3plus": ("M2 DeepLabV3+ R50", "#8c8c8c", "s"),
    "m3_dinov3b_frozen": ("M3 DINOv3-B (frozen)", "#1f4e79", "^"),
    "m4_dinov3b_lora": ("M4 DINOv3-B (LoRA)", "#3a7d44", "D"),
    "m5_mambavision_t": ("M5 MambaVision-T", "#6fa8dc", "v"),
}
EXTRA = {  # solo T3, en results/phase1c/runs: control de capacidad y controles de preentrenamiento (ViT-B congelado)
    "m6_segformer_b5": ("M6 SegFormer-B5", "#7f6a93", "P"),
    "m7_dinov2b_frozen": ("M7 DINOv2-B (frozen)", "#5c3d99", "X"),
    "m8_vitb_in21k_frozen": ("M8 ViT-B IN21k (frozen)", "#8b1e3f", "h"),
}
ALL = {**MODELS, **EXTRA}  # las figuras se limitan a estos 8
CTRL = {  # solo T3 y solo en tablas: mismo dato de preentrenamiento (IN1k) con distinto objetivo, y LoRA sobre M8 (2x2)
    "m9_dinob_in1k_frozen": ("M9 DINO-B IN1k (frozen)", "#999999", "<"),
    "m10_deitb_in1k_frozen": ("M10 DeiT-B IN1k (frozen)", "#999999", ">"),
    "m11_vitb_in21k_lora": ("M11 ViT-B IN21k (LoRA)", "#999999", "d"),
}
TAB = {**ALL, **CTRL}
SPLITS = {  # nombre -> etiqueta corta; los tres últimos son cambios de dominio
    "random": "Random", "session": "Session", "set_exp2app": "Exp.$\\to$\nComm.",
    "lighting_sunny2diffuse": "Sunny$\\to$\nDiffuse", "lighting_diffuse2sunny": "Diffuse$\\to$\nSunny",
}
DOMAIN = ["set_exp2app", "lighting_sunny2diffuse", "lighting_diffuse2sunny"]


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
        "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0,
        "legend.fontsize": 7.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150,
    })


def read_metrics(p: Path) -> dict:
    """metrics.json con la métrica por planta v2 (objects_v2_test.json) en lugar de la original, si existe."""
    m = json.loads(p.read_text())
    v2 = p.parent / "objects_v2_test.json"
    if v2.exists():
        m["test"]["objects"] = json.loads(v2.read_text())["objects"]
    return m


def models_for(t: str, tables: bool = True) -> dict:
    return (TAB if tables else ALL) if t == "T3" else MODELS


def load(runs: Path, extra: Path | None = None) -> pd.DataFrame:
    rows = []
    paths = sorted(runs.glob("*/metrics.json"))
    if extra is not None:
        pat = re.compile(r"^(" + "|".join({**EXTRA, **CTRL}) + r")_t3_(" + "|".join(SPLITS) + r")_s\d$")
        paths += sorted(q for q in extra.glob("*/metrics.json") if pat.match(q.parent.name))
    for p in paths:
        m = read_metrics(p)
        name = m["run_name"]
        model = next(k for k in TAB if name.startswith(k + "_"))
        t = re.search(r"_(t[23])_", name).group(1)
        split = name.split(f"_{t}_", 1)[1]
        te = m["test"]
        r = dict(run_id=m["run_id"], model=model, treatment=t.upper(), split=split, seed=m["seed"],
                 miou=te["miou"], dsc=te["dsc_macro"], train_min=m["train_time_s"] / 60,
                 train_mem_gb=m["train_peak_gpu_mem_mb"] / 1024, infer_ms=te["infer_ms_per_image"],
                 infer_mem_gb=te["peak_gpu_mem_mb"] / 1024, best_iter=m["best_iter"], n_test=te["n_images"])
        for c, v in te["per_class"].items():
            r[f"iou_{c}"] = v["iou"]
        for c, v in te["objects"]["per_class"].items():
            r[f"f1_{c}"] = v["f1"] or 0.0
            for b, rec in v["recall_by_size"].items():
                r[f"rec_{c}_{b}"] = rec
                r[f"ngt_{c}_{b}"] = v["n_gt_by_size"][b]
        r["confusion"] = te["confusion_row_norm"]
        r["classes"] = te["classes"]
        rows.append(r)
    return pd.DataFrame(rows)


def agg(df: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in df.columns if df[c].dtype.kind == "f" and c != "seed"]
    g = df.groupby(["treatment", "model", "split"])[num]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n"))
    return out.reset_index()


def pm(m, s, d=3, bold=False):
    txt = f"{m:.{d}f} $\\pm$ {s:.{d}f}"
    return f"\\textbf{{{m:.{d}f}}} $\\pm$ {s:.{d}f}" if bold else txt


def table_miou(a: pd.DataFrame, t: str, path: Path):
    """Modelos × splits con mIoU media ± std; en negrita la mejor media por split; última columna = brecha."""
    sub = a[a.treatment == t]
    cols = list(SPLITS)
    lines = ["\\begin{tabular}{l" + "c" * (len(cols) + 2) + "}", "\\toprule",
             "Model & " + " & ".join(SPLITS[c] for c in cols) + " & Domain mean & $\\Delta$ \\\\", "\\midrule"]
    best = {c: sub[sub.split == c].miou_mean.max() for c in cols}
    gaps = {}
    for mdl in models_for(t):
        r = sub[sub.model == mdl].set_index("split")
        dom = r.loc[DOMAIN, "miou_mean"].mean()
        gaps[mdl] = (dom, r.loc["random", "miou_mean"] - dom)
    best_dom, best_gap = max(v[0] for v in gaps.values()), min(v[1] for v in gaps.values())
    for mdl, (lab, *_) in models_for(t).items():
        if mdl == next(iter(CTRL)):
            lines.append("\\midrule")
        r = sub[sub.model == mdl].set_index("split")
        cells = [pm(r.loc[c, "miou_mean"], r.loc[c, "miou_std"], bold=np.isclose(r.loc[c, "miou_mean"], best[c]))
                 for c in cols]
        dom, gap = gaps[mdl]
        cells += [f"\\textbf{{{dom:.3f}}}" if np.isclose(dom, best_dom) else f"{dom:.3f}",
                  f"\\textbf{{{gap:.3f}}}" if np.isclose(gap, best_gap) else f"{gap:.3f}"]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
    return gaps


def table_weeds(a: pd.DataFrame, path: Path):
    """T3: IoU y F1 por planta de NLW y BLW, en distribución (random+session) vs. dominio (media de 3 splits)."""
    sub = a[a.treatment == "T3"]
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             " & \\multicolumn{4}{c}{In-distribution (Random, Session)} & \\multicolumn{4}{c}{Domain shift (3 splits)} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
             "Model & IoU$_\\mathrm{NLW}$ & IoU$_\\mathrm{BLW}$ & F1$_\\mathrm{NLW}$ & F1$_\\mathrm{BLW}$ "
             "& IoU$_\\mathrm{NLW}$ & IoU$_\\mathrm{BLW}$ & F1$_\\mathrm{NLW}$ & F1$_\\mathrm{BLW}$ \\\\", "\\midrule"]
    for mdl, (lab, *_) in TAB.items():
        r = sub[sub.model == mdl].set_index("split")
        vals = []
        if mdl == next(iter(CTRL)):
            lines.append("\\midrule")
        for group in (["random", "session"], DOMAIN):
            vals += [r.loc[group, k].mean() for k in ("iou_nlw_mean", "iou_blw_mean", "f1_nlw_mean", "f1_blw_mean")]
        lines.append(f"{lab} & " + " & ".join(f"{v:.3f}" for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def table_cost(df: pd.DataFrame, params: dict, path: Path):
    """Costo en A30 (Launch), corridas T3 de 40k iteraciones: parámetros, memoria, tiempo, inferencia."""
    sub = df[df.treatment == "T3"].groupby("model")
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Model & Params (M) & Trainable (M) & Train mem. (GB) & Train time (h) & Inference (ms/img) \\\\",
             "\\midrule"]
    for mdl, (lab, *_) in TAB.items():
        g = sub.get_group(mdl)
        if mdl == next(iter(CTRL)):
            lines.append("\\midrule")
        p = params.get(mdl, {})
        lines.append(f"{lab} & {p.get('total', float('nan')):.1f} & {p.get('trainable', float('nan')):.1f} & "
                     f"{g.train_mem_gb.max():.1f} & {g.train_min.mean() / 60:.2f} & {g.infer_ms.mean():.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def table_splits(path: Path):
    """Imágenes y sesiones por partición de cada split (la sesión es el prefijo del nombre de imagen)."""
    root = REPO / "splits/cropandweed_maize"
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
             " & & \\multicolumn{2}{c}{Train} & \\multicolumn{2}{c}{Val} & \\multicolumn{2}{c}{Test} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
             "Split & Train $\\to$ test domain & img. & sess. & img. & sess. & img. & sess. \\\\", "\\midrule"]
    desc = {"random": "image-level random", "session": "unseen capture sessions",
            "set_exp2app": "experimental plots $\\to$ commercial fields",
            "lighting_sunny2diffuse": "sunny $\\to$ diffuse light", "lighting_diffuse2sunny": "diffuse $\\to$ sunny light"}
    for sp in SPLITS:
        cells = []
        for part in ("train", "val", "test"):
            names = (root / sp / f"{part}.txt").read_text().split()
            cells += [str(len(names)), str(len({n.rsplit("-", 1)[0] for n in names}))]
        lines.append(f"{SPLITS[sp].replace(chr(10), ' ')} & {desc[sp]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def fig_teaser(a, gaps, out):
    """Resumen: mIoU en Random (hueco) vs. media bajo cambio de dominio (lleno), T3; la barra es la brecha Δ."""
    sub = a[a.treatment == "T3"]
    order = sorted(ALL, key=lambda m: gaps["T3"][m][0])
    fig, ax = plt.subplots(figsize=(3.9, 3.2))
    for y, mdl in enumerate(order):
        lab, col, mk = ALL[mdl]
        rnd = sub[(sub.model == mdl) & (sub.split == "random")].miou_mean.item()
        dom, gap = gaps["T3"][mdl]
        shifts = sub[(sub.model == mdl) & sub.split.isin(DOMAIN)].miou_mean
        ax.plot([dom, rnd], [y, y], color=col, lw=2.2, solid_capstyle="butt", zorder=2)
        ax.scatter(shifts, [y] * len(shifts), marker="|", s=40, color=col, lw=1, zorder=2)
        ax.plot(rnd, y, mk, ms=6.5, mfc="white", mec=col, mew=1.3, zorder=3)
        ax.plot(dom, y, mk, ms=6.5, color=col, mec="black" if col != "#1a1a1a" else col, mew=0.5, zorder=3)
        ax.text(0.812, y, f"$\\Delta={gap:.3f}$", va="center", fontsize=7.5)
    ax.set_yticks(range(len(order)), [ALL[m][0] for m in order])
    ax.set_xlabel("mIoU (T3)")
    ax.set_xlim(0.665, 0.875)
    ax.set_ylim(-0.6, len(order) + 0.55)  # franja superior libre para la leyenda
    ax.grid(axis="y", visible=False)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="Random"),
         plt.Line2D([], [], marker="o", ls="", color="black", label="Shift mean"),
         plt.Line2D([], [], marker="|", ls="", color="black", label="Shift splits")]
    ax.legend(handles=h, loc="upper center", ncol=3, fontsize=6.2, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig_teaser.pdf")
    plt.close(fig)


def dodge_plot(ax, a, t, key, ylabel):
    sub = a[a.treatment == t]
    x = np.arange(len(SPLITS))
    ms = models_for(t, tables=False)
    w = 0.7 / len(ms)
    for i, (mdl, (lab, col, mk)) in enumerate(ms.items()):
        r = sub[sub.model == mdl].set_index("split").loc[list(SPLITS)]
        ax.errorbar(x + (i - (len(ms) - 1) / 2) * w, r[f"{key}_mean"], yerr=r[f"{key}_std"], fmt=mk, color=col, ms=5,
                    mec="black" if col != "#1a1a1a" else col, mew=0.5, capsize=2, elinewidth=0.8, label=lab)
    ax.axvspan(1.5, len(SPLITS) - 0.5, color="#f2f2f2", zorder=0, lw=0)
    ax.set_xticks(x, [SPLITS[s] for s in SPLITS])
    ax.set_xlim(-0.5, len(SPLITS) - 0.5)
    ax.set_ylabel(ylabel)


def fig_miou(a, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, t in zip(axes, ["T3", "T2"]):
        dodge_plot(ax, a, t, "miou", "mIoU")
        ax.set_title(f"{t}: " + ("soil / crop / NLW / BLW" if t == "T3" else "soil / crop / weed"), fontsize=9)
    axes[0].legend(loc="lower left", ncol=1)
    for ax in axes:
        ax.text(1.6, ax.get_ylim()[1], "domain shift", ha="left", va="top", fontsize=7.5, style="italic")
    fig.tight_layout()
    fig.savefig(out / "fig_miou_splits.pdf")
    plt.close(fig)


def fig_weeds(a, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (k, title) in zip(axes, [("iou_nlw", "Narrow-leaf weeds (NLW)"), ("iou_blw", "Broad-leaf weeds (BLW)")]):
        dodge_plot(ax, a, "T3", k, "IoU")
        ax.set_title(title, fontsize=9)
    axes[1].set_ylabel("")
    axes[1].legend(loc="lower left")  # en BLW la zona baja está vacía; en NLW taparía Random/Session
    fig.tight_layout()
    fig.savefig(out / "fig_weeds_iou.pdf")
    plt.close(fig)


def fig_gap(gaps, out):
    """Brecha de generalización Δ = mIoU(Random) − media de los 3 splits de dominio, T3 y T2."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(MODELS))
    for j, (t, hatch, alpha) in enumerate([("T3", "", 1.0), ("T2", "////", 0.45)]):
        vals = [gaps[t][m][1] for m in MODELS]
        ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=[MODELS[m][1] for m in MODELS], alpha=alpha,
               edgecolor="black", lw=0.6, hatch=hatch, label=t)
    ax.set_xticks(x, [MODELS[m][0].split()[0] for m in MODELS])
    ax.set_ylabel("$\\Delta$ mIoU (Random $-$ domain mean)")
    ax.grid(axis="x", visible=False)
    leg = ax.legend(loc="upper left")
    for h in leg.legend_handles:
        h.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(out / "fig_generalization_gap.pdf")
    plt.close(fig)


def fig_cost(df, gaps, out):
    """Rendimiento bajo cambio de dominio (T3) vs. costo de inferencia y memoria de entrenamiento (A30)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    t3 = df[df.treatment == "T3"].groupby("model")
    for ax, (k, xl) in zip(axes, [("infer_ms", "Inference time (ms / 1920$\\times$1088 image, A30)"),
                                  ("train_mem_gb", "Peak training memory (GB)")]):
        for mdl, (lab, col, mk) in ALL.items():
            ax.plot(t3.get_group(mdl)[k].mean(), gaps["T3"][mdl][0], mk, color=col, ms=7,
                    mec="black" if col != "#1a1a1a" else col, mew=0.5, label=lab)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("Domain-shift mIoU (T3)")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_cost.pdf")
    plt.close(fig)


def fig_size_recall(df, out):
    """Recall por planta de NLW según tamaño (área de referencia), media sobre los splits de dominio y semillas."""
    sub = df[(df.treatment == "T3") & df.split.isin(DOMAIN)]
    bins = ["small", "medium", "large"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(bins))
    for i, (mdl, (lab, col, mk)) in enumerate(ALL.items()):
        g = sub[sub.model == mdl]
        ax.plot(x + (i - (len(ALL) - 1) / 2) * 0.04, [g[f"rec_nlw_{b}"].mean() for b in bins], marker=mk, color=col, lw=1,
                ms=5, mec="black" if col != "#1a1a1a" else col, mew=0.5, label=lab)
    n = [int(sub[f"ngt_nlw_{b}"].iloc[0]) for b in bins]
    ax.set_xticks(x, ["small\n($<32^2$ px)", "medium", "large\n($\\geq 96^2$ px)"])
    ax.set_ylabel("NLW plant recall")
    ax.set_ylim(0.40, 0.85)
    ax.legend(loc="lower right", fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_nlw_size_recall.pdf")
    plt.close(fig)
    return n


def fig_confusion(df, out, split="set_exp2app", models=("m1_segformer", "m4_dinov3b_lora")):
    names = ["soil", "crop", "NLW", "BLW"]
    fig, axes = plt.subplots(1, len(models), figsize=(5.2, 2.4))
    for ax, mdl in zip(axes, models):
        g = df[(df.treatment == "T3") & (df.split == split) & (df.model == mdl)]
        cm = np.mean(np.stack(g.confusion.map(np.array).to_list()), axis=0)
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > 0.55 else "black")
        ax.set_xticks(range(4), names)
        ax.set_yticks(range(4), names)
        ax.grid(False)
        ax.set_title(MODELS[mdl][0], fontsize=8.5)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Reference")
    fig.tight_layout()
    fig.savefig(out / f"fig_confusion_{split}.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "results/phase1/runs"))
    ap.add_argument("--out", default=str(REPO / "paper"))
    args = ap.parse_args()
    style()
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = load(Path(args.runs), REPO / "results/phase1c/runs")
    assert len(df) == 150 + 90 and df.groupby(["treatment", "model", "split"]).size().eq(3).all(), "matriz incompleta"
    a = agg(df)
    res = REPO / "results/phase1"
    df.drop(columns=["confusion", "classes"]).to_csv(res / "summary_runs.csv", index=False, float_format="%.5f")
    a.to_csv(res / "summary_agg.csv", index=False, float_format="%.5f")
    params = json.loads((res / "model_params.json").read_text()) if (res / "model_params.json").exists() else {}
    gaps = {t: table_miou(a, t, out / f"tables/tab_miou_{t.lower()}.tex") for t in ("T3", "T2")}
    table_weeds(a, out / "tables/tab_weeds_t3.tex")
    table_cost(df, params, out / "tables/tab_cost.tex")
    table_splits(out / "tables/tab_splits.tex")
    figs = out / "figures"
    fig_teaser(a, gaps, figs)
    fig_miou(a, figs)
    fig_weeds(a, figs)
    fig_gap(gaps, figs)
    fig_cost(df, gaps, figs)
    n_size = fig_size_recall(df, figs)
    fig_confusion(df, figs)
    for t in ("T3", "T2"):
        print(t, {m: tuple(round(v, 3) for v in gaps[t][m]) for m in models_for(t)})
    print("NLW plantas por tamaño (un split de dominio):", n_size)


if __name__ == "__main__":
    main()
