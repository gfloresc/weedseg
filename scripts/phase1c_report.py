"""Fase 1c: intervalos bootstrap pareados sobre imágenes, ajuste con pocas etiquetas en el dominio destino (t_*) y
control de capacidad (M6 SegFormer-B5) y controles de preentrenamiento (M7 DINOv2, M8 ViT-B IN21k), a partir de results/phase1c/runs (+ phase1/phase1b para las referencias).

Uso: python -m scripts.phase1c_report [--out paper] [--boot 2000]
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.phase1_report import TAB, DOMAIN, MODELS, style

REPO = Path(__file__).resolve().parents[1]
P1C = REPO / "results/phase1c/runs"
P1B = REPO / "results/phase1b/runs"
M6 = ("m6_segformer_b5", ("M6 SegFormer-B5", "#7f6a93", "P"))
ALL = dict(TAB)  # M1-M5 + M6 SegFormer-B5 + controles de preentrenamiento M7-M11
SPLITS5 = ["random", "session", "set_exp2app", "lighting_sunny2diffuse", "lighting_diffuse2sunny"]


# ---------------------------------------------------------------- bootstrap
def per_image(model: str, split: str) -> tuple[list[str], np.ndarray] | None:
    """Confusiones por imagen [semilla, imagen, 4, 4], con las imágenes en el mismo orden para todos los modelos."""
    runs = sorted(P1C.glob(f"{model}_t3_{split}_s[0-9]/per_image_test.json"))
    if not runs:
        return None
    seeds = []
    for f in runs:
        d = json.loads(f.read_text())
        seeds.append(dict((n, np.array(c).reshape(4, 4)) for n, c in d["per_image"]))
    names = sorted(seeds[0])
    return names, np.stack([[s[n] for n in names] for s in seeds])


def miou(conf: np.ndarray) -> float:
    tp = np.diag(conf)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (conf.sum(0) + conf.sum(1) - tp)
    return float(np.nanmean(iou))


def by_session(names: list[str], c: np.ndarray) -> np.ndarray:
    """Suma las confusiones por imagen [S, n, 4, 4] dentro de cada sesión (name[:8]) -> [S, G, 4, 4]."""
    sess = sorted({n[:8] for n in names})
    g = np.array([sess.index(n[:8]) for n in names])
    return np.stack([c[:, g == k].sum(1) for k in range(len(sess))], 1)


def boot_dom(models: list[str], B: int, rng, splits=DOMAIN) -> dict:
    """mIoU media (media de semillas y de los splits dados) para B remuestreos de sesiones completas con
    reemplazo (bootstrap por conglomerados: las imágenes de una sesión no son independientes), pareados entre
    modelos (mismas sesiones en cada remuestreo). Con varios splits, cada réplica usa los mismos pesos por sesión
    en todos ellos (bootstrap conjunto), porque los splits de cambio comparten sesiones de test."""
    out = {m: np.zeros(B) for m in models}
    pre = {}
    for split in splits:
        data = {m: per_image(m, split) for m in models}
        names = data[models[0]][0]
        assert all(data[m][0] == names for m in models), split
        pre[split] = (sorted({n[:8] for n in names}), {m: by_session(names, data[m][1]) for m in models})
    allsess = sorted({x for ss, _ in pre.values() for x in ss})
    W = rng.multinomial(len(allsess), np.full(len(allsess), 1 / len(allsess)), size=B)  # [B, sesiones]
    for split, (ss, cs) in pre.items():
        w = W[:, [allsess.index(x) for x in ss]]  # [B, G]
        for b in range(B):
            wb = w[b] if w[b].sum() > 0 else np.ones_like(w[b])
            for m in models:
                cb = np.einsum("g,sgij->sij", wb, cs[m])  # [S, 4, 4]
                out[m][b] += np.mean([miou(x) for x in cb]) / len(splits)
    return out


def obs_dom(models: list[str], splits=DOMAIN) -> dict:
    """mIoU observada (media de semillas y de los splits) en el test completo, sin remuestrear."""
    out = {m: 0.0 for m in models}
    for split in splits:
        for m in models:
            c = per_image(m, split)[1]  # [S, n, 4, 4]
            out[m] += np.mean([miou(x) for x in c.sum(1)]) / len(splits)
    return out


PAIRS = [("m3_dinov3b_frozen", "m1_segformer"), ("m4_dinov3b_lora", "m1_segformer"),
         ("m3_dinov3b_frozen", "m5_mambavision_t"), ("m3_dinov3b_frozen", "m2_deeplabv3plus"),
         ("m3_dinov3b_frozen", "m6_segformer_b5"), ("m4_dinov3b_lora", "m6_segformer_b5"),
         ("m7_dinov2b_frozen", "m8_vitb_in21k_frozen"), ("m3_dinov3b_frozen", "m8_vitb_in21k_frozen"),
         ("m7_dinov2b_frozen", "m1_segformer"), ("m9_dinob_in1k_frozen", "m10_deitb_in1k_frozen"),
         ("m11_vitb_in21k_lora", "m8_vitb_in21k_frozen"), ("m4_dinov3b_lora", "m11_vitb_in21k_lora")]


def boot_rows(B: int, splits, seed: int = 0):
    """(a, b, diferencia observada, IC 2.5-97.5 del bootstrap por sesiones, fracción de réplicas <= 0)."""
    models = [m for m in ALL if per_image(m, splits[0]) is not None]
    bd, ob = boot_dom(models, B, np.random.default_rng(seed), splits), obs_dom(models, splits)
    res = []
    i = ("m11_vitb_in21k_lora", "m8_vitb_in21k_frozen", "m4_dinov3b_lora", "m3_dinov3b_frozen")
    if all(m in bd for m in i):
        d = (bd[i[0]] - bd[i[1]]) - (bd[i[2]] - bd[i[3]])
        print(f"interacción 2x2 {splits}: {(ob[i[0]] - ob[i[1]]) - (ob[i[2]] - ob[i[3]]):+.4f} "
              f"[{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")
    for a, b in PAIRS:
        if a in bd and b in bd:
            d = bd[a] - bd[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            res.append((a, b, ob[a] - ob[b], lo, hi, float((d <= 0).mean())))
    return res


def table_boot(path: Path, B: int):
    """Diferencia e IC por sesiones en el split aleatorio y en la media de los splits de cambio (tests distintos:
    se reportan por separado, sin un IC de la diferencia entre ambos)."""
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Random split} & \\multicolumn{3}{c}{Shift-split mean} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
             "Comparison & Diff. & 95\\% CI & Diff. & 95\\% CI & $P^*(\\text{diff}\\leq0)$ \\\\", "\\midrule"]
    rnd = {(a, b): (d, lo, hi) for a, b, d, lo, hi, _ in boot_rows(B, ["random"], seed=9)}
    res = boot_rows(B, DOMAIN)
    f = lambda d, lo, hi: f"{d:+.3f} & [{lo:+.3f}, {hi:+.3f}]".replace("-", "$-$")
    for a, b, d, lo, hi, p in res:
        lines.append(f"{ALL[a][0]} $-$ {ALL[b][0]} & {f(*rnd[(a, b)])} & {f(d, lo, hi)} & {p:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
    return res


def table_boot_splits(path: Path, B: int):
    """Intervalos por split de cambio (suplemento): cada split remuestrea sus propias sesiones."""
    names = {"set_exp2app": "Exp.$\\to$Comm.", "lighting_sunny2diffuse": "Sunny$\\to$Diffuse",
             "lighting_diffuse2sunny": "Diffuse$\\to$Sunny"}
    lines = ["\\begin{tabular}{llcc}", "\\toprule", "Split & Comparison & Difference & 95\\% CI \\\\", "\\midrule"]
    for k, split in enumerate(DOMAIN):
        for a, b, d, lo, hi, _ in boot_rows(B, [split], seed=k + 1):
            row = f"{d:+.3f} & [{lo:+.3f}, {hi:+.3f}]".replace("-", "$-$")
            lines.append(f"{names[split]} & {ALL[a][0]} $-$ {ALL[b][0]} & {row} \\\\")
        lines.append("\\midrule" if k < len(DOMAIN) - 1 else "\\bottomrule")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- pocas etiquetas en el destino
KS = ["5", "10", "25", "50", "all"]


def fewshot():
    r = defaultdict(list)
    for f in P1C.glob("t_*_s?/metrics.json"):
        m = json.loads(f.read_text())
        t = m["test"]
        pc = t["per_class"]
        r[m["run_name"]].append({"miou": t["miou"], "crop": pc["crop"]["iou"], "nlw": pc["nlw"]["iou"],
                                 "blw": pc["blw"]["iou"]})
    return r


def zero_shot(model: str, ds: str) -> dict:
    """Cero-shot a escala nativa sobre el mismo test que los ajustes: WE3DS test, WeedsGalore val+test."""
    split, sc = ("test", "1") if ds == "we3ds" else ("valtest", "1")
    vals = defaultdict(list)
    for f in list(P1B.glob(f"{model}_t3_random_s?/ext_{ds}_{split}.json")) + \
            list(P1C.glob(f"{model}_t3_random_s?/ext_{ds}_{split}.json")):
        r = json.loads(f.read_text())[sc]
        vals["miou"].append(r["miou"])
        for c in ("crop", "nlw", "blw"):
            vals[c].append(r["per_class"][c]["iou"])
    return {k: st.mean(v) for k, v in vals.items()}


SHORT = {"m1": "m1_segformer", "m3": "m3_dinov3b_frozen", "m4": "m4_dinov3b_lora"}


def fig_fewshot(r, out: Path):
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.4), sharex=True)
    x = np.arange(len(KS))
    for j, ds in enumerate(("we3ds", "weedsgalore")):
        for i, key in enumerate(("miou", "nlw")):
            ax = axs[i, j]
            for short, full in SHORT.items():
                lab, col, mk = MODELS[full]
                for init, ls in (("cnw", "-"), ("gen", ":")):
                    runs = [r[f"t_{short}_{init}_k{k}_t3_{ds}"] for k in KS]
                    y = [st.mean(v[key] for v in rr) for rr in runs]
                    e = [st.stdev(v[key] for v in rr) for rr in runs]
                    ax.errorbar(x, y, e, color=col, marker=mk, ms=4, lw=1.2, ls=ls, capsize=2,
                                label=f"{lab.split(' (')[0].split(' ', 1)[0]} {'CnW init' if init == 'cnw' else 'generic'}"
                                if (i, j) == (0, 0) else None)
                z = zero_shot(full, ds)[key]
                ax.axhline(z, color=col, lw=0.8, ls="--", alpha=0.7)
            ax.set_title(f"{'WE3DS' if ds == 'we3ds' else 'WeedsGalore'}", fontsize=8.5)
            ax.set_ylabel("mIoU" if key == "miou" else "NLW IoU")
            ax.set_xticks(x, ["5", "10", "25", "50", "all"])
    for ax in axs[1]:
        ax.set_xlabel("Labeled target images")
    fig.legend(loc="lower center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "fig_fewshot_target.pdf")
    plt.close(fig)


def table_fewshot(r, path: Path):
    lines = ["\\begin{tabular}{ll" + "c" * 6 + "}", "\\toprule",
             "Target & Model & 0 (zero-shot) & 5 & 10 & 25 & 50 & all \\\\", "\\midrule"]
    for ds, lab in (("we3ds", "WE3DS"), ("weedsgalore", "WeedsGalore")):
        for short, full in SHORT.items():
            z = zero_shot(full, ds)["miou"]
            cells = []
            for k in KS:
                c = st.mean(v["miou"] for v in r[f"t_{short}_cnw_k{k}_t3_{ds}"])
                g = st.mean(v["miou"] for v in r[f"t_{short}_gen_k{k}_t3_{ds}"])
                cells.append(f"{c:.3f} / {g:.3f}")
            lines.append(f"{lab} & {MODELS[full][0]} & {z:.3f} & " + " & ".join(cells) + " \\\\")
        if ds == "we3ds":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    out = REPO / args.out
    style()
    table_boot_splits(out / "tables/tab_boot_splits.tex", args.boot)
    for a, b, d, lo, hi, p in table_boot(out / "tables/tab_boot.tex", args.boot):
        print(f"{a} - {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.3f}")
    r = fewshot()
    fig_fewshot(r, out / "figures")
    table_fewshot(r, out / "tables/tab_fewshot.tex")
    for ds in ("we3ds", "weedsgalore"):
        for short, full in SHORT.items():
            print(ds, short, "zero", {k: round(v, 3) for k, v in zero_shot(full, ds).items()})


if __name__ == "__main__":
    main()
