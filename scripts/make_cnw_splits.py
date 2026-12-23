"""Inventario de CropAndWeed y generación de splits versionados.

1) Recorre labelIds/CropAndWeed y params/ y escribe un índice por imagen (conteo de píxeles por grupo de
   etiquetas + metadatos) en $DATA_ROOT/cropandweed/index.csv (fuera de git: deriva de los datos).
2) Escribe los splits en splits/cropandweed_maize/<esquema>/{train,val,test}.txt (dentro de git).

Uso: python scripts/make_cnw_splits.py [--seed 0] [--workers 4]
"""
import argparse
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from weedseg.datasets.labels import BLW, MAIZE, NLW, OTHER_CROPS

REPO = Path(__file__).resolve().parents[1]
GROUPS = {"soil": [0], "maize": MAIZE, "nlw": NLW, "blw": BLW, "other_crop": OTHER_CROPS, "horsetail": [98],
          "vegetation": [255]}


def scan(args):
    root, name = args
    m = cv2.imread(str(root / "labelIds" / "CropAndWeed" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    bc = np.bincount(m.ravel(), minlength=256)
    row = {"name": name, "set": "app" if name.startswith("ave") else "exp", "session": name[:8],
           "height": m.shape[0], "width": m.shape[1]}
    row.update({f"px_{g}": int(bc[ids].sum()) for g, ids in GROUPS.items()})
    p = pd.read_csv(root / "params" / f"{name}.csv")
    row.update(p.iloc[0].to_dict())
    return row


def build_index(root: Path, workers: int) -> pd.DataFrame:
    names = sorted(p.stem for p in (root / "labelIds" / "CropAndWeed").glob("*.png"))
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(scan, [(root, n) for n in names], chunksize=64))
    return pd.DataFrame(rows)


def write(scheme: str, parts: dict[str, list[str]], note: str):
    out = REPO / "splits" / "cropandweed_maize" / scheme
    out.mkdir(parents=True, exist_ok=True)
    for split, names in parts.items():
        (out / f"{split}.txt").write_text("".join(f"{n}\n" for n in sorted(names)))
    sizes = ", ".join(f"{k}={len(v)}" for k, v in parts.items())
    print(f"{scheme:24s} {sizes}")
    return f"| `{scheme}` | {sizes} | {note} |"


def split_names(names: list[str], fracs, rng: random.Random):
    names = sorted(names)
    rng.shuffle(names)
    n = len(names)
    a, b = round(fracs[0] * n), round((fracs[0] + fracs[1]) * n)
    return names[:a], names[a:b], names[b:]


def split_groups(df: pd.DataFrame, fracs, rng: random.Random):
    """Asigna sesiones completas a cada split hasta alcanzar la fracción de imágenes."""
    sessions = sorted(df["session"].unique())
    rng.shuffle(sessions)
    sizes = df.groupby("session").size()
    n, acc, parts = len(df), 0, ([], [], [])
    bounds = np.cumsum(fracs)[:-1] * n
    for s in sessions:
        k = int(np.searchsorted(bounds, acc, side="right"))
        parts[k].append(s)
        acc += sizes[s]
    return [df[df["session"].isin(p)]["name"].tolist() for p in parts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dev_size", type=int, default=500)
    args = ap.parse_args()

    root = Path(os.path.expanduser(os.environ.get("DATA_ROOT", "~/datasets"))) / "cropandweed" / "data"
    index_path = root.parent / "index.csv"
    if index_path.exists():
        df = pd.read_csv(index_path)
    else:
        df = build_index(root, args.workers)
        df.to_csv(index_path, index=False)
    print(f"índice: {len(df)} imágenes, {df['session'].nunique()} sesiones -> {index_path}")

    # Fase 1: solo imágenes con maíz anotado (el cultivo objetivo).
    mz = df[df["px_maize"] > 0].reset_index(drop=True)
    print(f"con maíz: {len(mz)} imágenes, {mz['session'].nunique()} sesiones")

    # Consistencia de metadatos dentro de cada sesión (determina si se puede agrupar por sesión).
    for col in ["lighting", "moisture", "soil", "separability"]:
        n_mixed = int((mz.groupby("session")[col].nunique() > 1).sum())
        print(f"  sesiones con '{col}' mixto: {n_mixed}")

    fr = (0.70, 0.15, 0.15)
    rows = []

    # Estándar: aleatorio por imagen, como el paper anterior y el de CropAndWeed.
    tr, va, te = split_names(mz["name"].tolist(), fr, random.Random(args.seed))
    rows.append(write("random", {"train": tr, "val": va, "test": te},
                      "Aleatorio por imagen 70/15/15 (comparación con trabajos previos)."))

    # Subconjunto de desarrollo: muestra del split estándar con la misma proporción.
    rng = random.Random(args.seed)
    k = [round(f * args.dev_size) for f in fr]
    dev = {s: rng.sample(sorted(p), n) for s, p, n in zip(["train", "val", "test"], [tr, va, te], k)}
    rows.append(write("random_dev500", dev, f"Submuestra de `random` ({args.dev_size} imágenes) para depurar."))

    # Por sesión (sitio + fecha no vistos).
    tr, va, te = split_groups(mz, fr, random.Random(args.seed))
    rows.append(write("session", {"train": tr, "val": va, "test": te},
                      "Sesiones completas 70/15/15: sitio y fecha de prueba no vistos."))
    rng = random.Random(args.seed)
    dev = {s: rng.sample(sorted(p), n) for s, p, n in zip(["train", "val", "test"], [tr, va, te], k)}
    rows.append(write("session_dev500", dev,
                      f"Submuestra de `session` ({args.dev_size} imágenes), mismo tamaño que `random_dev500`."))

    # Por tipo de sitio: parcelas experimentales -> campos comerciales.
    def held_out(scheme, train_mask, test_mask, note):
        tr_pool = mz[train_mask]
        tr, va, _ = split_groups(tr_pool, (0.85, 0.15, 0.0), random.Random(args.seed))
        return write(scheme, {"train": tr, "val": va, "test": mz[test_mask]["name"].tolist()}, note)

    rows.append(held_out("set_exp2app", mz["set"] == "exp", mz["set"] == "app",
                         "Entrena en parcelas experimentales (vwg), prueba en campos comerciales (ave)."))
    # Iluminación: se excluyen las sesiones con iluminación mixta para que ninguna sesión cruce train/test.
    pure = mz.groupby("session")["lighting"].transform("nunique") == 1
    rows.append(held_out("lighting_sunny2diffuse", pure & (mz["lighting"] == 0), pure & (mz["lighting"] == 1),
                         "Entrena con sol directo, prueba con luz difusa (sin sesiones mixtas)."))
    rows.append(held_out("lighting_diffuse2sunny", pure & (mz["lighting"] == 1), pure & (mz["lighting"] == 0),
                         "Entrena con luz difusa, prueba con sol directo (sin sesiones mixtas)."))

    readme = REPO / "splits" / "cropandweed_maize" / "README.md"
    readme.write_text(
        "# Splits de CropAndWeed (imágenes con maíz)\n\n"
        f"Generados con `python scripts/make_cnw_splits.py --seed {args.seed}`. No regenerar: estos archivos "
        "son la referencia. Imágenes incluidas: las que tienen al menos un píxel de maíz (IDs 1-6). "
        "En los esquemas por grupo, val sale de sesiones distintas a las de train.\n\n"
        "| Esquema | Tamaños | Descripción |\n|---|---|---|\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
