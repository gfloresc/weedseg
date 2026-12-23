import random
from pathlib import Path

from .cropandweed import CropAndWeed
from .external import ACRE, WE3DS, WeedsGalore

EXTERNAL = {"we3ds": WE3DS, "weedsgalore": WeedsGalore, "acre": ACRE}

REPO = Path(__file__).resolve().parents[2]


def build_dataset(cfg: dict, split: str, train: bool, seed: int = 0):
    d = cfg["data"]
    split_file = REPO / d["split_dir"] / f"{split}.txt"  # split_dir es relativo a la raíz del repo
    if d["name"] == "cropandweed":
        ds = CropAndWeed(d["root"], split_file, d["treatment"], train=train, patch_size=d["patch_size"])
        frac = d.get("train_fraction", 1.0)
        if split == "train" and frac < 1.0:
            # Régimen de pocas etiquetas: subconjunto aleatorio de imágenes, distinto por semilla pero idéntico
            # entre variantes con la misma semilla (la comparación entre variantes es pareada).
            k = max(1, round(frac * len(ds.names)))
            ds.names = sorted(random.Random(1000 + seed).sample(sorted(ds.names), k))
        return ds
    if d["name"] in EXTERNAL:
        # Ajuste en el dominio destino: n_train imágenes etiquetadas del split oficial de entrenamiento, distintas por
        # semilla e idénticas entre modelos con la misma semilla.
        ds = EXTERNAL[d["name"]](d["root"], split, train=train, patch_size=d["patch_size"])
        k = d.get("n_train")
        if split == "train" and k and k < len(ds.names):
            ds.names = sorted(random.Random(2000 + seed).sample(sorted(ds.names), k))
        return ds
    raise ValueError(f"dataset desconocido: {d['name']}")
