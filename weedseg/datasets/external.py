"""Datasets externos para evaluar sin reentrenar (transferencia entre datasets), mapeados a T3.

Solo evaluación: devuelven la imagen normalizada a resolución nativa y la máscara T3 (soil, crop, nlw, blw; 255 =
ignorar). El reescalado al GSD de CropAndWeed se hace en evaluate(scale=...).

WeedsGalore (Celikkan et al., WACV 2025; CC BY 4.0). UAV a 5 m, 600x600, bandas sueltas R/G/B/NIR/RE en PNG de
16 bits (cámara multiespectral de banda estrecha, no RGB Bayer). Clases: 0 fondo, 1 maíz, 2 amaranto, 3 pasto de
corral (Echinochloa crus-galli), 4 Galinsoga, 5 "weed other". Splits oficiales en <root>/splits/{train,val,test}.txt.

WE3DS (Kitzler et al., Sensors 2023; CC BY 4.0). Carrito a 90 cm, cenital, RGB 1600x1144, 0.4 mm/px, BOKU (Austria).
Máscaras con el índice de línea de class_names.txt: 0 void, 1 soil, 2 broad bean, 3 corn spurry, 4 red-root amaranth,
5 common buckwheat, 6 pea, 7 red fingergrass, 8 common wild oat, 9 cornflower, 10 corn cockle, 11 corn,
12 milk thistle, 13 rye brome, 14 soybean, 15 sunflower, 16 narrow-leaved plantain, 17 small-flower geranium,
18 sugar beet. Split oficial train/test (60/40). Solo 403 de 2568 imágenes tienen maíz (158 en test).

ACRE (METRICS/ACRE 2022, Zenodo 8102217; CC BY 4.0). Robot de cuatro ruedas, Basler acA2000-50gc cenital,
2046x1080, Montoldre (Francia). Polígonos por planta en un XML por imagen (<clipping> con <class> crop/weed y <name>
en francés). 500 imágenes de maíz y 500 de frijol en 10 sesiones; splits oficiales train/test_dev/test_final en
split_dictionary.json (nombres de archivo de maíz y frijol mezclados).
"""
from pathlib import Path

import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .cropandweed import eval_transform, train_transform
from .labels import IGNORE, class_names

# "weed other" mezcla especies raras e indistinguibles (31 % de las instancias de maleza): no es ni NLW ni BLW.
WEEDSGALORE_T3 = {0: 0, 1: 1, 2: 3, 3: 2, 4: 3, 5: IGNORE}


# Gramíneas (Digitaria, Avena, Bromus) -> NLW; dicotiledóneas silvestres -> BLW; otros cultivos (haba, trigo
# sarraceno, chícharo, soya, girasol, remolacha) y void -> ignorar, como en el mapeo de CropAndWeed.
WE3DS_T3 = {1: 0, 11: 1, 7: 2, 8: 2, 13: 2, 3: 3, 4: 3, 9: 3, 10: 3, 12: 3, 16: 3, 17: 3}


def _lut(mapping: dict) -> np.ndarray:
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for k, v in mapping.items():
        lut[k] = v
    return lut


class _External(Dataset):
    """Base: subclases definen names (lista) y load(name) -> (rgb uint8, máscara T3). train=True aplica la misma
    aumentación que CropAndWeed (recortes aleatorios a resolución nativa)."""

    def _setup(self, train: bool, patch_size: int):
        self.classes = class_names("T3")
        self.tf = train_transform(patch_size) if train else eval_transform()

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img, mask = self.load(name)
        out = self.tf(image=img, mask=mask)
        return {"image": torch.from_numpy(out["image"].transpose(2, 0, 1).copy()),
                "mask": torch.from_numpy(out["mask"].astype(np.int64)), "name": name}


class WeedsGalore(_External):
    """split: train | val | test | valtest | all."""

    def __init__(self, root: str | Path, split: str = "test", train: bool = False, patch_size: int = 512):
        self.root = Path(root)
        parts = {"all": ("train", "val", "test"), "valtest": ("val", "test")}.get(split, (split,))
        self.names = [n for s in parts for n in self._read(s)]
        self.lut = _lut(WEEDSGALORE_T3)
        self._setup(train, patch_size)

    def _read(self, split: str) -> list[str]:
        return [ln.strip() for ln in (self.root / "splits" / f"{split}.txt").read_text().splitlines() if ln.strip()]

    def load(self, name: str):
        d = self.root / name[:10]
        bands = [cv2.imread(str(d / "images" / f"{name}_{b}.png"), cv2.IMREAD_UNCHANGED) for b in "RGB"]
        if any(b is None for b in bands):
            raise FileNotFoundError(d / "images" / name)
        # Estiramiento por banda (percentiles 1-99) a 8 bits: equivale a un balance de blancos por imagen y lleva
        # la reflectancia de banda estrecha a un rango comparable al de una cámara RGB.
        rgb = np.stack([np.clip((b - np.percentile(b, 1)) / (np.percentile(b, 99) - np.percentile(b, 1) + 1e-6),
                                0, 1) * 255 for b in map(lambda x: x.astype(np.float32), bands)], -1)
        raw = cv2.imread(str(d / "semantics" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        return rgb.round().astype(np.uint8), self.lut[raw]


class WE3DS(_External):
    """split: train | test | all, con sufijo _maize para quedarse solo con imágenes que contienen maíz."""

    def __init__(self, root: str | Path, split: str = "test_maize", train: bool = False, patch_size: int = 512):
        self.root = Path(root)
        base, maize_only = split.removesuffix("_maize"), split.endswith("_maize")
        parts = ("train", "test") if base == "all" else (base,)
        names = [ln.strip() for s in parts for ln in (self.root / f"{s}.txt").read_text().splitlines() if ln.strip()]
        if maize_only:
            names = [n for n in names if (self._mask(n) == 11).any()]
        self.names = names
        self.lut = _lut(WE3DS_T3)
        self._setup(train, patch_size)

    def _mask(self, name: str) -> np.ndarray:
        m = cv2.imread(str(self.root / "annotations" / "segmentation" / "SegmentationLabel" / f"img_{name}.png"),
                       cv2.IMREAD_UNCHANGED)
        if m is None:
            raise FileNotFoundError(name)
        return m if m.ndim == 2 else m[..., 0]

    def load(self, name: str):
        img = cv2.imread(str(self.root / "images" / f"img_{name}.png"), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(name)
        if img.dtype == np.uint16:
            img = (img / 257).astype(np.uint8)
        return cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB), self.lut[self._mask(name)]


# ACRE: nombres en francés; el ray-grass (Lolium perenne) es la única gramínea. El frijol y lo no reconocido se ignoran.
ACRE_T3 = {"mais": 1, "ray-grass": 2, "raygrass": 2, "ray grass": 2, "lolium": 2, "chenopode": 3, "matricaire": 3,
           "moutarde": 3, "sinapis": 3}


class ACRE(_External):
    """split: all (500 imágenes de maíz) | test (maíz de test_dev + test_final) | train."""

    def __init__(self, root: str | Path, split: str = "all", train: bool = False, patch_size: int = 512):
        self.root = Path(root)
        maize = sorted((self.root / "data" / "Maize").glob("*/*.jpg"))
        if split != "all":
            sp = json.loads((self.root / "split_dictionary.json").read_text())
            keep = set(sp["train"]) if split == "train" else set(sp["test_dev"]) | set(sp["test_final"])
            maize = [f for f in maize if f.name in keep]
        self.paths = {f"{f.parent.name}/{f.stem}": f for f in maize}
        self.names = sorted(self.paths)
        self._setup(train, patch_size)

    def mask(self, name: str, shape) -> np.ndarray:
        """Rasteriza los polígonos: primero el maíz y después las malezas (las plantas pequeñas quedan encima)."""
        root = ET.parse(self.paths[name].with_suffix(".xml")).getroot()
        m = np.zeros(shape[:2], np.uint8)
        clips = []
        for c in root.iter("clipping"):
            nm = (c.findtext("name") or "").strip().lower()
            cls = ACRE_T3.get(nm, IGNORE)
            pts = np.array([[int(float(p.get("x"))), int(float(p.get("y")))] for p in c.iter("point")], np.int32)
            if len(pts) >= 3:
                clips.append((cls, pts))
        order = {1: 0, IGNORE: 1, 3: 2, 2: 3}
        for cls, pts in sorted(clips, key=lambda t: order[t[0]]):
            cv2.fillPoly(m, [pts], int(cls))
        return m

    def load(self, name: str):
        img = cv2.imread(str(self.paths[name]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.paths[name])
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), self.mask(name, img.shape)
