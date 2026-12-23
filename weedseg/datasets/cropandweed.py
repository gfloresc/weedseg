"""Cargador de CropAndWeed con mapeo a T2/T3.

Estructura esperada en `root` (la que produce la descarga oficial):
    images/<nombre>.jpg
    labelIds/CropAndWeed/<nombre>.png   máscara con los IDs originales (0 = suelo, 255 = Vegetation)
    params/<nombre>.csv                 moisture,soil,lighting,separability
"""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .labels import IGNORE, build_lut, class_names

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def read_split(path: str | Path) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def train_transform(patch_size: int) -> A.Compose:
    # Recorte aleatorio en resolución original: no se redimensiona la imagen completa.
    return A.Compose([
        A.PadIfNeeded(patch_size, patch_size, border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=IGNORE),
        A.RandomCrop(patch_size, patch_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5),
        A.Normalize(mean=MEAN, std=STD),
    ])


def eval_transform() -> A.Compose:
    return A.Compose([A.Normalize(mean=MEAN, std=STD)])


class CropAndWeed(Dataset):
    def __init__(self, root: str | Path, split_file: str | Path, treatment: str, train: bool,
                 patch_size: int = 512):
        self.root = Path(root)
        self.names = read_split(split_file)
        self.treatment = treatment
        self.classes = class_names(treatment)
        self.lut = build_lut(treatment)
        self.train = train
        self.tf = train_transform(patch_size) if train else eval_transform()

    def __len__(self) -> int:
        return len(self.names)

    def load(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        img = cv2.imread(str(self.root / "images" / f"{name}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.root / "images" / f"{name}.jpg")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raw = cv2.imread(str(self.root / "labelIds" / "CropAndWeed" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(self.root / "labelIds" / "CropAndWeed" / f"{name}.png")
        if raw.shape != img.shape[:2]:
            raise ValueError(f"{name}: máscara {raw.shape} vs imagen {img.shape[:2]}")
        return img, self.lut[raw]

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img, mask = self.load(name)
        out = self.tf(image=img, mask=mask)
        image = torch.from_numpy(out["image"].transpose(2, 0, 1).copy())
        mask = torch.from_numpy(out["mask"].astype(np.int64))
        return {"image": image, "mask": mask, "name": name}
