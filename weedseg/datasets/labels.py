"""Mapeo de las etiquetas originales de CropAndWeed a los tratamientos T2 y T3.

IDs fuente: cnw/utilities/datasets.py del repo oficial (variante 'CropAndWeed').
Clasificación monocot/dicot: tablas 6-7 del suplementario (Steininger et al., WACV 2023).
"""
import numpy as np

IGNORE = 255

MAIZE = [1, 2, 3, 4, 5, 6]

# Malezas de hoja angosta (NLW): todas Poaceae, igual al grupo 'Grasses' de Fine24.
NLW = [31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86]

# Malezas de hoja ancha (BLW): el resto de malezas de CropsOrWeed9 (todas dicotiledóneas) ...
_CROPSORWEED9_WEEDS = [31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86, 32, 29, 33, 37, 49, 30, 44, 66, 87, 89, 91,
                       61, 79, 34, 41, 52, 35, 36, 78, 38, 39, 71, 72, 88, 42, 45, 70, 47, 51, 54, 58, 60, 80,
                       83, 96, 22, 63, 85, 56, 57, 64, 77, 50, 59, 67, 76]
# ... más las malezas dicotiledóneas que CropsOrWeed9 deja fuera por ser raras
# (verdolaga, galium, artemisa, pensamiento, zanahoria silvestre, diente de león, etc.).
_EXTRA_DICOT_WEEDS = [40, 43, 46, 53, 55, 73, 82, 90, 95, 97, 99]
BLW = sorted(set(_CROPSORWEED9_WEEDS) - set(NLW)) + _EXTRA_DICOT_WEEDS

# Todo lo demás se ignora en pérdida y métricas:
#  - otros cultivos (remolacha, soya, girasol, ...), que en imágenes de maíz no son ni cultivo objetivo ni maleza;
#  - cola de caballo (98), que no es monocot ni dicot;
#  - 'Vegetation' (255): instancias diminutas, ambiguas o excluidas por los autores.
OTHER_CROPS = [i for i in range(7, 100) if i not in NLW and i not in BLW and i != 98]

TREATMENTS = {
    "T2": {"classes": ["soil", "crop", "weed"],
           "map": {0: [0], 1: MAIZE, 2: NLW + BLW}},
    "T3": {"classes": ["soil", "crop", "nlw", "blw"],
           "map": {0: [0], 1: MAIZE, 2: NLW, 3: BLW}},
}


def build_lut(treatment: str) -> np.ndarray:
    """LUT de 256 entradas: id CropAndWeed -> id del tratamiento (IGNORE si no aplica)."""
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for target, sources in TREATMENTS[treatment]["map"].items():
        lut[sources] = target
    return lut


def class_names(treatment: str) -> list[str]:
    return TREATMENTS[treatment]["classes"]
