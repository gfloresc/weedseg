"""Métricas por planta (componente conexo), complementarias al IoU por píxel.

Una planta de referencia cuenta como detectada si al menos `cover` de su área se predice con su clase.
Una planta predicha cuenta como acierto si al menos `cover` de su área evaluable (sin píxeles ignorados) cae sobre
referencia de su clase; las componentes predichas que caen por completo en píxeles ignorados no se evalúan (ni
acierto ni error). No hay emparejamiento uno a uno: fusiones y fragmentaciones no se penalizan aparte. El umbral
principal es bajo a propósito (las máscaras de referencia son más gruesas que las hojas, sobre todo en gramíneas);
`covers` añade otros umbrales para análisis de sensibilidad (resultado en "by_cover").
"""
import cv2
import numpy as np

SIZE_BINS = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, np.inf)}


class ObjectCounter:
    def __init__(self, classes: list[str], ignore_index: int = 255, cover: float = 0.25, min_area: int = 16,
                 covers=(0.25, 0.5, 0.75)):
        self.classes, self.ignore, self.cover, self.min_area = classes, ignore_index, cover, min_area
        self.covers = sorted({cover, *covers})
        self.ids = [i for i, c in enumerate(classes) if c != "soil"]
        # por umbral: verdad [detectadas, total] por tamaño; predicción [aciertos, evaluables]
        self.gt_hit = {k: {c: {b: [0, 0] for b in SIZE_BINS} for c in classes} for k in self.covers}
        self.pred_hit = {k: {c: [0, 0] for c in classes} for k in self.covers}

    def _components(self, mask: np.ndarray, ok: np.ndarray, valid: np.ndarray | None = None):
        """(área, fracción en `ok` de los píxeles válidos) de cada componente de `mask` con área >= min_area;
        se descartan las componentes sin píxeles válidos."""
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        area = stats[1:, cv2.CC_STAT_AREA]
        hit = np.bincount(lab.ravel(), weights=ok.ravel().astype(np.float64), minlength=n)[1:]
        den = area.astype(np.float64) if valid is None else \
            np.bincount(lab.ravel(), weights=valid.ravel().astype(np.float64), minlength=n)[1:]
        keep = (area >= self.min_area) & (den > 0)
        return area[keep], hit[keep] / den[keep]

    def update(self, pred: np.ndarray, gt: np.ndarray):
        valid = gt != self.ignore
        for i in self.ids:
            c = self.classes[i]
            area, frac = self._components(gt == i, pred == i)
            _, pfrac = self._components(pred == i, gt == i, valid)
            for k in self.covers:
                for b, (lo, hi) in SIZE_BINS.items():
                    sel = (area >= lo) & (area < hi)
                    self.gt_hit[k][c][b][0] += int((frac[sel] >= k).sum())
                    self.gt_hit[k][c][b][1] += int(sel.sum())
                self.pred_hit[k][c][0] += int((pfrac >= k).sum())
                self.pred_hit[k][c][1] += len(pfrac)

    def _summary(self, k: float) -> dict:
        out = {}
        for i in self.ids:
            c = self.classes[i]
            g, ph = self.gt_hit[k][c], self.pred_hit[k][c]
            det, tot = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
            rec = det / tot if tot else None
            prec = ph[0] / ph[1] if ph[1] else None
            f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
            out[c] = {"recall": rec, "precision": prec, "f1": f1, "n_gt": tot, "n_pred": ph[1],
                      "recall_by_size": {b: (v[0] / v[1] if v[1] else None) for b, v in g.items()},
                      "n_gt_by_size": {b: v[1] for b, v in g.items()}}
        return out

    def compute(self) -> dict:
        return {"cover": self.cover, "min_area": self.min_area, "version": 2, "per_class": self._summary(self.cover),
                "by_cover": {str(k): self._summary(k) for k in self.covers}}
