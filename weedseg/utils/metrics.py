import numpy as np
import torch


class ConfusionMatrix:
    """Acumula la matriz de confusión (filas = verdad, columnas = predicción) ignorando `ignore_index`."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.c, self.ignore = num_classes, ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        k = target != self.ignore
        idx = target[k].to(torch.int64) * self.c + pred[k].to(torch.int64)
        self.mat += torch.bincount(idx, minlength=self.c ** 2).reshape(self.c, self.c).cpu()

    def compute(self, class_names: list[str]) -> dict:
        m = self.mat.double().numpy()
        tp = np.diag(m)
        fp, fn = m.sum(0) - tp, m.sum(1) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (tp + fp + fn)
            dsc = 2 * tp / (2 * tp + fp + fn)
            prec = tp / (tp + fp)
            rec = tp / (tp + fn)
            row_norm = m / m.sum(1, keepdims=True)
        nz = lambda a: [None if np.isnan(x) else float(x) for x in a]
        per_class = {n: {"iou": nz(iou)[i], "dsc": nz(dsc)[i], "precision": nz(prec)[i], "recall": nz(rec)[i],
                         "support_px": int(m.sum(1)[i])} for i, n in enumerate(class_names)}
        return {"per_class": per_class, "miou": float(np.nanmean(iou)), "dsc_macro": float(np.nanmean(dsc)),
                "pixel_acc": float(tp.sum() / m.sum()), "confusion": m.astype(np.int64).tolist(),
                "confusion_row_norm": [nz(r) for r in row_norm], "classes": class_names}
