import torch
import torch.nn as nn
import torch.nn.functional as F


class CEDiceLoss(nn.Module):
    """Entropía cruzada + Dice multiclase (soft), ambas ignorando `ignore_index`.

    `dice_present_only`: el Dice se promedia solo sobre las clases presentes en el batch. Sin esto, una clase
    ausente aporta 1 - eps / (sum p + eps), que castiga cualquier probabilidad predicha para ella; con clases raras
    (NLW ~0.1 % de los píxeles) eso puede llevar a no predecirlas nunca.
    """

    def __init__(self, num_classes: int, ignore_index: int = 255, ce_weight: float = 1.0,
                 dice_weight: float = 1.0, eps: float = 1.0, dice_present_only: bool = True):
        super().__init__()
        self.c, self.ignore, self.wce, self.wd, self.eps = num_classes, ignore_index, ce_weight, dice_weight, eps
        self.present_only = dice_present_only

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, ignore_index=self.ignore)
        valid = (target != self.ignore).unsqueeze(1)
        probs = logits.float().softmax(1) * valid
        onehot = F.one_hot(target.clamp(max=self.c - 1), self.c).permute(0, 3, 1, 2) * valid
        inter = (probs * onehot).sum((0, 2, 3))
        denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
        score = (2 * inter + self.eps) / (denom + self.eps)
        if self.present_only:
            score = score[onehot.sum((0, 2, 3)) > 0]
        dice = 1 - score.mean()
        return self.wce * ce + self.wd * dice, {"ce": ce.detach(), "dice": dice.detach()}


def _erode(m):
    return -F.max_pool2d(-m, 3, 1, 1)


def _dilate(m):
    return F.max_pool2d(m, 3, 1, 1)


@torch.no_grad()
def morph_skeleton(mask: torch.Tensor, max_iter: int = 24) -> torch.Tensor:
    """Esqueleto morfológico (Lantuéjoul) de máscaras binarias [B,C,H,W], engrosado a un tubo de 3 px."""
    skel = torch.zeros_like(mask)
    e = mask
    for _ in range(max_iter):
        if not e.any():
            break
        skel = torch.maximum(skel, (e - _dilate(_erode(e))).clamp(min=0))
        e = _erode(e)
    return _dilate(skel)


class SkeletonRecallLoss(nn.Module):
    """Skeleton Recall (Kirchhoff et al., ECCV 2024): 1 - recall suave de la predicción sobre el esqueleto (tubo) de
    la referencia, por clase y solo en las clases presentes del batch. Premia conservar estructuras delgadas."""

    def __init__(self, classes: list[int], ignore_index: int = 255):
        super().__init__()
        self.classes, self.ignore = classes, ignore_index

    def forward(self, logits, target):
        probs = logits.float().softmax(1)
        valid = (target != self.ignore).unsqueeze(1).float()
        gt = torch.stack([(target == c).float() for c in self.classes], 1)
        tube = morph_skeleton(gt) * valid
        p = probs[:, self.classes]
        num, den = (p * tube).sum((0, 2, 3)), tube.sum((0, 2, 3))
        present = den > 0
        if not present.any():
            return logits.sum() * 0
        return 1 - (num[present] / den[present]).mean()
