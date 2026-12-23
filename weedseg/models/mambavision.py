"""M5: MambaVision (NVIDIA, CVPR 2025; híbrido Mamba + atención por ventanas) + decoder FPN con fusión a 1/4.

El backbone es jerárquico (1/4, 1/8, 1/16, 1/32), así que basta un FPN; se toma la salida de cada nivel antes de su
downsample. Requiere `mamba-ssm` (kernels CUDA: el forward no corre en CPU) y `mambavision` (licencia NVIDIA NC).
Regla de lr común: pesos preentrenados con lr base, decoder con lr * head_lr_mult.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov3 import conv_bn

WEIGHTS = {"mamba_vision_T": "mambavision_tiny_1k.pth.tar", "mamba_vision_S": "mambavision_small_1k.pth.tar"}
BASE_DIM = {"mamba_vision_T": 80, "mamba_vision_S": 96}  # canales del nivel 1; se duplican en cada nivel


class FPNHead(nn.Module):
    """Mapas a 1/4..1/32 -> FPN -> fusión a 1/4 -> logits (misma cabeza que la de M3/M4 sin la pirámide simple)."""

    def __init__(self, chans: list[int], num_classes: int, dim: int = 256):
        super().__init__()
        self.lateral = nn.ModuleList([conv_bn(c, dim) for c in chans])
        self.smooth = nn.ModuleList([conv_bn(dim, dim, 3) for _ in chans])
        self.fuse = conv_bn(len(chans) * dim, dim, 3)
        self.cls = nn.Conv2d(dim, num_classes, 1)

    def forward(self, feats):
        lat = [l(f) for f, l in zip(feats, self.lateral)]
        for i in range(len(lat) - 2, -1, -1):  # top-down
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[-2:], mode="bilinear", align_corners=False)
        outs = [s(x) for s, x in zip(self.smooth, lat)]
        size = outs[0].shape[-2:]
        outs = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.cls(self.fuse(torch.cat(outs, 1)))


class MambaVisionSeg(nn.Module):
    def __init__(self, num_classes: int, variant: str = "mamba_vision_T", pretrained: bool = True,
                 drop_path_rate: float = 0.1, decoder_dim: int = 256):
        super().__init__()
        from mambavision.models import mamba_vision

        self.backbone = getattr(mamba_vision, variant)(pretrained=False, drop_path_rate=drop_path_rate)
        if pretrained:  # el cargador de la librería usa torch.load(weights_only=True) y falla con PyTorch >= 2.6
            path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS[variant]
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(self.backbone.default_cfg["url"], str(path))
            with torch.serialization.safe_globals([argparse.Namespace]):
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
            missing, unexpected = self.backbone.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
            assert not missing and not unexpected, (missing, unexpected)
        self.backbone.norm = self.backbone.avgpool = self.backbone.head = nn.Identity()  # solo se usan los niveles
        dims = [BASE_DIM[variant] * 2 ** i for i in range(len(self.backbone.levels))]
        self.decoder = FPNHead(dims, num_classes, decoder_dim)

    def features(self, x):
        b = self.backbone
        x = b.patch_embed(x)
        feats = []
        for lvl in b.levels:
            ds, lvl.downsample = lvl.downsample, None  # salida del nivel antes de reducir resolución
            try:
                x = lvl(x)
            finally:
                lvl.downsample = ds
            feats.append(x)
            if ds is not None:
                x = ds(x)
        return feats

    def forward(self, x):
        logits = self.decoder(self.features(x))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def param_groups(self):
        """(preentrenados, nuevos)."""
        return list(self.backbone.parameters()), list(self.decoder.parameters())
