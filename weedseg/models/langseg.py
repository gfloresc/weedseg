"""Segmentación con prototipos de clase en el espacio de texto, sobre DINOv3 congelado (método propuesto).

Cada píxel (mapa fusionado a 1/4 del decoder de M3, opcionalmente concatenado con una rama RGB de alta resolución) se
proyecta al espacio del codificador de texto y se compara por coseno con los G prototipos de cada clase; el logit de
clase agrega los G descriptores con logsumexp (multi-prototipo). Los prototipos vienen congelados de las
descripciones (protos='text') o se aprenden sin texto con la misma arquitectura (protos='learned', control).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov3 import DINOv3Seg, conv_bn
from .text_protos import encode_prompts, load_prompts


class RGBStem(nn.Module):
    """Rama ligera de alta resolución: RGB -> 1/4 de resolución, para estructuras delgadas (láminas de 2-5 px)."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(conv_bn(3, 32, 3), nn.MaxPool2d(2), conv_bn(32, 48, 3), nn.MaxPool2d(2),
                                 conv_bn(48, dim, 3))

    def forward(self, x):
        return self.net(x)


class DINOv3LangSeg(DINOv3Seg):
    def __init__(self, num_classes: int, classes: list[str], pretrained: str | None, protos: str = "text",
                 prompts: str = "configs/prompts/cnw_t3.yaml", variant: str = "expert",
                 text_encoder: str = "openai/clip-vit-large-patch14", n_protos: int = 6, hr: bool = False,
                 decoder_dim: int = 256, config_overrides: dict | None = None):
        super().__init__(num_classes, pretrained, "frozen", decoder_dim=decoder_dim,
                         config_overrides=config_overrides)
        self.decoder.cls = nn.Identity()  # se sustituye por la comparación con prototipos
        if protos == "text":
            t = encode_prompts(load_prompts(prompts, variant, classes), text_encoder)
            self.register_buffer("protos", t, persistent=False)
        elif protos == "learned":
            dim = 768 if "large" in text_encoder else 512
            self.protos = nn.Parameter(F.normalize(torch.randn(num_classes, n_protos, dim), dim=-1))
        else:
            raise ValueError(f"protos desconocido: {protos}")
        self.protos_mode = protos
        tdim = self.protos.shape[-1]
        self.stem = RGBStem() if hr else None
        cin = decoder_dim + (64 if hr else 0)
        self.proj = nn.Sequential(conv_bn(cin, decoder_dim, 3), nn.Conv2d(decoder_dim, tdim, 1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x):
        with torch.no_grad():
            feats = self.features(x)
        f = self.decoder.fused(feats)
        if self.stem is not None:
            f = torch.cat([f, self.stem(x)], 1)
        z = F.normalize(self.proj(f).float(), dim=1)
        p = F.normalize(self.protos.float(), dim=-1)
        sims = torch.einsum("bdhw,kgd->bkghw", z, p)
        logits = torch.logsumexp(sims * self.logit_scale.exp().clamp(max=100), dim=2) - math.log(p.shape[1])
        logits = logits + self.bias[None, :, None, None]
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
