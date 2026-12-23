"""M3/M4: DINOv3 ViT + decoder de pirámide simple (tipo ViTDet) con fusión FPN a 1/4.

M3: backbone congelado. M4: backbone congelado + LoRA (peft) en q_proj y v_proj de cada bloque.
Regla de lr común a todos los modelos: pesos preentrenados con lr base, parámetros nuevos (decoder, LoRA) con
lr * head_lr_mult.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DINOv3ViTConfig, DINOv3ViTModel


def conv_bn(cin, cout, k=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class SimplePyramidFPN(nn.Module):
    """4 mapas a 1/16 -> escalas 1/4, 1/8, 1/16, 1/32 -> FPN -> fusión a 1/4 -> logits."""

    def __init__(self, in_dim: int, num_classes: int, dim: int = 256):
        super().__init__()
        self.scales = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(in_dim, in_dim // 2, 2, 2), nn.BatchNorm2d(in_dim // 2), nn.GELU(),
                          nn.ConvTranspose2d(in_dim // 2, in_dim // 4, 2, 2)),
            nn.ConvTranspose2d(in_dim, in_dim // 2, 2, 2),
            nn.Identity(),
            nn.MaxPool2d(2),
        ])
        chans = [in_dim // 4, in_dim // 2, in_dim, in_dim]
        self.lateral = nn.ModuleList([conv_bn(c, dim) for c in chans])
        self.smooth = nn.ModuleList([conv_bn(dim, dim, 3) for _ in chans])
        self.fuse = conv_bn(4 * dim, dim, 3)
        self.cls = nn.Conv2d(dim, num_classes, 1)

    def forward(self, feats):
        return self.cls(self.fused(feats))

    def fused(self, feats):
        """Mapa fusionado a 1/4 (dim canales) antes del clasificador."""
        lat = [l(s(f)) for f, s, l in zip(feats, self.scales, self.lateral)]
        for i in range(len(lat) - 2, -1, -1):  # top-down
            lat[i] = lat[i] + F.interpolate(lat[i + 1], size=lat[i].shape[-2:], mode="bilinear", align_corners=False)
        outs = [s(x) for s, x in zip(self.smooth, lat)]
        size = outs[0].shape[-2:]
        outs = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.fuse(torch.cat(outs, 1))


class DINOv3Seg(nn.Module):
    def __init__(self, num_classes: int, pretrained: str | None, mode: str = "frozen",
                 out_indices=(3, 6, 9, 12), lora_r: int = 16, lora_alpha: int = 16, lora_dropout: float = 0.05,
                 decoder_dim: int = 256, config_overrides: dict | None = None, grad_checkpointing: bool = False):
        super().__init__()
        if pretrained:
            self.backbone = DINOv3ViTModel.from_pretrained(pretrained)
        else:  # solo para pruebas sin pesos
            self.backbone = DINOv3ViTModel(DINOv3ViTConfig(**(config_overrides or {})))
        self.out_indices = list(out_indices)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.mode = mode
        if mode == "lora":
            from peft import LoraConfig, inject_adapter_in_model
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=["q_proj", "v_proj"])
            self.backbone = inject_adapter_in_model(cfg, self.backbone)
            for n, p in self.backbone.named_parameters():
                p.requires_grad = "lora_" in n
        elif mode != "frozen":
            raise ValueError(f"mode desconocido: {mode}")
        self.grad_checkpointing = grad_checkpointing
        c = self.backbone.config
        self.patch = c.patch_size
        self.n_prefix = 1 + c.num_register_tokens
        self.decoder = SimplePyramidFPN(c.hidden_size, num_classes, decoder_dim)

    def features(self, x):
        b = self.backbone
        h = b.embeddings(x.to(b.embeddings.patch_embeddings.weight.dtype))
        pos = b.rope_embeddings(x)
        H, W = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        feats = []
        for i, layer in enumerate(b.layer, start=1):
            if self.grad_checkpointing and self.training and self.mode == "lora":
                h = torch.utils.checkpoint.checkpoint(lambda t: layer(t, position_embeddings=pos), h,
                                                      use_reentrant=False)
            else:
                h = layer(h, position_embeddings=pos)
            if i in self.out_indices:
                t = b.norm(h)[:, self.n_prefix:]
                feats.append(t.transpose(1, 2).reshape(t.shape[0], -1, H, W))
        return feats

    def forward(self, x):
        if self.mode == "frozen":
            with torch.no_grad():
                feats = self.features(x)
        else:
            feats = self.features(x)
        logits = self.decoder(feats)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()
        return self

    def param_groups(self):
        """(preentrenados entrenables, nuevos). Aquí no se entrena ningún peso preentrenado."""
        new = [p for p in self.parameters() if p.requires_grad]
        return [], new
