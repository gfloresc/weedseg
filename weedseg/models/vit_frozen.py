"""Controles del backbone de M3: otro ViT-B congelado con el mismo decoder (SimplePyramidFPN) que M3.

- DINOv2 ViT-B/14 (autosupervisado, LVD-142M): facebook/dinov2-base
- ViT-B/16 supervisado (ImageNet-21k): google/vit-base-patch16-224-in21k
- DINO ViT-B/16 (autosupervisado, ImageNet-1k): facebook/dino-vitb16
- DeiT-B/16 (supervisado, ImageNet-1k): facebook/deit-base-patch16-224

mode="lora" añade LoRA (peft) en query/value de cada bloque con la misma configuración que M4 (r=16, alpha=16,
dropout 0.05); el resto del backbone sigue congelado.

Mismas capas de salida (3, 6, 9, 12) y la misma norma final que M3. La entrada se rellena hasta un múltiplo del
tamaño de patch (14 en DINOv2) y los logits se recortan al tamaño original, para no reescalar la imagen.
Las imágenes llegan normalizadas con media/desviación de ImageNet; si el backbone espera otra normalización
(el ViT de Google usa 0.5/0.5) se convierte dentro del modelo.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .dinov3 import SimplePyramidFPN

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
NORMS = {"google/vit-base-patch16-224-in21k": HALF, "facebook/deit-base-patch16-224": HALF}


class FrozenViTSeg(nn.Module):
    def __init__(self, num_classes: int, pretrained: str, out_indices=(3, 6, 9, 12), decoder_dim: int = 256,
                 mode: str = "frozen", lora_r: int = 16, lora_alpha: int = 16, lora_dropout: float = 0.05):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(pretrained, add_pooling_layer=False) \
            if "dinov2" not in pretrained else AutoModel.from_pretrained(pretrained)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.mode = mode
        if mode == "lora":
            from peft import LoraConfig, inject_adapter_in_model
            targets = ["query", "value"] if self.backbone.config.model_type == "vit" else None
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=targets)
            self.backbone = inject_adapter_in_model(cfg, self.backbone)
            for n, p in self.backbone.named_parameters():
                p.requires_grad = "lora_" in n
        elif mode != "frozen":
            raise ValueError(f"mode desconocido: {mode}")
        c = self.backbone.config
        self.patch = c.patch_size
        self.n_prefix = 1 + getattr(c, "num_register_tokens", 0)
        self.out_indices = list(out_indices)
        self.is_vit = c.model_type == "vit"
        mean, std = IMAGENET
        tmean, tstd = NORMS.get(pretrained, IMAGENET)
        # x_backbone = x * a + b  (deshace la normalización de ImageNet y aplica la del backbone)
        a = torch.tensor(std) / torch.tensor(tstd)
        b = (torch.tensor(mean) - torch.tensor(tmean)) / torch.tensor(tstd)
        self.register_buffer("a", a.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("b", b.view(1, 3, 1, 1), persistent=False)
        self.decoder = SimplePyramidFPN(c.hidden_size, num_classes, decoder_dim)

    def features(self, x):
        x = x * self.a + self.b
        H, W = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        kw = {"interpolate_pos_encoding": True} if self.is_vit else {}
        out = self.backbone(pixel_values=x, output_hidden_states=True, **kw)
        norm = self.backbone.layernorm
        feats = []
        for i in self.out_indices:
            t = norm(out.hidden_states[i])[:, self.n_prefix:]
            feats.append(t.transpose(1, 2).reshape(t.shape[0], -1, H, W))
        return feats

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % self.patch, (-w) % self.patch
        xp = F.pad(x, (0, pw, 0, ph)) if ph or pw else x
        if self.mode == "frozen":
            with torch.no_grad():
                feats = self.features(xp)
        else:
            feats = self.features(xp)
        logits = self.decoder(feats)
        logits = F.interpolate(logits, size=xp.shape[-2:], mode="bilinear", align_corners=False)
        return logits[..., :h, :w]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()
        return self

    def param_groups(self):
        return [], [p for p in self.parameters() if p.requires_grad]
