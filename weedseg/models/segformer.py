"""M1: SegFormer (MiT-B2) de `transformers`, encoder preentrenado en ImageNet y decoder nuevo."""
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class SegFormer(nn.Module):
    def __init__(self, num_classes: int, pretrained: str = "nvidia/mit-b2"):
        super().__init__()
        self.net = SegformerForSemanticSegmentation.from_pretrained(pretrained, num_labels=num_classes,
                                                                    ignore_mismatched_sizes=True)

    def forward(self, x):
        logits = self.net(pixel_values=x).logits  # 1/4 de la resolución de entrada
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def param_groups(self):
        """(backbone, cabeza): la cabeza aprende con lr mayor."""
        enc = [p for n, p in self.named_parameters() if "segformer.encoder" in n]
        head = [p for n, p in self.named_parameters() if "segformer.encoder" not in n]
        return enc, head
