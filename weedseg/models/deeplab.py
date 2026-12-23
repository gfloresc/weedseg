"""M2: DeepLabV3+ con encoder ResNet-50 (ImageNet) de `segmentation-models-pytorch`."""
import segmentation_models_pytorch as smp
import torch.nn as nn


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes: int, encoder: str = "resnet50", encoder_weights: str = "imagenet"):
        super().__init__()
        self.net = smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=encoder_weights, classes=num_classes)

    def forward(self, x):
        return self.net(x)  # ya sale a la resolución de entrada

    def param_groups(self):
        """(backbone, cabeza): la cabeza aprende con lr mayor."""
        enc = list(self.net.encoder.parameters())
        ids = {id(p) for p in enc}
        head = [p for p in self.parameters() if id(p) not in ids]
        return enc, head
