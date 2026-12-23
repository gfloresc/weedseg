#!/bin/bash
# Correr una vez en el nodo de login (con internet) antes de lanzar trabajos: descarga los pesos preentrenados
# al caché de Hugging Face en scratch. DINOv3 requiere 'hf auth login' con una cuenta que tenga acceso.
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-${SCRATCH_DIR:-/scratch/user/$USER}/hf_cache}
.venv/bin/python - <<'EOF'
import segmentation_models_pytorch as smp
from huggingface_hub import snapshot_download
for repo in ["nvidia/mit-b2", "nvidia/mit-b5", "facebook/dinov3-vitb16-pretrain-lvd1689m", "facebook/dinov2-base",
             "google/vit-base-patch16-224-in21k", "facebook/dino-vitb16", "facebook/deit-base-patch16-224"]:
    print(repo, snapshot_download(repo))
smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet")  # pesos ImageNet de M2 (caché de torch)
from weedseg.models.mambavision import MambaVisionSeg
MambaVisionSeg(4)  # pesos ImageNet de M5 (caché de torch)
print("listo")
EOF
