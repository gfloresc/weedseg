"""Prototipos de clase a partir de descripciones de texto (configs/prompts/*.yaml).

Cada clase tiene G descriptores; cada uno se codifica con un codificador de texto alineado con imágenes (CLIP) y se
normaliza. Resultado: tensor [K, G, D]. Se guarda en caché (clave = hash de los textos y del codificador), así el
entrenamiento no vuelve a cargar el codificador de texto ni necesita red.
"""
import hashlib
import json
import os
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("WEEDSEG_TEXT_CACHE", Path.home() / ".cache/weedseg/text_protos"))


def load_prompts(path: str, variant: str, classes: list[str]) -> list[list[str]]:
    d = yaml.safe_load((REPO / path).read_text())[variant]
    texts = [d[c] for c in classes]
    assert len({len(t) for t in texts}) == 1, "todas las clases deben tener el mismo número de descriptores"
    return texts


@torch.no_grad()
def encode_prompts(texts: list[list[str]], encoder: str = "openai/clip-vit-large-patch14") -> torch.Tensor:
    key = hashlib.sha256(json.dumps([encoder, texts]).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu")
    from transformers import AutoTokenizer, CLIPTextModelWithProjection

    tok = AutoTokenizer.from_pretrained(encoder)
    model = CLIPTextModelWithProjection.from_pretrained(encoder).eval()
    flat = [t for cls in texts for t in cls]
    batch = tok(flat, padding=True, truncation=True, max_length=77, return_tensors="pt")
    emb = model(**batch).text_embeds
    emb = torch.nn.functional.normalize(emb, dim=-1).reshape(len(texts), len(texts[0]), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, path)
    return emb
