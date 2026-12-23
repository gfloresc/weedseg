def build_model(cfg: dict, num_classes: int):
    m = cfg["model"]
    if m["name"] == "segformer":
        from .segformer import SegFormer
        return SegFormer(num_classes, m.get("pretrained", "nvidia/mit-b2"))
    if m["name"] == "deeplabv3plus":
        from .deeplab import DeepLabV3Plus
        return DeepLabV3Plus(num_classes, m.get("encoder", "resnet50"), m.get("encoder_weights", "imagenet"))
    if m["name"] == "dinov3":
        from .dinov3 import DINOv3Seg
        return DINOv3Seg(num_classes, m.get("pretrained"), m.get("mode", "frozen"), m.get("out_indices", (3, 6, 9, 12)),
                         m.get("lora_r", 16), m.get("lora_alpha", 16), m.get("lora_dropout", 0.05),
                         m.get("decoder_dim", 256), m.get("config_overrides"), m.get("grad_checkpointing", False))
    if m["name"] == "vit_frozen":
        from .vit_frozen import FrozenViTSeg
        return FrozenViTSeg(num_classes, m["pretrained"], m.get("out_indices", (3, 6, 9, 12)),
                            m.get("decoder_dim", 256), m.get("mode", "frozen"), m.get("lora_r", 16),
                            m.get("lora_alpha", 16), m.get("lora_dropout", 0.05))
    if m["name"] == "dinov3_lang":
        from .langseg import DINOv3LangSeg
        from ..datasets.labels import class_names
        return DINOv3LangSeg(num_classes, class_names(cfg["data"]["treatment"]), m.get("pretrained"),
                             m.get("protos", "text"), m.get("prompts", "configs/prompts/cnw_t3.yaml"),
                             m.get("variant", "expert"), m.get("text_encoder", "openai/clip-vit-large-patch14"),
                             m.get("n_protos", 6), m.get("hr", False), m.get("decoder_dim", 256),
                             m.get("config_overrides"))
    if m["name"] == "mambavision":
        from .mambavision import MambaVisionSeg
        return MambaVisionSeg(num_classes, m.get("variant", "mamba_vision_T"), m.get("pretrained", True),
                              m.get("drop_path_rate", 0.1), m.get("decoder_dim", 256))
    raise ValueError(f"modelo desconocido: {m['name']}")
