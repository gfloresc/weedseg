# weedseg: maize–weed segmentation beyond random splits

Code, versioned splits, per-run metrics and manuscript sources for

> **Beyond random splits: how far frozen foundation backbones generalize in maize–weed segmentation**
> Gerardo Flores<sup>1,2</sup> and Abraham Rodríguez-Mata<sup>2</sup>. Manuscript, 2026.
> <sup>1</sup> RAPTOR Lab, Texas A&M International University, Laredo, TX, USA.
> <sup>2</sup> Tecnológico Nacional de México / Instituto Tecnológico de Chihuahua, Chihuahua, Mexico.
>
> [[PDF]](paper/cea/main.pdf) [[Supplement]](paper/cea/supplement.pdf)

Weed segmentation models are usually ranked on random image splits, where training and test images share capture
sessions. This repository holds out sessions, fields and illumination instead, and asks which backbones still work, why,
and what happens on another camera.

<p align="center"><img src="docs/teaser.png" width="560" alt="Test mIoU of each backbone on the random split and averaged over three domain-shift splits"></p>

## Main findings

- **Random splits do not rank backbones.** Eleven backbones lie within 0.03 mIoU of each other in-distribution.
- **Frozen DINOv2 and DINOv3 are the most robust on average, and the cheapest to train.** Under field and illumination
  shift they lose 0.029–0.031 mIoU, compared with 0.048–0.079 for the SegFormer, CNN, state-space and other ViT-B models.
- **Neither architecture, freezing nor self-supervision alone explains it.** The same ViT-B pretrained with ImageNet-21k
  labels does no better than SegFormer, and DINO and DeiT pretrained on ImageNet-1k perform alike.
- **A similar camera is not enough for transfer.** Performance holds on WE3DS, most weeds are missed on ACRE, and every
  model fails on UAV images (WeedsGalore), where about ten labeled images recover most of the loss.
- **Grass weeds remain the bottleneck** (IoU 0.29–0.41 under shift), and they are lost to soil rather than to maize.

Test mIoU for soil / maize / narrow-leaf / broad-leaf weeds (T3), mean of three seeds. *Shift* averages the three
domain-shift splits and *Gap* is Random − Shift.

| Model | Random | Session | Exp.→Comm. | Sunny→Diffuse | Diffuse→Sunny | Shift | Gap |
|---|---|---|---|---|---|---|---|
| M1 SegFormer-B2 | **0.803** | **0.779** | 0.740 | 0.781 | 0.722 | 0.748 | 0.055 |
| M2 DeepLabV3+ R50 | 0.785 | 0.758 | 0.710 | 0.744 | 0.681 | 0.712 | 0.073 |
| M3 DINOv3-B (frozen) | 0.793 | 0.775 | 0.742 | 0.789 | 0.756 | 0.762 | 0.031 |
| M4 DINOv3-B (LoRA) | 0.802 | 0.776 | 0.757 | 0.783 | **0.758** | 0.766 | 0.036 |
| M5 MambaVision-T | 0.801 | 0.773 | 0.732 | 0.726 | 0.711 | 0.723 | 0.079 |
| M6 SegFormer-B5 | 0.802 | 0.774 | 0.739 | 0.773 | 0.725 | 0.746 | 0.056 |
| M7 DINOv2-B (frozen) | 0.796 | 0.776 | **0.759** | **0.790** | 0.752 | **0.767** | **0.029** |
| M8 ViT-B IN21k (frozen) | 0.782 | 0.751 | 0.701 | 0.754 | 0.726 | 0.727 | 0.055 |
| M9 DINO-B IN1k (frozen) | 0.774 | 0.739 | 0.687 | 0.721 | 0.707 | 0.705 | 0.069 |
| M10 DeiT-B IN1k (frozen) | 0.776 | 0.749 | 0.680 | 0.733 | 0.704 | 0.706 | 0.070 |
| M11 ViT-B IN21k (LoRA) | 0.793 | 0.762 | 0.721 | 0.767 | 0.747 | 0.745 | 0.048 |

## Repository layout

| Path | Contents |
|---|---|
| `weedseg/` | datasets, models, losses, training and full-resolution evaluation |
| `configs/` | one YAML per experiment (`configs/matrix/` holds the full matrix) |
| `splits/` | versioned splits, as lists of file names |
| `scripts/` | evaluation, tables and figures; `scripts/slurm/` has the cluster jobs |
| `results/` | per-run configs and metrics (numbers only, no images or weights) |
| `paper/` | LaTeX sources, tables and figures |

Code comments and `data/README.md` are in Spanish.

## Environment

```bash
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
# MambaVision (M5) additionally:
uv pip install --python .venv/bin/python --no-deps -r requirements-m5.txt
```

`requirements.txt` pins PyTorch 2.8.0 + CUDA 12.8 (tested on RTX 4060 and A30). DINOv3 weights require accepting
their license on Hugging Face.

## Data

Paths are set with `DATA_ROOT` (default `~/datasets`) and `OUT_ROOT` (default `~/weedseg_runs`).

| Dataset | License | Where |
|---|---|---|
| CropAndWeed (WACV 2023) | non-commercial, from its authors | `data/README.md`; not redistributed here |
| WE3DS (Sensors 2023) | CC BY 4.0 | Zenodo 10.5281/zenodo.7457983 → `$DATA_ROOT/we3ds` |
| ACRE (2023) | CC BY 4.0 | Zenodo 10.5281/zenodo.8102217 → `$DATA_ROOT/acre` |
| WeedsGalore (WACV 2025) | CC BY 4.0 | doidata.gfz.de/weedsgalore_e_celikkan_2024 → `$DATA_ROOT/weedsgalore/weedsgalore-dataset` |

The CropAndWeed maize splits used in the paper are versioned in `splits/cropandweed_maize/` (`random`, `session`,
`set_exp2app`, `lighting_sunny2diffuse`, `lighting_diffuse2sunny`). The label mapping to the T2/T3 treatments is in
`weedseg/datasets/labels.py` and, for the external datasets, in `weedseg/datasets/external.py`.

## Reproducing the experiments

Every run is one YAML in `configs/matrix/` (three seeds each):

| Prefix | Experiment |
|---|---|
| `m1`–`m6` | backbones (SegFormer-B2, DeepLabV3+, DINOv3 frozen, DINOv3 LoRA, MambaVision-T, SegFormer-B5) × 5 splits |
| `m7`–`m11` | ViT-B pretraining controls (DINOv2, ViT-B IN21k, DINO IN1k, DeiT-B IN1k, ViT-B IN21k + LoRA), T3 × 5 splits |
| `l1`–`l7` | text-description prototypes and controls (Supplementary) |
| `a_*` | text prototypes with 2 % / 10 % of the labels (Supplementary) |
| `b1`–`b4` | skeleton-recall weight and high-resolution branch (Supplementary) |
| `t_*` | fine-tuning on k labeled WE3DS / WeedsGalore images |

```bash
python -m weedseg.train --config configs/matrix/m3_dinov3b_frozen_t3_session.yaml          # all seeds
python -m weedseg.train --config configs/matrix/m3_dinov3b_frozen_t3_session.yaml --seed 1
python scripts/eval_external.py --dataset we3ds --root $DATA_ROOT/we3ds --split test --scales 1 \
    --runs $OUT_ROOT/results/m3_dinov3b_frozen_t3_random_s*
```

SLURM scripts for the TAMU HPRC Launch cluster are in `scripts/slurm/` (`submit_matrix.sh`, `train_launch.sbatch`,
`eval_external.sbatch`, `eval_perimage.sbatch`).

## Results, tables and figures

Per-run metrics (`metrics.json`, `ext_*.json`, `per_image_test.json`; numbers only, no images or weights) are in
`results/phase1`, `results/phase1b` and `results/phase1c`. Tables and figures of the paper are regenerated with

```bash
python -m scripts.phase1_report     # in-dataset benchmark
python -m scripts.phase1b_report    # transfer, text prototypes, skeleton recall
python -m scripts.phase1c_report    # bootstrap intervals, few-label adaptation
python -m scripts.review_tables     # supplementary tables (coverage thresholds, resolution)
python -m scripts.agri_report --tex paper/tables/tab_agri.tex   # agronomic error areas
```

and the manuscript sources are in `paper/cea/` (`main.tex`, `supplement.tex`).

## License

Code: MIT (see `LICENSE`). The datasets keep their own licenses (table above); no images or masks are
redistributed here.

## Citation

```bibtex
@unpublished{flores2026randomsplits,
  author  = {Flores, Gerardo and Rodr{\'i}guez-Mata, Abraham},
  title   = {Beyond random splits: how far frozen foundation backbones generalize in maize--weed segmentation},
  note    = {Manuscript},
  year    = {2026}
}
```
