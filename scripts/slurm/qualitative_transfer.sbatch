#!/bin/bash
# Figura cualitativa de transferencia (WE3DS, WeedsGalore).  Uso: sbatch --exclude=lg08 scripts/slurm/qualitative_transfer.sbatch
#SBATCH --job-name=qual_transfer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=168165320171
set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache} HF_HUB_OFFLINE=1 OUT_ROOT=${OUT_ROOT:-$SCRATCH/weedseg_runs} DATA_ROOT=${DATA_ROOT:-$SCRATCH/datasets}
.venv/bin/python -W ignore -m scripts.qualitative_transfer --out "$SCRATCH/fig_qualitative_transfer.pdf"
