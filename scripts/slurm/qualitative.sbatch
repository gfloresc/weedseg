#!/bin/bash
# Figura cualitativa del paper con los best.pt de la matriz.  Uso: sbatch --exclude=lg08 scripts/slurm/qualitative.sbatch
#SBATCH --job-name=qualitative
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=168165320171
set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache} HF_HUB_OFFLINE=1 OUT_ROOT=${OUT_ROOT:-$SCRATCH/weedseg_runs}
.venv/bin/python -W ignore -m scripts.qualitative_figure --per-split 2 --out "$SCRATCH/fig_qualitative.pdf"
