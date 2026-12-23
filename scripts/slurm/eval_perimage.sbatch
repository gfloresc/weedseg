#!/bin/bash
# Confusión por imagen para intervalos bootstrap.  sbatch --exclude=lg08 --export=ALL,RUNS='m3_*_t3_*_s?' scripts/slurm/eval_perimage.sbatch
#SBATCH --job-name=perimage
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=168165320171
set -euo pipefail
: "${RUNS:?}"
cd "${REPO:-$SLURM_SUBMIT_DIR}"
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/user/$USER}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache} HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
.venv/bin/python -W ignore scripts/eval_perimage.py --runs ${OUT_ROOT:-$SCRATCH_DIR/weedseg_runs}/results/$RUNS
