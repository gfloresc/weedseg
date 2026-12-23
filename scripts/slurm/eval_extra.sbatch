#!/bin/bash
# Reanálisis de revisión (métrica por planta v2 / resolución sintética) sobre checkpoints entrenados.
#   sbatch --exclude=lg08 --export=ALL,RUNS='m1_*_t3_*_s?',OPTS=--objects scripts/slurm/eval_extra.sbatch
#SBATCH --job-name=extra
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=168165320171
set -euo pipefail
: "${RUNS:?}" "${OPTS:?}"
cd "${REPO:-$SLURM_SUBMIT_DIR}"
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/user/$USER}
export DATA_ROOT=${DATA_ROOT:-$SCRATCH_DIR/datasets}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache} HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
.venv/bin/python -W ignore scripts/eval_extra.py $OPTS --runs ${OUT_ROOT:-$SCRATCH_DIR/weedseg_runs}/results/$RUNS
