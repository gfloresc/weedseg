#!/bin/bash
# Transferencia entre datasets: evalúa best.pt de CropAndWeed en un dataset externo. Una tarea por patrón de corridas.
#   export SCALES="1 2 3 4"   # --export no admite espacios: exportar antes
#   sbatch --exclude=lg08 --export=ALL,DS=weedsgalore,SPLIT=test,RUNS='m1_*_t3_random_s*' \
#     scripts/slurm/eval_external.sbatch
#SBATCH --job-name=ext_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=168165320171
set -euo pipefail
: "${DS:?}" "${RUNS:?}"
cd "${REPO:-$SLURM_SUBMIT_DIR}"
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/user/$USER}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache} HF_HUB_OFFLINE=1
RES=${OUT_ROOT:-$SCRATCH_DIR/weedseg_runs}/results
case $DS in
  weedsgalore) ROOT=$SCRATCH_DIR/datasets/weedsgalore/weedsgalore-dataset ;;
  we3ds) ROOT=$SCRATCH_DIR/datasets/we3ds ;;
  acre) ROOT=$SCRATCH_DIR/datasets/acre ;;
esac
echo "[$(date +%T)] $DS/${SPLIT:-test} escalas ${SCALES:-1} corridas $RUNS en $(hostname)"
# shellcheck disable=SC2086
.venv/bin/python -W ignore scripts/eval_external.py --dataset "$DS" --root "$ROOT" --split "${SPLIT:-test}" \
  --scales ${SCALES:-1} --runs $RES/$RUNS
