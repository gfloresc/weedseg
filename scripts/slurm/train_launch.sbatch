#!/bin/bash
# Entrenamiento en Launch (TAMU HPRC), una semilla por tarea del arreglo.
#   sbatch --export=ALL,CFG=m1_segformer_t3 scripts/slurm/train_launch.sbatch          # semillas 0-2
#   sbatch --array=0 --export=ALL,CFG=m1_segformer_t3 scripts/slurm/train_launch.sbatch # solo semilla 0
#   OPTS sobrescribe claves del YAML (se pasa a --opts). Con varios valores, exportarla antes (--export no admite
#   espacios): export OPTS="train.iters=500 run_name=prueba"; sbatch --export=ALL,CFG=... ...; unset OPTS
# Si el trabajo llega al límite de tiempo se reencola solo y la corrida reanuda desde ckpt/last.pt.
#
# Verificado en Launch (oct 2026): cuenta 168165320171, scratch /scratch/user/$USER, nodos lg01-lg10 con 2 A30.
#SBATCH --job-name=weedseg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --account=168165320171

set -euo pipefail
: "${CFG:?definir CFG=<config sin .yaml>}"
SEED=${SEED:-$SLURM_ARRAY_TASK_ID}

# El venv usa un Python 3.11.18 instalado por uv (independiente de los módulos) y las ruedas de PyTorch traen
# CUDA 12.8; solo se necesita el driver del nodo.
module purge

REPO=${REPO:-$SLURM_SUBMIT_DIR}
SCRATCH_DIR=${SCRATCH_DIR:-/scratch/user/$USER}
export DATA_ROOT=${DATA_ROOT:-$SCRATCH_DIR/datasets}
export OUT_ROOT=${OUT_ROOT:-$SCRATCH_DIR/weedseg_runs}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache}      # pesos descargados antes con scripts/slurm/prefetch.sh
export HF_HUB_OFFLINE=1                               # los nodos de cómputo pueden no tener internet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"
mkdir -p logs "$OUT_ROOT/logs"

requeue() { echo "[$(date +%T)] límite de tiempo cerca: reencolando"; scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap requeue USR1

echo "[$(date +%T)] $CFG seed $SEED en $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
# Falla rápido y con mensaje claro si la GPU asignada no responde (oct 2026: lg08 tenía una A30 inutilizable).
.venv/bin/python -c "import torch; torch.zeros(1, device='cuda')" \
  || { echo "GPU no disponible en $(hostname): reenviar con EXCLUDE=$(hostname)"; exit 1; }
.venv/bin/python -m weedseg.train --config "configs/$CFG.yaml" --seed "$SEED" ${OPTS:+--opts $OPTS} &
wait $!
