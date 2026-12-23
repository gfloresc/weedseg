#!/bin/bash
# Compila mamba-ssm (kernels de M5) en Launch: la rueda oficial precompilada exige GLIBC >= 2.32 y Launch (RHEL 8)
# tiene 2.28. Se compila contra el torch del venv y el CUDA 12.8 del clúster; luego se instala el resto de
# requirements-m5.txt sin dependencias. Los nodos de cómputo no tienen internet: antes, en el nodo de login,
#   uv pip install --python .venv/bin/python setuptools wheel packaging ninja mambavision==1.2.0 einops==0.8.2 --no-deps
#   curl -sSLo $SCRATCH/src/mamba_ssm-2.3.2.post1.tar.gz <URL del sdist en PyPI>   (sha256 104cc47e...d028)
# Uso: sbatch scripts/slurm/build_mamba.sbatch
#SBATCH --job-name=build_mamba
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=168165320171

set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
module purge
module load GCC/13.3.0 CUDA/12.8.0
export PATH="$PWD/.venv/bin:$PATH"  # ninja de pip (el módulo Ninja exige otro GCCcore)
UV=${UV:-$SCRATCH/.uvtool/bin/uv}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/.uv_cache} UV_HTTP_TIMEOUT=300
export MAMBA_FORCE_BUILD=TRUE MAX_JOBS=$SLURM_CPUS_PER_TASK CUDA_HOME=${CUDA_HOME:-$EBROOTCUDA}

echo "[$(date +%T)] gcc $(gcc -dumpversion), nvcc $(nvcc --version | tail -1)"
SDIST=${SDIST:-$SCRATCH/src/mamba_ssm-2.3.2.post1.tar.gz}
$UV pip install --offline --python .venv/bin/python --no-deps --no-build-isolation --reinstall-package mamba-ssm "$SDIST"
.venv/bin/python -c "import torch, selective_scan_cuda, mamba_ssm; print('MAMBA_BUILD_OK', mamba_ssm.__version__)"
