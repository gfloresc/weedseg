#!/bin/bash
# Envía la matriz de la fase 1 a Launch: un arreglo de 3 semillas por config de configs/matrix/ que coincida con
# el patrón (por omisión todas, T3 primero). Omite las corridas que ya tienen metrics.json o están en la cola.
#   scripts/slurm/submit_matrix.sh            # todo
#   scripts/slurm/submit_matrix.sh '*_t3_*'   # solo T3
#   EXCLUDE=lg08 scripts/slurm/submit_matrix.sh   # evitar nodos con GPU dañada (se pasa a sbatch --exclude)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT_ROOT=${OUT_ROOT:-${SCRATCH_DIR:-/scratch/user/$USER}/weedseg_runs}
pat=${1:-*}
queued=$(squeue -u "$USER" -h -r -o "%j_s%K")
for t in t3 t2; do
  for f in configs/matrix/$pat.yaml; do
    [[ $f == *_${t}_* ]] || continue
    name=$(basename "$f" .yaml)
    todo=$(for s in 0 1 2; do
      [ -f "$OUT_ROOT/results/${name}_s$s/metrics.json" ] || grep -qx "${name}_s$s" <<< "$queued" || echo $s
    done | paste -sd,)
    [ -n "$todo" ] || { echo "completa o en cola: $name"; continue; }
    sbatch --parsable ${EXCLUDE:+--exclude=$EXCLUDE} --job-name="$name" --array="$todo" --export=ALL,CFG="matrix/$name" scripts/slurm/train_launch.sbatch \
      | sed "s|^|$name seeds=$todo job=|"
  done
done
