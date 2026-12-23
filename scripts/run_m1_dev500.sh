#!/usr/bin/env bash
# M1 en el subconjunto de desarrollo: semilla 0 de T3 y T2 primero, luego semillas 1 y 2.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=${OUT_ROOT:-$HOME/weedseg_runs}/logs
mkdir -p "$LOG"
for job in "t3 0" "t2 0" "t3 1" "t3 2" "t2 1" "t2 2"; do
  set -- $job
  echo "[$(date +%T)] START m1 $1 seed $2"
  .venv/bin/python -m weedseg.train --config configs/m1_segformer_$1_dev500.yaml --seed $2 >> "$LOG/m1_$1_s$2.log" 2>&1
  echo "[$(date +%T)] END m1 $1 seed $2 exit $?"
done
