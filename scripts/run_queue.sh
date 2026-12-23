#!/usr/bin/env bash
# Cola genérica: espera a que la GPU lleve FREE_MIN minutos sin procesos de go2-push y corre cada config
# (todas sus semillas). Uso: nohup scripts/run_queue.sh cfg1 cfg2 ... > log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=${OUT_ROOT:-$HOME/weedseg_runs}/logs
FREE_MIN=${FREE_MIN:-10}
free=0
while [ $free -lt $((FREE_MIN * 2)) ]; do
  if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q go2-push; then free=0; else free=$((free+1)); fi
  sleep 30
done
echo "[$(date +%T)] GPU libre ($FREE_MIN min sin go2-push)"
for cfg in "$@"; do
  echo "[$(date +%T)] START $cfg"
  .venv/bin/python -m weedseg.train --config configs/$cfg.yaml >> "$LOG/$cfg.log" 2>&1
  echo "[$(date +%T)] END $cfg exit $?"
done
echo "[$(date +%T)] COLA TERMINADA"
