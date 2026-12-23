#!/usr/bin/env bash
# M2 T3 aleatorio, semillas 1 y 2 (¿el colapso de NLW de la semilla 0 se repite?) + métrica por planta.
# Espera a que la GPU esté libre de go2-push durante 3 minutos.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=${OUT_ROOT:-$HOME/weedseg_runs}/logs
RES=${OUT_ROOT:-$HOME/weedseg_runs}/results
free=0
while [ $free -lt 6 ]; do
  if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q go2-push; then free=0; else free=$((free+1)); fi
  sleep 30
done
echo "[$(date +%T)] GPU libre"
for s in 1 2; do
  echo "[$(date +%T)] START m2 t3 random seed $s"
  .venv/bin/python -m weedseg.train --config configs/m2_deeplabv3plus_t3_dev500.yaml --seed $s >> "$LOG/m2_deeplabv3plus_t3_dev500_s$s.log" 2>&1
  echo "[$(date +%T)] END m2 t3 random seed $s exit $?"
done
echo "[$(date +%T)] START objetos"
runs=$(cd "$RES" && for d in m1_* m2_*; do [ -f "$d/metrics.json" ] && echo "$d"; done)
.venv/bin/python -m scripts.add_object_metrics $runs >> "$LOG/objects.log" 2>&1
echo "[$(date +%T)] END objetos exit $?"
