#!/usr/bin/env bash
# Piloto M2 (aleatorio vs sesión, T3) + métrica por planta para las corridas de M1.
# Espera a que la GPU esté libre de otros procesos (go2-push) durante 3 minutos.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=${OUT_ROOT:-$HOME/weedseg_runs}/logs
free=0
while [ $free -lt 6 ]; do
  if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q go2-push; then free=0; else free=$((free+1)); fi
  sleep 30
done
echo "[$(date +%T)] GPU libre"
for cfg in m2_deeplabv3plus_t3_dev500 m2_deeplabv3plus_t3_session_dev500; do
  echo "[$(date +%T)] START $cfg"
  .venv/bin/python -m weedseg.train --config configs/$cfg.yaml --seed 0 >> "$LOG/${cfg}_s0.log" 2>&1
  echo "[$(date +%T)] END $cfg exit $?"
done
echo "[$(date +%T)] START objetos M1"
.venv/bin/python -m scripts.add_object_metrics $(cd ~/weedseg_runs/results && ls -d m1_* | tr '\n' ' ') >> "$LOG/m1_objects.log" 2>&1
echo "[$(date +%T)] END objetos M1 exit $?"
