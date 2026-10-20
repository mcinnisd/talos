#!/usr/bin/env bash
# Convert data, compute norm stats and train one of the three models on a RunPod pod, from the pi0.5 base.
#   MODEL=sim|real|simreal STEPS=8000 bash /workspace/talos/cloud/runpod/run.sh      (run inside tmux)
# Expects episodes uploaded to /workspace/raw/: v5_place, v5_place_val (sim), real_v5, real_v5_val (real).
# Writes checkpoints + metrics.jsonl to /workspace/data/checkpoints/pi05_so101_sim_lora/<model>/.
set -euo pipefail
MODEL=${MODEL:?set MODEL=sim, real or simreal}
STEPS=${STEPS:-8000}
export HF_LEROBOT_HOME=/workspace/data/lerobot OPENPI_DATA_HOME=/workspace/cache PYTHONPATH=/workspace/talos/cloud
PY=/workspace/openpi/.venv/bin/python
cd /workspace/openpi
prep() { $PY /workspace/talos/cloud/prep_data.py "$@"; }
case "$MODEL" in
  sim)     DATASETS="v5_place:v5sim v5_place_val:v5sim_val"; TRAIN=v5sim; VAL=v5sim_val ;;
  real)    DATASETS="real_v5:v5real real_v5_val:v5real_val"; TRAIN=v5real; VAL=v5real_val ;;
  simreal) DATASETS="v5_place:v5sim real_v5:v5real real_v5_val:v5real_val"; TRAIN=v5mix; VAL=v5real_val ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
for pair in $DATASETS; do
  raw=${pair%%:*}; ds=${pair##*:}
  prep convert --raw /workspace/raw/$raw --dataset $ds
done
prep norm-stats --exp-name "$MODEL" --dataset "$TRAIN" --root /workspace/data
$PY /workspace/talos/cloud/train_val.py --exp-name "$MODEL" --dataset "$TRAIN" --val-dataset "$VAL" \
  --steps "$STEPS" --root /workspace/data --openpi /workspace/openpi --num-workers 8 \
  2>&1 | tee -a /workspace/logs/train_$MODEL.log
echo "TRAINING DONE: $MODEL $STEPS steps"
