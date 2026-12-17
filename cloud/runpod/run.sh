#!/usr/bin/env bash
# Convert data, compute norm stats and train one of the three models on a RunPod pod, from the pi0.5 base.
#   MODEL=sim|real|simreal STEPS=8000 bash /workspace/talos/cloud/runpod/run.sh      (run inside tmux)
# Expects episodes uploaded to /workspace/raw/: v5_place, v5_place_val (sim), real_v5, real_v5_val (real).
# Writes checkpoints + metrics.jsonl to /workspace/data/checkpoints/pi05_so101_sim_lora/<model>/.
set -euo pipefail
MODEL=${MODEL:?set MODEL=sim, real or simreal}
STEPS=${STEPS:-8000}
mkdir -p /workspace/logs
# The whole run, including conversion, goes to the file cloud/runpod/finish.sh watches.
exec > >(tee -a "/workspace/logs/train_${MODEL}.log") 2>&1
echo "$(date -u) run start MODEL=$MODEL STEPS=$STEPS"
export HF_LEROBOT_HOME=/root/lerobot OPENPI_DATA_HOME=/workspace/cache PYTHONPATH=/workspace/talos/cloud
PY=/workspace/openpi/.venv/bin/python
cd /workspace/openpi
prep() { $PY /workspace/talos/cloud/prep_data.py "$@"; }
SHARDS=16  # = so101_policy.SIM_SHARDS; converted in parallel onto the local disk (the /workspace network volume
# writes only a few small files per second)
case "$MODEL" in
  sim)     DATASETS="v5_place_val:v5sim_val"; SIM=1; TRAIN=v5simsh; VAL=v5sim_val ;;
  real)    DATASETS="real_v5:v5real real_v5_val:v5real_val"; SIM=0; TRAIN=v5real; VAL=v5real_val ;;
  simreal) DATASETS="real_v5:v5real real_v5_val:v5real_val"; SIM=1; TRAIN=v5mix; VAL=v5real_val ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
pids=()
if [ "$SIM" = 1 ] && [ ! -f /root/lerobot/sim_shards.done ]; then
  (prep convert --raw /workspace/raw/v5_place --dataset v5sim --shards $SHARDS && touch /root/lerobot/sim_shards.done) &
  pids+=($!)
fi
for pair in $DATASETS; do
  raw=${pair%%:*}; ds=${pair##*:}
  prep convert --raw /workspace/raw/$raw --dataset $ds &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
[ "$SIM" = 0 ] || [ -f /root/lerobot/sim_shards.done ] || { echo "sim conversion failed"; exit 1; }
prep norm-stats --exp-name "$MODEL" --dataset "$TRAIN" --root /workspace/data
$PY /workspace/talos/cloud/train_val.py --exp-name "$MODEL" --dataset "$TRAIN" --val-dataset "$VAL" \
  --steps "$STEPS" --root /workspace/data --openpi /workspace/openpi --num-workers ${WORKERS:-8}
echo "TRAINING DONE: $MODEL $STEPS steps"
