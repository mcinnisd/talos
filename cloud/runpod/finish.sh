#!/bin/bash
# Stop this pod (GPU billing stops; the /workspace volume with checkpoints stays) when the train
# tmux session ends, or when the log run.sh writes has not grown for 40 minutes.
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
runpodctl config --apiKey "$RUNPOD_API_KEY" > /dev/null 2>&1

# run.sh appends to /workspace/logs/train_$MODEL.log from its first line. Wait until that file
# is fresh. An older train_*.log, or a leftover run_*.log, must not look stalled and stop a live pod.
mkdir -p /workspace/logs
fresh_log() {
  local f="$1" age
  [ -f "$f" ] || return 1
  age=$(( $(date +%s) - $(stat -c %Y "$f") ))
  [ "$age" -le 600 ]
}
LOG=""
for _ in $(seq 1 45); do
  if [ -n "${MODEL:-}" ]; then
    if fresh_log "/workspace/logs/train_${MODEL}.log"; then
      LOG="/workspace/logs/train_${MODEL}.log"
      break
    fi
  else
    LOG=$(find /workspace/logs -maxdepth 1 -name 'train_*.log' -mmin -10 -printf '%T@ %p\n' 2>/dev/null \
      | sort -nr | head -1 | awk '{print $2}')
    [ -n "$LOG" ] && break
  fi
  sleep 20
done
if [ -z "$LOG" ]; then
  echo "$(date -u) no fresh /workspace/logs/train_*.log; stopping" >> /workspace/logs/finish.log
else
  while tmux has-session -t train 2>/dev/null; do
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ "$age" -gt 2400 ]; then echo "$(date -u) $LOG silent for ${age}s: stopping" >> /workspace/logs/finish.log; break; fi
    sleep 120
  done
  echo "$(date -u) stopping pod (train session ended or stalled)" >> /workspace/logs/finish.log
fi
sync; sleep 30
runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/logs/finish.log 2>&1
