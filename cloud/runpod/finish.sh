#!/bin/bash
# Stop this pod (GPU billing stops; the /workspace volume with checkpoints stays) when training ends, or when its log
# has not grown for 40 minutes (a hung or dead run must not idle the GPU overnight).
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
runpodctl config --apiKey "$RUNPOD_API_KEY" > /dev/null 2>&1
LOG=$(ls -t /workspace/logs/run_*.log | head -1)
sleep 600
while tmux has-session -t train 2>/dev/null; do
  age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  if [ "$age" -gt 2400 ]; then echo "$(date -u) $LOG silent for ${age}s: stopping" >> /workspace/logs/finish.log; break; fi
  sleep 120
done
echo "$(date -u) stopping pod (train session ended or stalled)" >> /workspace/logs/finish.log
sync; sleep 30
runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/logs/finish.log 2>&1
