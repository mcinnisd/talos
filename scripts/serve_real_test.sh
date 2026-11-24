#!/usr/bin/env bash
# Start the four policy servers for the scored real-arm comparison (Modal, one L4 each, ~$0.80/h each) and print the
# runner command for the Pi. Run on the Mac from the talos repo:
#
#   bash scripts/serve_real_test.sh            # 180 minutes; MINUTES=120 bash scripts/serve_real_test.sh for less
#
# Ctrl+C stops all four (check with `modal app list` afterwards; stop a leftover with `modal app stop -y <its ap-... id>`).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MINUTES=${MINUTES:-180}  # at most 230: cloud/train_modal.py serve times out at 4 h
MODAL=${MODAL:-.venv/bin/modal}
LOGS=$(mktemp -d)
# label : exp name : dataset key (picks the norm stats) : step
MODELS=("SIM:v5_sim:v5simsh:8000" "SIMREAL:v5_simreal:v5mix:8000" "REAL:v5_real:v5real:8000" "REAL2K:v5_real:v5real:2000")
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for m in "${MODELS[@]}"; do
  IFS=: read -r label exp ds step <<<"$m"
  "$MODAL" run cloud/train_modal.py::serve --exp-name "$exp" --dataset "$ds" --step "$step" --minutes "$MINUTES" \
    >"$LOGS/$label.log" 2>&1 &
  pids+=($!)
done
echo "starting ${#MODELS[@]} servers (logs in $LOGS); waiting for their URLs..."
urls=() labels=()
for i in "${!MODELS[@]}"; do
  m=${MODELS[$i]}; label=${m%%:*}; url=""
  for _ in $(seq 1 180); do  # up to 15 minutes: a cold start downloads the checkpoint
    url=$(grep -m1 -o 'wss://[^ ]*' "$LOGS/$label.log" 2>/dev/null || true)
    [ -n "$url" ] && break
    kill -0 "${pids[$i]}" 2>/dev/null || break  # its modal run exited
    sleep 5
  done
  if [ -z "${url:-}" ]; then echo "!! $label did not come up: see $LOGS/$label.log"; tail -5 "$LOGS/$label.log"; exit 1; fi
  echo "  $label  $url"
  urls+=("$url"); labels+=("$label"); url=""
done
IFS=,; joined="${labels[*]}"; unset IFS
echo
echo "On the Pi (ssh talos@talos.local):"
echo "  ~/lerobot-venv/bin/python ~/talos/robot/run_policy.py ${urls[*]} --labels $joined --layouts 1-20"
echo
echo "Servers stay up $MINUTES minutes. Ctrl+C here when the test is done."
wait
