# Training the three models on RunPod

Three pods, one model each (SIM, SIM+REAL, REAL), all from the π₀.₅ base with the same settings (experiment plan,
decisions 2026-10-13). Each pod: 1× L40S 48 GB, RunPod PyTorch template, 150 GB volume at `/workspace`.

## Before launch
1. A RunPod account with about $35 of credit (three runs at ~$9 each, plus setup and storage).
2. Settings → SSH Public Keys: add the SSH public key you will use to log in.
3. Settings → API Keys: create a key and export it as `RUNPOD_API_KEY`. `cloud/runpod/finish.sh` uses it to
   stop the pod when the `train` tmux session ends, or when `/workspace/logs/train_<model>.log` has been
   silent for 40 minutes. Do not commit the key.

## Data, prepared on the Mac
- SIM: `sim_runs/v5_place` (950) + `sim_runs/v5_place_val` (50), from `sim/record.py` (seed 5, 2026-10-19).
- REAL: on the Pi, `scripts/convert_real.py` turns `~/datasets/real_v5_*` into npz episodes in sim units (10 Hz,
  undistorted centre crop, joint offsets, fitted gripper map; excluded episodes skipped). `scripts/split_val.py
  real_v5 --every 20` holds out ~5 for validation loss.

## On each pod
```
rsync -az cloud/ root@<pod>:/workspace/talos/cloud/          # from the talos repo on the Mac
rsync -az sim_runs/v5_place sim_runs/v5_place_val root@<pod>:/workspace/raw/   # SIM and SIM+REAL pods
rsync -az ~/datasets/real_v5 ~/datasets/real_v5_val root@<pod>:/workspace/raw/  # REAL and SIM+REAL pods
ssh root@<pod> 'bash /workspace/talos/cloud/runpod/setup.sh'
ssh root@<pod> 'tmux new -d -s train "MODEL=sim STEPS=8000 bash /workspace/talos/cloud/runpod/run.sh"'
```
`MODEL=real` and `MODEL=simreal` on the other two. Progress: `/workspace/logs/train_<model>.log`; the loss curve
(train every 50 steps, validation every 500) is `/workspace/data/checkpoints/pi05_so101_sim_lora/<model>/metrics.jsonl`.
Checkpoints every 1000 steps. When it prints `TRAINING DONE`, copy the checkpoints off and stop the pod.

## Smoke test first
`STEPS=40` with `--val-interval 10` on one pod (minutes, cents) before the full runs.
