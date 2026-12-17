#!/usr/bin/env bash
# One-time setup on a fresh RunPod pod (RunPod PyTorch template, 1x L40S, volume mounted at /workspace).
# Installs openpi at the same commit as the Modal image, in /workspace so it survives pod restarts.
#   bash /workspace/talos/cloud/runpod/setup.sh
set -euo pipefail
OPENPI_COMMIT=215abfb   # keep in sync with cloud/train_modal.py
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git git-lfs ffmpeg build-essential rsync tmux > /dev/null
command -v uv > /dev/null || pip install -q uv
cd /workspace
if [ ! -d openpi ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/Physical-Intelligence/openpi.git
  (cd openpi && git checkout -q "$OPENPI_COMMIT" && git submodule update --init --recursive -q)
fi
cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync -q
GIT_LFS_SKIP_SMUDGE=1 uv pip install -q -e .
mkdir -p /workspace/data/lerobot /workspace/cache /workspace/raw /workspace/logs
echo "openpi ready: $(git rev-parse --short HEAD), $(.venv/bin/python -c 'import jax; print(jax.devices())')"
