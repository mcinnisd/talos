#!/usr/bin/env bash
# One-shot sim setup: clone SO-ARM100 beside talos, create .venv, run smoke tests.
#
#   bash scripts/setup_sim.sh
#
# SO101_REF pins the SO-ARM100 commit the smoke tests were verified against.
# Override with SO101_REF=main to track upstream.
set -euo pipefail

TALOS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM_REPO="${SO_ARM100_PATH:-$TALOS/../SO-ARM100}"
SO101_REF="${SO101_REF:-5f6d2b876a53a4872e405b991dd925556c9e38a4}"
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$(command -v python3.12 || command -v python3)"
fi

if [ ! -d "$ARM_REPO/.git" ]; then
  git clone https://github.com/TheRobotStudio/SO-ARM100.git "$ARM_REPO"
fi
git -C "$ARM_REPO" fetch --quiet origin "$SO101_REF" || true
git -C "$ARM_REPO" checkout --quiet "$SO101_REF"

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
if [ ! -d "$TALOS/.venv" ]; then
  "$PYTHON" -m venv "$TALOS/.venv"
fi
"$TALOS/.venv/bin/pip" install --quiet --upgrade pip
"$TALOS/.venv/bin/pip" install --quiet -r "$TALOS/requirements.txt"

SO101_DIR="$(cd "$ARM_REPO/Simulation/SO101" && pwd)"
(cd "$TALOS" && SO101_DIR="$SO101_DIR" .venv/bin/pytest -q tests)

cat <<EOF

Sim ready. Add to your shell:

  source $TALOS/.venv/bin/activate
  export SO101_DIR="$SO101_DIR"
  export SO101_URDF="\$SO101_DIR/so101_new_calib_camera.urdf"

Open the viewer (wrist-camera arm):  mjpython -m sim.view   (macOS)
                                     python -m sim.view     (Linux / Windows)
EOF
