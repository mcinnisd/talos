#!/usr/bin/env python3
"""Load SO-ARM 101 and print gripper_frame_link.

The URDF is not vendored in talos. Clone TheRobotStudio/SO-ARM100 and point
SO101_URDF at Simulation/SO101/so101_new_calib_camera.urdf (the arm we build;
gripper FK is identical to so101_new_calib.urdf):

    git clone https://github.com/TheRobotStudio/SO-ARM100.git
    export SO101_URDF="$PWD/SO-ARM100/Simulation/SO101/so101_new_calib_camera.urdf"

https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

FRAME_NAME = "gripper_frame_link"


def resolve_urdf() -> Path:
    env = os.environ.get("SO101_URDF")
    if env:
        return Path(env).expanduser()
    return Path("SO-ARM100/Simulation/SO101/so101_new_calib_camera.urdf")


def main() -> int:
    urdf = resolve_urdf()
    if not urdf.is_file():
        print(
            "Missing so101_new_calib_camera.urdf.\n"
            "Clone https://github.com/TheRobotStudio/SO-ARM100 and set SO101_URDF\n"
            "to Simulation/SO101/so101_new_calib_camera.urdf. Do not copy it into talos.\n"
            f"Looked for: {urdf}",
            file=sys.stderr,
        )
        return 1

    try:
        import pinocchio as pin
    except ImportError:
        print(
            "Pinocchio is not installed. pip install -r requirements.txt\n"
            "The PyPI package is `pin` (import pinocchio).",
            file=sys.stderr,
        )
        return 1

    model = pin.buildModelFromUrdf(str(urdf))
    if not model.existFrame(FRAME_NAME):
        print(f"{FRAME_NAME} is not a frame in {urdf}", file=sys.stderr)
        return 1

    data = model.createData()
    # TODO: replace this neutral vector with the joint configurations you are
    # checking. On so101_new_calib, q = 0 is mid-range, not a verified pose.
    # Compare data.oMf[frame_id] to an SE(3) you computed for each q.
    q = pin.neutral(model)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    frame_id = model.getFrameId(FRAME_NAME)
    print(FRAME_NAME)
    print(data.oMf[frame_id])
    print("TODO: verify FK at known joint configurations (neutral is not the check).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
