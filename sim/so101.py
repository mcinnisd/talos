"""Locate the SO-101 model files from TheRobotStudio/SO-ARM100.

Models are never vendored in talos. Resolution order:

1. SO101_URDF (existing convention from week 01) -> its parent folder
2. SO101_DIR, pointing at SO-ARM100/Simulation/SO101
3. ../SO-ARM100 or ./SO-ARM100 relative to the talos repo root
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBDIR = Path("Simulation/SO101")

URDF_NAME = "so101_new_calib.urdf"
MJCF_NAME = "so101_new_calib.xml"
SCENE_NAME = "scene.xml"

# Wrist-camera variant: models the Hex-Nut 32x32 UVC wrist mount
# (SO-ARM100/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module).
# Adds ~35 g at the wrist, so use these once the camera is on the real arm.
CAMERA_URDF_NAME = "so101_new_calib_camera.urdf"
CAMERA_MJCF_NAME = "so101_new_calib_camera.xml"
CAMERA_FRAME = "wrist_camera_link"
CAMERA_BODY = "wrist_camera"

# End-effector: URDF frame and the matching MJCF site.
EE_FRAME = "gripper_frame_link"
EE_SITE = "gripperframe"

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def model_dir() -> Path:
    if env := os.environ.get("SO101_URDF"):
        return Path(env).expanduser().resolve().parent
    if env := os.environ.get("SO101_DIR"):
        return Path(env).expanduser().resolve()
    for root in (REPO_ROOT.parent / "SO-ARM100", REPO_ROOT / "SO-ARM100"):
        if (root / SUBDIR / URDF_NAME).is_file():
            return root / SUBDIR
    raise FileNotFoundError(
        "SO-101 models not found. Run scripts/setup_sim.sh, or clone "
        "https://github.com/TheRobotStudio/SO-ARM100 beside talos and set "
        "SO101_DIR to SO-ARM100/Simulation/SO101."
    )


def urdf_path() -> Path:
    if env := os.environ.get("SO101_URDF"):
        return Path(env).expanduser().resolve()
    return model_dir() / URDF_NAME


def scene_path() -> Path:
    return model_dir() / SCENE_NAME


def camera_urdf_path() -> Path:
    return model_dir() / CAMERA_URDF_NAME


def camera_mjcf_path() -> Path:
    return model_dir() / CAMERA_MJCF_NAME
