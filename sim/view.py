"""Open the SO-101 scene in a passive viewer so your own code can drive it.

    python -m sim.view              # Linux / Windows
    mjpython -m sim.view            # macOS (passive viewer needs mjpython)
    mjpython -m sim.view --camera   # wrist-camera variant

For just looking at the model, the standalone viewer is simpler and uses
plain python on every OS:

    python -m mujoco.viewer --mjcf="$SO101_DIR/scene.xml"
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

from sim import so101


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true", help="load the wrist-camera model")
    args = parser.parse_args()

    path = so101.camera_mjcf_path() if args.camera else so101.scene_path()
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            # Your controller goes here: read data.qpos / data.qvel, write data.ctrl.
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()
