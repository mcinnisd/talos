"""Open the SO-101 scene in a passive viewer so your own code can drive it.

    python -m sim.view              # Linux / Windows
    mjpython -m sim.view            # macOS (passive viewer needs mjpython)
    mjpython -m sim.view --bare     # upstream arm without the wrist camera

The default is the wrist-camera arm we build. The standalone viewer
(python -m mujoco.viewer --mjcf=...) only knows upstream scene.xml, which is
the bare arm.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

from sim import so101


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bare", action="store_true", help="arm without the wrist camera")
    args = parser.parse_args()

    model = so101.load_scene(camera=not args.bare)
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
