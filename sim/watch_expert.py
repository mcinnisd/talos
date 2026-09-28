"""Watch the scripted expert pick cubes, and optionally watch IK solve each pose.

    mjpython -m sim.watch_expert                 # macOS (the viewer needs mjpython)
    mjpython -m sim.watch_expert --show-ik       # animate damped least squares, iteration by iteration
    mjpython -m sim.watch_expert --color red --slow 2
    python -m sim.watch_expert --video expert.mp4   # no viewer: render the scene camera to a file

Markers: yellow = pre-grasp target (8 cm above), green = grasp target,
blue = lift target. Each is where the gripperframe site must go; the red
arrow at the site shows the approach axis (site x, out of the jaws).
The terminal prints each phase and, with --show-ik, the error per iteration.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import mujoco
import numpy as np

from sim import expert, ik
from sim import tabletop as T

FPS = 10
MARKERS = (("reach", (1.0, 0.85, 0.1, 0.8)), ("descend", (0.1, 0.9, 0.2, 0.8)), ("lift", (0.2, 0.5, 1.0, 0.8)))


def site_targets(model, data, waypoints):
    """World positions the grasp site should reach at the end of each phase (from FK of the waypoints)."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    out = {}
    for wp in waypoints:
        scratch.qpos[:6] = wp.q
        mujoco.mj_kinematics(model, scratch)
        out[wp.phase] = ik.site_pose(model, scratch)
    return out


def draw_markers(scn, targets, site_pose):
    scn.ngeom = 0
    for phase, rgba in MARKERS:
        p, _ = targets[phase]
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], p, np.eye(3).ravel(),
                            np.array(rgba, dtype=np.float32))
        scn.ngeom += 1
    p, R = site_pose
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.array([0.9, 0.1, 0.1, 1], dtype=np.float32))
    mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.004, p, p + 0.06 * R[:, 0])
    scn.ngeom += 1


def show_ik(model, data, viewer, p_target, R_target, label, delay):
    """Animate DLS from the current arm pose to the target: arm moves kinematically, no physics."""
    q_before = data.qpos[:5].copy()
    print(f"  IK -> {label}")
    for i, (q, pos_err, rot_err) in enumerate(ik.iterate(model, data, p_target, R_target, q_before)):
        data.qpos[:5] = q
        mujoco.mj_kinematics(model, data)
        viewer.sync()
        if i < 12 or i % 10 == 0:
            print(f"    iter {i:3d}: position error {1000 * pos_err:7.2f} mm, rotation error {np.degrees(rot_err):6.2f} deg")
        time.sleep(delay)
    print(f"    converged after {i} iterations")
    time.sleep(0.8)
    data.qpos[:5] = q_before  # put the arm back; the physics run then drives it there for real
    mujoco.mj_forward(model, data)
    viewer.sync()


def run_viewer(args):
    import mujoco.viewer

    model = T.load()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)
    substeps = int(round(1 / (FPS * model.opt.timestep)))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            T.reset(model, data, rng)
            color = args.color or str(rng.choice(list(T.COLORS)))
            waypoints = expert.plan(model, data, color)
            targets = site_targets(model, data, waypoints)
            print(f"\npick up the {color} cube")
            with viewer.lock():
                draw_markers(viewer.user_scn, targets, ik.site_pose(model, data))
            viewer.sync()
            time.sleep(1.0)
            if args.show_ik:
                for phase, _ in MARKERS:
                    show_ik(model, data, viewer, *targets[phase], phase, args.ik_delay)

            phase_now = None
            for phase, target in expert.actions(waypoints, data.ctrl[:6], FPS):
                if not viewer.is_running():
                    return
                if phase != phase_now:
                    print(f"  {phase}")
                    phase_now = phase
                t0 = time.perf_counter()
                data.ctrl[:6] = target
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                with viewer.lock():
                    draw_markers(viewer.user_scn, targets, ik.site_pose(model, data))
                viewer.sync()
                time.sleep(max(0.0, args.slow / FPS - (time.perf_counter() - t0)))
            print(f"  lifted: {expert.lifted(model, data, color)}")
            time.sleep(1.5)


def run_video(args, episodes=3, size=(640, 480)):
    """Offscreen render of a few episodes to an mp4 (needs ffmpeg); no viewer or mjpython required."""
    model = T.load()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.2, 0.0, 0.07)
    cam.distance, cam.azimuth, cam.elevation = 0.55, 145, -22
    rng = np.random.default_rng(args.seed)
    substeps = int(round(1 / (FPS * model.opt.timestep)))
    render_every = max(1, substeps // 3)  # 30 fps video from 10 Hz control
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", args.video],
        stdin=subprocess.PIPE,
    )
    for _ in range(episodes):
        T.reset(model, data, rng)
        color = args.color or str(rng.choice(list(T.COLORS)))
        waypoints = expert.plan(model, data, color)
        targets = site_targets(model, data, waypoints)
        for _, target in expert.actions(waypoints, data.ctrl[:6], FPS):
            data.ctrl[:6] = target
            for k in range(substeps):
                mujoco.mj_step(model, data)
                if k % render_every == 0:
                    renderer.update_scene(data, camera=cam)
                    scn = renderer.scene
                    for phase, rgba in MARKERS:  # append markers after the scene's own geoms
                        if scn.ngeom < scn.maxgeom:
                            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                                [0.008, 0, 0], targets[phase][0], np.eye(3).ravel(),
                                                np.array(rgba, dtype=np.float32))
                            scn.ngeom += 1
                    ffmpeg.stdin.write(renderer.render().tobytes())
        print(f"{color}: lifted={expert.lifted(model, data, color)}")
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"wrote {args.video}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--color", choices=list(T.COLORS))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--slow", type=float, default=1.0, help="2 = half speed")
    parser.add_argument("--show-ik", action="store_true", help="animate each IK solve before moving")
    parser.add_argument("--ik-delay", type=float, default=0.12, help="seconds per IK iteration")
    parser.add_argument("--video", help="write an mp4 instead of opening the viewer")
    args = parser.parse_args()
    run_video(args) if args.video else run_viewer(args)


if __name__ == "__main__":
    main()
