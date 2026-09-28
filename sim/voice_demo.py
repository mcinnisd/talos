"""Voice-driven pick demo: talk to the simulated SO-101, watch it act.

    mjpython -m sim.voice_demo wss://...     # macOS (the viewer needs mjpython)
    python -m sim.voice_demo wss://...       # Linux

Press Enter, say "pick up the blue cube", and the fine-tuned π₀.₅ policy (served
remotely, see cloud/train_modal.py::serve) drives the arm in the viewer. Type a
prompt instead of pressing Enter to skip the microphone. 'r' resets the cubes,
'q' quits. --raw sends the transcript unchanged instead of the canonical prompt.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from sim import expert, voice
from sim import tabletop as T
from sim.eval_policy import observe
from sim.policy_client import PolicyClient
from sim.record import FPS, IMAGE_SIZE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--raw", action="store_true", help="send the transcript as-is")
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=90)
    args = parser.parse_args()

    model = T.load()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, IMAGE_SIZE, IMAGE_SIZE)
    client = PolicyClient(args.url)
    rng = np.random.default_rng()
    substeps = int(round(1 / (FPS * model.opt.timestep)))
    T.reset(model, data, rng)

    print("warming up the policy (first call compiles on the server, ~40 s)...", flush=True)
    t0 = time.perf_counter()
    client.infer(observe(model, data, renderer, "pick up the red cube")[0])
    print(f"ready ({time.perf_counter() - t0:.0f} s)")
    voice._whisper()  # load Whisper now too, not after the first Enter

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        while viewer.is_running():
            cmd = input("\n[Enter]=speak, or type a prompt, r=reset, q=quit > ").strip()
            if cmd == "q":
                break
            if cmd == "r":
                T.reset(model, data, rng)
                viewer.sync()
                continue
            heard = cmd or voice.transcribe(voice.record())
            prompt = voice.to_prompt(heard, raw=args.raw)
            print(f"heard {heard!r} -> {prompt!r}")
            if prompt is None:
                print("no colour heard; try again")
                continue

            color = next((c for c in T.COLORS if c in prompt), None)
            for step in range(0, args.max_steps, args.execute):
                obs, *_ = observe(model, data, renderer, prompt)
                chunk = np.asarray(client.infer(obs)["actions"])
                for target in chunk[: args.execute]:
                    t0 = time.perf_counter()
                    data.ctrl[:6] = target
                    for _ in range(substeps):
                        mujoco.mj_step(model, data)
                    viewer.sync()
                    time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))  # real time
                if color and expert.lifted(model, data, color):
                    print(f"lifted the {color} cube")
                    break
    client.close()


if __name__ == "__main__":
    main()
