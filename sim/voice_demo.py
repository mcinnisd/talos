"""Voice-driven pick demo: talk to the simulated SO-101, watch it act.

    mjpython -m sim.voice_demo wss://...                  # v1: 3 cubes (macOS: the viewer needs mjpython)
    mjpython -m sim.voice_demo wss://... --v2             # v2: varied objects, spoken replies
    mjpython -m sim.voice_demo wss://... --v2 --auto 10   # v2: watch 10 random commands, hands-free
    python -m sim.voice_demo wss://...                    # Linux

Press Enter, say "pick up the blue cube", and the fine-tuned π₀.₅ policy (served
remotely, see cloud/train_modal.py::serve) drives the arm in the viewer. Type a
prompt instead of pressing Enter to skip the microphone. 'r' resets the cubes,
'q' quits. --raw sends the transcript unchanged instead of the canonical prompt.

--v2 needs a v2 checkpoint (serve --exp-name v2 --dataset v2). It sends what you
said, lowercased without punctuation, since v2 trained on varied phrasings, and
the robot answers out loud with macOS `say`. Left/right are the robot's own.
'u' puts the scene back as it was before the last attempt, to retry it.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import time

import mujoco
import mujoco.viewer
import numpy as np

from sim import expert, voice
from sim import tabletop as T
from sim.eval_policy import observe, run_episode_v2
from sim.pickworld import COLORS, SPATIAL, PickWorld
from sim.policy_client import PolicyClient
from sim.record import FPS, IMAGE_SIZE

SPATIAL_WORDS = {  # word in the command -> the training phrase it picks the target with
    "left": "on your left", "right": "on your right", "middle": "in the middle", "center": "in the middle",
    "closest": "closest to you", "nearest": "closest to you",
    "farthest": "farthest from you", "furthest": "farthest from you",
}
OTHER_COLORS = ("orange", "pink", "white", "black", "brown", "gray", "grey")  # heard, but never in the scene
REPLIES = {  # eval outcome -> what the robot says; {obj} is e.g. "red cylinder"
    None: "Got the {obj}.",
    "miss": "I couldn't reach the {obj}.",
    "failed_grasp": "I couldn't get a grip on the {obj}.",
    "drop": "Oops, I dropped the {obj}.",
    "wrong_object": "Oops, I grabbed the wrong one.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--raw", action="store_true", help="v1: send the transcript as-is")
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=90)
    parser.add_argument("--v2", action="store_true", help="varied-object scene and a v2 checkpoint, spoken replies")
    parser.add_argument("--auto", type=int, default=0, help="v2: play N random commands hands-free")
    parser.add_argument("--canonical", action="store_true",
                        help="v2: send 'pick up the <colour> <shape>' instead of your words")
    parser.add_argument("--voice", default=None, help="v2: macOS voice for replies (`say -v '?'` lists them)")
    parser.add_argument("--quiet", action="store_true", help="v2: no spoken replies")
    parser.add_argument("--seed", type=int, default=None, help="v2: seed for scene layouts")
    args = parser.parse_args()
    if args.v2:
        main_v2(args)
        return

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


def _listing(objects) -> str:
    names = [f"a {o.color} {o.shape}" for o in objects]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _left_to_right(world: PickWorld, objects) -> list:
    """The robot's left (+y) first."""
    return sorted(objects, key=lambda o: -world.object_pose(o)[0][1])


def _resolve(world: PickWorld, scene, text: str):
    """(target, None) for the object the command names, else (None, what the robot says back).

    Sim-only shortcut: it reads the simulator's object list. On the real arm, knowing that
    "the blue cube" isn't there needs a vision-language model looking at the camera.
    """
    words = text.split()
    color = next((c for c in (*COLORS, *OTHER_COLORS) if c in words), None)
    if color:
        target = next((o for o in scene.objects if o.color == color), None)
        if target is None:
            article = "an" if color[0] in "aeiou" else "a"
            return None, f"I don't see {article} {color} one. I see {_listing(_left_to_right(world, scene.objects))}."
        return target, None
    phrase = next((SPATIAL_WORDS[w] for w in words if w in SPATIAL_WORDS), None)
    if phrase:
        xy = np.array([world.object_pose(o)[0][:2] for o in scene.objects])
        return scene.objects[SPATIAL[phrase](xy)], None
    return None, "Which one? Say a colour, or left, right, middle, closest or farthest."


def main_v2(args) -> None:
    world = PickWorld()
    m, d = world.model, world.data
    renderer = mujoco.Renderer(m, IMAGE_SIZE, IMAGE_SIZE)
    client = PolicyClient(args.url)
    print("server:", client.metadata)
    rng = np.random.default_rng(args.seed)
    speak = (lambda text: None) if args.quiet else (lambda text: voice.say(text, args.voice))
    scene = world.reset(rng)

    print("warming up the policy (first call compiles on the server, ~40 s)...", flush=True)
    t0 = time.perf_counter()
    client.infer(observe(m, d, renderer, "pick up the red cube")[0])
    print(f"ready ({time.perf_counter() - t0:.0f} s)")
    if not args.auto:
        voice._whisper()  # load Whisper now, not after the first Enter

    with mujoco.viewer.launch_passive(m, d) as viewer:
        last = [time.perf_counter()]

        def on_step():  # show every control step, in real time
            viewer.sync()
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - last[0])))
            last[0] = time.perf_counter()

        def show(scene):
            viewer.sync()
            print("\nscene, robot's left to right:", _listing(_left_to_right(world, scene.objects)))

        def attempt(scene, target, prompt) -> bool:
            print(f"prompt {prompt!r} -> {target.color} {target.shape}")
            speak(f"Picking up the {target.color} {target.shape}.")
            last[0] = time.perf_counter()
            r = run_episode_v2(client, world, renderer, dataclasses.replace(scene, target=target, prompt=prompt),
                               max_steps=args.max_steps, execute=args.execute, on_step=on_step)
            print(f"  {'success' if r['success'] else r['failure']} after {r['steps']} steps "
                  f"(policy latency {r['latency_ms']:.0f} ms)")
            speak(REPLIES[r["failure"]].format(obj=f"{target.color} {target.shape}"))
            return r["success"]

        show(scene)
        if args.auto:  # random scenes and commands from the eval distribution, every 4th phrased unseen
            wins = 0
            for i in range(args.auto):
                if i:
                    time.sleep(2.0)
                    scene = world.reset(rng, heldout=i % 4 == 3)
                    show(scene)
                wins += attempt(scene, scene.target, scene.prompt)
            print(f"\npicked up {wins}/{args.auto}")
            voice.wait_speech()
            client.close()
            return

        print("left/right are the robot's left/right")
        saved = None  # simulator state before the last attempt, for 'u'
        while viewer.is_running():
            cmd = input("\n[Enter]=speak, or type a command; r=new scene, u=retry last scene, q=quit > ").strip()
            if cmd == "q":
                break
            if cmd == "r":
                scene = world.reset(rng)
                show(scene)
                continue
            if cmd == "u":
                if saved is not None:
                    d.qpos[:], d.qvel[:], d.ctrl[:] = saved
                    mujoco.mj_forward(m, d)
                    show(scene)
                continue
            if not cmd:
                voice.wait_speech()  # don't record the robot's own voice
                print("listening for 3 s...", flush=True)
            heard = cmd or voice.transcribe(voice.record())
            text = " ".join(re.sub(r"[^a-z ]+", " ", heard.lower()).split())
            print(f"heard {heard!r}")
            target, reply = _resolve(world, scene, text)
            if target is None:
                print(reply)
                speak(reply)
                continue
            saved = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy())
            attempt(scene, target, f"pick up the {target.color} {target.shape}" if args.canonical else text)
    voice.wait_speech()
    client.close()


if __name__ == "__main__":
    main()
