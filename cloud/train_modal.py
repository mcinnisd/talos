"""SO-101 sim pick: convert episodes, fine-tune π₀.₅ (LoRA), and serve it, on Modal.

    source .venv/bin/activate
    modal volume put talos-data data/sim_pick raw/sim_pick   # upload episodes from sim/record.py
    modal run cloud/train_modal.py::convert                  # npz -> LeRobot dataset (CPU)
    modal run cloud/train_modal.py::norm_stats               # state/action mean+std (CPU)
    modal run --detach cloud/train_modal.py::train --exp-name v1 --steps 5000
    modal run cloud/train_modal.py::serve --exp-name v1 --minutes 20

v2 data (sim/record.py --v2) takes --dataset v2 on every step, e.g.
    modal run cloud/train_modal.py::convert --raw raw/sim_pick_v2 --dataset v2
    modal run --detach cloud/train_modal.py::train --exp-name v2 --dataset v2 --steps 4000
    modal run cloud/train_modal.py::serve --exp-name v2 --dataset v2

Warm start from an earlier fine-tune instead of the π₀.₅ base (--init-from <exp>/<step>):
    modal run --detach cloud/train_modal.py::train --exp-name v2g --dataset v2g --steps 2000 --init-from v2/3999

Everything persists in the `talos-data` Volume: raw/, lerobot/ (dataset),
assets/ (norm stats), checkpoints/. Checkpoints for the base model come from
the shared `openpi-cache` Volume. Self-contained on purpose: Modal scripts that
import other local packages can end up uploading far more than intended.
"""

from __future__ import annotations

import modal

OPENPI_REPO = "https://github.com/Physical-Intelligence/openpi.git"
OPENPI_COMMIT = "215abfb"
CACHE, DATA = "/cache", "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "git-lfs", "build-essential", "ffmpeg")
    .pip_install("uv")
    .env({"GIT_LFS_SKIP_SMUDGE": "1", "OPENPI_DATA_HOME": CACHE})
    .run_commands(
        f"git clone {OPENPI_REPO} /openpi && cd /openpi && git checkout {OPENPI_COMMIT}",
        "cd /openpi && uv export --frozen --no-dev --no-hashes --no-emit-workspace -o /tmp/req.txt",
        "uv pip install --system -r /tmp/req.txt",
        "cd /openpi && uv pip install --system --no-deps -e . -e packages/openpi-client",
    )
    .env({"HF_LEROBOT_HOME": f"{DATA}/lerobot", "PYTHONPATH": "/talos"})
)


def _with_cloud_files(img: modal.Image) -> modal.Image:
    return (img.add_local_file("cloud/so101_policy.py", "/talos/so101_policy.py")
            .add_local_file("cloud/train_val.py", "/talos/train_val.py")
            .add_local_file("cloud/prep_data.py", "/talos/prep_data.py"))


# sim_eval: the MuJoCo eval next to the policy (no laptop, no tunnel). The sim runs in its own venv (numpy 2,
# the laptop's MuJoCo version) because openpi pins numpy<2; it talks to the policy over localhost websockets.
SIM_SRC = "/talos_repo"
sim_image = _with_cloud_files(
    image.apt_install("libegl1", "libgl1", "libosmesa6", "libglib2.0-0")
    .run_commands("uv venv /simenv --python 3.11",
                  "uv pip install --python /simenv/bin/python mujoco==3.14.0 numpy==2.2.6 "
                  "opencv-python-headless==4.13.0.92 msgpack websockets==15.0.1")
    .env({"SO101_DIR": "/so101", "NVIDIA_DRIVER_CAPABILITIES": "all"})
).add_local_dir("sim", f"{SIM_SRC}/sim", ignore=["**/__pycache__"]).add_local_dir(
    "docs/test_set", f"{SIM_SRC}/docs/test_set").add_local_dir("../SO-ARM100/Simulation/SO101", "/so101")
image = _with_cloud_files(image)

app = modal.App("talos-so101", image=image)
cache = modal.Volume.from_name("openpi-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("talos-data", create_if_missing=True)
VOLUMES = {CACHE: cache, DATA: data_vol}


@app.function(volumes=VOLUMES, timeout=60 * 60 * 5, cpu=16, memory=32768)  # v2: 56k frames ~70 min (1 shard)
def convert(raw: str = "raw/sim_pick", dataset: str = "v1", shards: int = 1) -> str:
    """npz episodes -> LeRobot dataset (cloud/prep_data.py); shards > 1 writes <dataset>_s0..s<N-1> in parallel."""
    import prep_data

    out = prep_data.convert(f"{DATA}/{raw}", dataset, shards=shards)
    data_vol.commit()
    return out


@app.function(volumes=VOLUMES, timeout=60 * 60 * 3, cpu=8, memory=16384)
def norm_stats(exp_name: str = "v1", dataset: str = "v1") -> dict:
    """Same as openpi's scripts/compute_norm_stats.py, for our in-code config (mixtures too: cloud/prep_data.py)."""
    import prep_data

    out = prep_data.norm_stats(exp_name, dataset, root=DATA)
    data_vol.commit()
    return out


@app.function(gpu="L40S", cpu=8, memory=32768, volumes=VOLUMES, timeout=60 * 60 * 12)
def train(exp_name: str = "v1", steps: int = 5000, batch_size: int = 32, overwrite: bool = False, resume: bool = False,
          num_workers: int = 8, dataset: str = "v1", init_from: str = "", val_dataset: str = "",
          val_interval: int = 500):
    """openpi training; with `val_dataset`, cloud/train_val.py's loop (validation loss + metrics.jsonl)."""
    import dataclasses
    import importlib.util
    import threading

    import so101_policy as P

    config = dataclasses.replace(
        P.train_config(exp_name, steps=steps, batch_size=batch_size, dataset=dataset, init_from=init_from),
        overwrite=overwrite,
        resume=resume,
        num_workers=num_workers,  # PNG decoding for 64 images/step is the bottleneck with fewer
    )
    spec = importlib.util.spec_from_file_location("openpi_train", "/openpi/scripts/train.py")
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    # Commit the volume every few minutes so checkpoints survive a crash or timeout.
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            data_vol.commit()

    threading.Thread(target=committer, daemon=True).start()
    try:
        if val_dataset:
            import train_val

            vcfg = train_val.val_config(config, P.REPO_IDS[val_dataset], P.REPO_IDS[dataset])
            train_val.main(config, vcfg, val_interval=val_interval, openpi_root="/openpi",
                           mix=dataset if dataset in P.MIXES else "")
        else:
            train_mod.main(config)
    finally:
        stop.set()
        data_vol.commit()


@app.function(volumes=VOLUMES, timeout=60 * 60 * 20, cpu=1)
def pipeline(raw: str, dataset: str, exp_name: str, steps: int = 4000, skip_convert: bool = False,
             val_raw: str = "", val_dataset: str = "") -> str:
    """convert -> norm_stats -> train in one detached app, so nothing waits on the laptop.

        modal run --detach cloud/train_modal.py::pipeline --raw raw/sim_place_v3 --dataset v3sim --exp-name sim
    """
    if not skip_convert:
        print(convert.remote(raw=raw, dataset=dataset), flush=True)
        if val_raw:
            print(convert.remote(raw=val_raw, dataset=val_dataset), flush=True)
    print(norm_stats.remote(exp_name=exp_name, dataset=dataset), flush=True)
    train.remote(exp_name=exp_name, steps=steps, dataset=dataset, val_dataset=val_dataset)
    return f"{exp_name}: trained {steps} steps on {dataset}"


# Any free 24-48 GB GPU (inference only; Modal tries them in this order). The timeout must outlast --minutes:
# Modal kills the function at its timeout whatever the loop is doing.
@app.function(gpu=["L4", "A10G", "L40S"], volumes=VOLUMES, timeout=60 * 60 * 4)
def serve(exp_name: str = "v1", step: int = -1, minutes: int = 20, dataset: str = "v1") -> None:
    """Serve a fine-tuned checkpoint over openpi's websocket protocol through a Modal tunnel.

    `dataset` must be the one the checkpoint trained on: it picks the norm stats.
    """
    import pathlib
    import threading
    import time

    import so101_policy as P
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    config = P.train_config(exp_name, steps=1, dataset=dataset)
    run_dir = pathlib.Path(config.checkpoint_dir)
    steps = sorted(int(p.name) for p in run_dir.iterdir() if p.name.isdigit())
    ckpt = run_dir / str(steps[-1] if step < 0 else step)
    if not (ckpt / "assets" / P.REPO_IDS[dataset]).is_dir():
        raise ValueError(f"{ckpt} has no norm stats for dataset {dataset!r}; found {list((ckpt / 'assets').rglob('norm_stats.json'))}")
    print(f"serving {ckpt}", flush=True)
    policy = policy_config.create_trained_policy(config, ckpt)
    server = websocket_policy_server.WebsocketPolicyServer(policy, port=8000, metadata={"checkpoint": str(ckpt)})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with modal.forward(8000) as tunnel:
        print(f"POLICY_URL wss://{tunnel.url.removeprefix('https://')}", flush=True)
        time.sleep(60 * minutes)


@app.function(image=sim_image, gpu=["L4", "A10G"], volumes=VOLUMES, timeout=60 * 60 * 3, cpu=8, memory=16384)
def sim_eval(exp_name: str, dataset: str, step: int, layouts: str = "docs/test_set/sim_eval_v5.json",
             workers: int = 6, episodes: int = 100, gl: str = "egl", extra: str = "", tag: str = "") -> list[dict]:
    """sim/eval_policy.py --v2 --layouts on the frozen set, `workers` chunks in parallel against an in-container
    server of the checkpoint. Returns the chunk JSONs (merge locally); copies also go to the volume (sim_evals/)."""
    import json
    import os
    import pathlib
    import subprocess
    import threading
    import time

    import so101_policy as P
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    config = P.train_config(exp_name, steps=1, dataset=dataset)
    ckpt = pathlib.Path(config.checkpoint_dir) / str(step)
    print(f"serving {ckpt}", flush=True)
    policy = policy_config.create_trained_policy(config, ckpt)
    server = websocket_policy_server.WebsocketPolicyServer(policy, port=8000, metadata={"checkpoint": str(ckpt)})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(5)
    env = {**os.environ, "MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl, "PYTHONPATH": SIM_SRC}
    tag = f"{exp_name}_{step}" + (f"_{tag}" if tag else "")
    out_dir = pathlib.Path(f"{DATA}/sim_evals/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    per = -(-episodes // workers)
    procs = []
    for k in range(workers):
        skip, n = k * per, min(per, episodes - k * per)
        if n <= 0:
            break
        out = out_dir / f"part{skip:03d}.json"
        cmd = ["/simenv/bin/python", "-m", "sim.eval_policy", "ws://localhost:8000", "--v2", "--layouts", layouts,
               "--skip", str(skip), "--episodes", str(n), "--out", str(out), *extra.split()]
        log = open(out_dir / f"part{skip:03d}.log", "w")
        procs.append((subprocess.Popen(cmd, cwd=SIM_SRC, env=env, stdout=log, stderr=subprocess.STDOUT), out, log))
        time.sleep(2 if k else 60)  # the first query JIT-compiles (~40 s): let one client trigger it alone
    t0 = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(30)
        done = sum(len([ln for ln in open(lg.name) if ln.startswith("pass ")]) for _, _, lg in procs)
        print(f"{tag}: {done}/{episodes} episodes, {time.time() - t0:.0f} s", flush=True)
    data_vol.commit()
    bad = [(p.returncode, open(lg.name).read()[-3000:]) for p, _, lg in procs if p.returncode]
    if bad:
        raise RuntimeError(f"{len(bad)} eval chunk(s) failed: {bad}")
    return [json.loads(out.read_text()) for _, out, _ in procs]


@app.local_entrypoint()
def sim_eval_main(exp_name: str, dataset: str, step: int, out: str, workers: int = 6, episodes: int = 100,
                  gl: str = "egl", extra: str = "", tag: str = ""):
    """modal run cloud/train_modal.py::sim_eval_main --exp-name v5_sim --dataset v5simsh --step 2000 \
        --out docs/results/v5_sim_2000_sim.json    (merged; chunk files stay in the volume's sim_evals/)"""
    import json
    import pathlib

    parts = sim_eval.remote(exp_name, dataset, step, workers=workers, episodes=episodes, gl=gl, extra=extra, tag=tag)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out + ".parts.json").write_text(json.dumps(parts))
    print(f"{len(parts)} chunk(s) -> {out}.parts.json; placed {sum(r['success'] for p in parts for r in p['results'])}")


@app.function(image=sim_image, volumes=VOLUMES, timeout=60 * 60 * 3, cpu=2, memory=4096)
def record_chunk(out: str, worker: int, episodes: int, seed: int, extra: dict) -> tuple[int, int]:
    """sim/record.py record_v2 for one worker's RNG stream, written straight into the volume (CPU, OSMesa)."""
    import os
    import subprocess

    code = ("import sys, json; from pathlib import Path; from sim.record import record_v2; a = json.loads(sys.argv[1]); "
            "print(json.dumps(record_v2(Path(a['out']), a['episodes'], a['seed'], a['noise'], a['worker'], a['offset'], "
            "'v3', 'place', a['pace'], a['retry'], a['recovery'], a['start_noise'])))")
    import json

    args = dict(out=f"{DATA}/{out}", episodes=episodes, seed=seed, worker=worker, **extra)
    os.makedirs(args["out"], exist_ok=True)
    env = {**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONPATH": SIM_SRC}
    r = subprocess.run(["/simenv/bin/python", "-c", code, json.dumps(args)], cwd=SIM_SRC, env=env,
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    data_vol.commit()
    return tuple(json.loads(r.stdout.strip().splitlines()[-1]))


@app.local_entrypoint()
def record_main(out: str = "raw/v5_place_wide", workers: int = 30, per_worker: int = 10, seed: int = 6,
                start_noise: str = "wide", first_worker: int = 0, meta_out: str = ""):
    """v5 recording settings (sim_runs/v5_place/meta.json) with a chosen start pose, on Modal CPUs:
        modal run cloud/train_modal.py::record_main --out raw/v5_place_wide --workers 30 --per-worker 10"""
    import json

    extra = dict(noise=0.04, offset=0.01, pace=0.25, retry=0.1, recovery=0.2, start_noise=start_noise)
    ws = list(range(first_worker, first_worker + workers))
    res = list(record_chunk.starmap([(out, w, per_worker, seed, extra) for w in ws]))
    kept, tried = sum(r[0] for r in res), sum(r[1] for r in res)
    meta = {"fps": 10, "image_size": 224, "episodes": kept, "tried": tried, "seed": seed, "workers": ws,
            "world": "sim/pickworld.py (v3)", "task": "place", "render_scale": 2, "expert": "sim/expert2.py",
            "noise_max": 0.04, "offset_max": 0.01, "pace": 0.25, "retry_fraction": 0.1, "recovery_fraction": 0.2,
            "start_noise": start_noise, "renderer": "OSMesa on Modal CPU (v5 was recorded on the Mac)",
            "rng": "v3: episode stream [RECORD_STREAM, seed, worker, try] (stored per episode as rng_ids)"}
    print(json.dumps(meta, indent=1))
    if meta_out:
        with open(meta_out, "w") as f:
            json.dump(meta, f, indent=1)
