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
    .add_local_file("cloud/so101_policy.py", "/talos/so101_policy.py")
    .add_local_file("cloud/train_val.py", "/talos/train_val.py")
)

app = modal.App("talos-so101", image=image)
cache = modal.Volume.from_name("openpi-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("talos-data", create_if_missing=True)
VOLUMES = {CACHE: cache, DATA: data_vol}


@app.function(volumes=VOLUMES, timeout=60 * 60 * 5, cpu=8)  # v2: 56k frames ~70 min; v3 place: ~108k frames
def convert(raw: str = "raw/sim_pick", dataset: str = "v1") -> str:
    import pathlib
    import shutil

    import numpy as np
    import so101_policy as P
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    files = sorted(pathlib.Path(DATA, raw).glob("episode_*.npz"))
    first = np.load(files[0])
    h, w, _ = first["image"].shape[1:]
    repo_id = P.REPO_IDS[dataset]
    out = HF_LEROBOT_HOME / repo_id
    shutil.rmtree(out, ignore_errors=True)
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="so101_sim",
        fps=10,
        features={
            "image": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (P.ACTION_DIM,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (P.ACTION_DIM,), "names": ["actions"]},
        },
        image_writer_threads=8,
        image_writer_processes=4,
    )
    frames = 0
    for i, f in enumerate(files):
        ep = np.load(f)
        task = str(ep["task"])
        for t in range(len(ep["state"])):
            ds.add_frame(
                {
                    "image": ep["image"][t],
                    "wrist_image": ep["wrist_image"][t],
                    "state": ep["state"][t],
                    "actions": ep["actions"][t],
                    "task": task,
                }
            )
            frames += 1
        ds.save_episode()
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(files)} episodes", flush=True)
    data_vol.commit()
    return f"{len(files)} episodes, {frames} frames -> {out}"


@app.function(volumes=VOLUMES, timeout=60 * 60 * 3, cpu=8, memory=16384)
def norm_stats(exp_name: str = "v1", dataset: str = "v1") -> dict:
    """Same as openpi's scripts/compute_norm_stats.py, for our in-code config."""
    import numpy as np
    import so101_policy as P
    import tqdm
    from openpi.shared import normalize
    from openpi.training import data_loader as _dl

    config = P.train_config(exp_name, steps=1, dataset=dataset)
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = _dl.TransformedDataset(
        _dl.create_torch_dataset(data_config, config.model.action_horizon, config.model),
        [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs, P.RemoveStrings()],
    )
    n_batches = len(dataset) // config.batch_size
    loader = _dl.TorchDataLoader(
        dataset, local_batch_size=config.batch_size, num_workers=8, shuffle=False, num_batches=n_batches
    )
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    for batch in tqdm.tqdm(loader, total=n_batches):
        for k in stats:
            stats[k].update(np.asarray(batch[k]))
    norm = {k: s.get_statistics() for k, s in stats.items()}
    normalize.save(config.assets_dirs / data_config.repo_id, norm)
    data_vol.commit()
    return {k: {"mean": np.round(v.mean, 3).tolist(), "std": np.round(v.std, 3).tolist()} for k, v in norm.items()}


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
            train_val.main(config, vcfg, val_interval=val_interval, openpi_root="/openpi")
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


@app.function(gpu="L4", volumes=VOLUMES, timeout=60 * 60 * 2)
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
