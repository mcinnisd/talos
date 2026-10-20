"""Turn recorded episodes into an openpi-ready LeRobot dataset plus norm stats, outside Modal (RunPod, any box).

Same steps as cloud/train_modal.py's `convert` and `norm_stats`, run inside the openpi environment:

    python cloud/prep_data.py convert --raw /workspace/raw/v5_place --dataset v5sim
    python cloud/prep_data.py convert --raw /workspace/raw/v5_place_val --dataset v5sim_val
    python cloud/prep_data.py norm-stats --exp-name sim --dataset v5sim --root /workspace/data

`raw` holds episode_*.npz files from sim/record.py (or the real converter): image, wrist_image (T, 224, 224, 3)
uint8, state and actions (T, 6) float32, task (str). Output goes to $HF_LEROBOT_HOME/<repo_id>; norm stats go
to <root>/assets/pi05_so101_sim_lora/<repo_id>, where train_val.py looks for them.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil


def convert(raw: str, dataset: str, shards: int = 1) -> str:
    """npz episodes -> LeRobot dataset `dataset`; with shards > 1, into datasets <dataset>_s0..s<N-1> written by N
    processes at once (LeRobot writes ~5 frames/s per process)."""
    files = sorted(pathlib.Path(raw).glob("episode_*.npz"))
    if not files:
        raise SystemExit(f"no episode_*.npz in {raw}")
    if shards <= 1:
        return convert_files(files, dataset)
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")  # plain processes: LeRobot's image writers need children of their own
    procs = [ctx.Process(target=convert_files, args=(files[i::shards], f"{dataset}_s{i}")) for i in range(shards)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise SystemExit(f"shards {failed} failed")
    return f"{len(files)} episodes -> {shards} shards of {dataset}"


def convert_files(files: list, dataset: str) -> str:
    import numpy as np
    import so101_policy as P
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    h, w, _ = np.load(files[0])["image"].shape[1:]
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
        image_writer_threads=4,
        image_writer_processes=2,
    )
    frames = 0
    for i, f in enumerate(files):
        with np.load(f) as npz:  # read each array once: NpzFile decompresses the whole array on every ep[key]
            ep = {k: npz[k] for k in ("image", "wrist_image", "state", "actions", "task")}
        task = str(ep["task"])
        for t in range(len(ep["state"])):
            ds.add_frame({"image": ep["image"][t], "wrist_image": ep["wrist_image"][t], "state": ep["state"][t],
                          "actions": ep["actions"][t], "task": task})
            frames += 1
        ds.save_episode()
        if (i + 1) % 10 == 0:
            print(f"{dataset}: {i + 1}/{len(files)} episodes", flush=True)
    return f"{len(files)} episodes, {frames} frames -> {out}"


def norm_stats(exp_name: str, dataset: str, root: str) -> dict:
    """Same as openpi's scripts/compute_norm_stats.py, for our in-code config."""
    import numpy as np
    import so101_policy as P
    import tqdm
    from openpi.shared import normalize
    from openpi.training import data_loader as _dl

    import torch

    config = P.train_config(exp_name, steps=1, dataset=dataset, root=root)
    if dataset in P.MIXES:  # stats of the mixture as training sees it: components drawn with their shares
        ds, weights = P.mixed_dataset(config, dataset, normalize=False)
        n_batches = len(ds) // config.batch_size
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=n_batches * config.batch_size,
                                                         generator=torch.Generator().manual_seed(0))
        loader = _dl.TorchDataLoader(ds, local_batch_size=config.batch_size, num_workers=8, sampler=sampler,
                                     num_batches=n_batches)
        out_id = P.REPO_IDS[dataset]
    else:
        data_config = config.data.create(config.assets_dirs, config.model)
        ds = _dl.TransformedDataset(
            _dl.create_torch_dataset(data_config, config.model.action_horizon, config.model),
            [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs, P.RemoveStrings()],
        )
        n_batches = len(ds) // config.batch_size
        loader = _dl.TorchDataLoader(ds, local_batch_size=config.batch_size, num_workers=8, shuffle=False,
                                     num_batches=n_batches)
        out_id = data_config.repo_id
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    for batch in tqdm.tqdm(loader, total=n_batches):
        for k in stats:
            stats[k].update(np.asarray(batch[k]))
    norm = {k: s.get_statistics() for k, s in stats.items()}
    normalize.save(config.assets_dirs / out_id, norm)
    return {k: {"mean": np.round(v.mean, 3).tolist(), "std": np.round(v.std, 3).tolist()} for k, v in norm.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--raw", required=True)
    c.add_argument("--dataset", required=True)
    c.add_argument("--shards", type=int, default=1)
    n = sub.add_parser("norm-stats")
    n.add_argument("--exp-name", required=True)
    n.add_argument("--dataset", required=True)
    n.add_argument("--root", default="/workspace/data")
    a = ap.parse_args()
    print(convert(a.raw, a.dataset, a.shards) if a.cmd == "convert" else norm_stats(a.exp_name, a.dataset, a.root), flush=True)


if __name__ == "__main__":
    main()
