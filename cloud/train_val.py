"""openpi's training loop plus a held-out validation loss and a metrics log that survives the run.

Same steps, optimiser, checkpoints and data pipeline as openpi's scripts/train.py (it is imported, not copied:
init_train_state, train_step and the checkpoint helpers come from there). Added:

- every `log_interval` steps: mean train loss / grad norm / param norm appended to <checkpoint_dir>/metrics.jsonl
- every `val_interval` steps (and at the end): validation loss on held-out episodes, same file. The held-out set
  is its own LeRobot dataset, normalised with the TRAINING set's norm stats. The flow-matching loss samples noise
  and a time per example, so every validation pass uses the same RNG key: the numbers are comparable over steps.

Runs inside the openpi environment (Modal image or a RunPod box with openpi installed):

    python cloud/train_val.py --exp-name sim --dataset v5sim --val-dataset v5sim_val --steps 8000 \
        --root /data --openpi /openpi

A mixture key from so101_policy.MIXES (v5mix = 70 % v5real + 30 % v5sim per batch) trains on its components with a
weighted sampler; its norm stats live under the mixture's own repo id (cloud/prep_data.py norm-stats --dataset v5mix).
Validation for a mixture uses one component's held-out set (--val-dataset v5real_val), normalised with the mixture's
stats.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib.util
import json
import logging
import time

import jax
import jax.numpy as jnp


def load_openpi_train(openpi_root: str):
    spec = importlib.util.spec_from_file_location("openpi_train", f"{openpi_root}/scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def val_config(config, val_repo_id: str, train_repo_id: str):
    """`config` reading the held-out dataset but normalising with the training set's stats."""
    from openpi.training import config as _config

    data = dataclasses.replace(config.data, repo_id=val_repo_id, assets=_config.AssetsConfig(asset_id=train_repo_id))
    return dataclasses.replace(config, data=data)


def eval_step(config, rng, state, batch):
    from flax import nnx

    model = nnx.merge(state.model_def, state.params)
    model.eval()
    observation, actions = batch
    return jnp.mean(model.compute_loss(rng, observation, actions, train=False))


def mixed_loader(config, mix: str, sharding):
    """openpi-style loader over a mixture (so101_policy.MIXES): each example is drawn from a component with its share."""
    import numpy as np
    import so101_policy as P
    import torch
    from openpi.training import config as _config
    from openpi.training import data_loader as _dl

    dataset, weights = P.mixed_dataset(config, mix)
    # num_samples bounds one pass (the loader restarts it); 10**9 drew an 8 GB index tensor and got OOM-killed
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True,
                                                     generator=torch.Generator().manual_seed(config.seed))
    loader = _dl.TorchDataLoader(dataset, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding,
                                 sampler=sampler, num_workers=config.num_workers, seed=config.seed)
    data = dataclasses.replace(config.data, repo_id=P.REPO_IDS[P.MIXES[mix][0][0]],
                               assets=_config.AssetsConfig(asset_id=P.REPO_IDS[mix]))
    logging.info(f"mixture {mix}: {[(k, s) for k, s in P.MIXES[mix]]}, {len(dataset)} examples, "
                 f"weights sum {np.sum(weights):.2f}")
    return _dl.DataLoaderImpl(data.create(config.assets_dirs, config.model), loader)


def main(config, val_cfg=None, val_interval: int = 500, val_batches: int = 20, openpi_root: str = "/openpi",
         on_log=None, mix: str = "") -> None:
    T = load_openpi_train(openpi_root)
    from openpi.shared import array_typing as at  # noqa: F401  (openpi import side effects, as train.py)
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import data_loader as _data_loader
    from openpi.training import sharding

    T.init_logging()
    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    val_rng = jax.random.key(1234)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume)
    T.init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    loader = (mixed_loader(config, mix, data_sharding) if mix else
              _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True))
    data_iter = iter(loader)
    batch = next(data_iter)
    # Few workers for validation: every loader worker holds its own copy of the datasets, and the pods' 50 GB RAM
    # must also take the ~11 GB host copy made at each checkpoint (a mixture run was OOM-killed at step 1000).
    val_loader = (_data_loader.create_data_loader(dataclasses.replace(val_cfg, num_workers=2), sharding=data_sharding,
                                                  shuffle=False, num_batches=val_batches) if val_cfg else None)

    state, state_sharding = T.init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(state)
    if resuming:
        state = _checkpoints.restore_state(manager, state, loader)
    ptrain = jax.jit(functools.partial(T.train_step, config), in_shardings=(replicated, state_sharding, data_sharding),
                     out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    peval = jax.jit(functools.partial(eval_step, config), in_shardings=(replicated, state_sharding, data_sharding),
                    out_shardings=replicated)

    metrics = config.checkpoint_dir / "metrics.jsonl"

    def write(row: dict) -> None:
        row["time"] = time.time()
        with metrics.open("a") as f:
            f.write(json.dumps(row) + "\n")
        logging.info(json.dumps(row))
        if on_log:
            on_log()

    def validate(step: int) -> None:
        if val_loader is None:
            return
        losses = []
        for vb in val_loader:
            with sharding.set_mesh(mesh):
                losses.append(float(jax.device_get(peval(val_rng, state, vb))))
        write({"step": step, "val_loss": sum(losses) / len(losses), "val_batches": len(losses)})

    start = int(state.step)
    if start == 0:
        validate(0)  # the base model's loss on the held-out set: the curve's starting point
    infos = []
    for step in range(start, config.num_train_steps):
        with sharding.set_mesh(mesh):
            state, info = ptrain(train_rng, state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = jax.device_get(jax.tree.map(jnp.mean, jax.tree.map(lambda *x: jnp.stack(x), *infos)))
            write({"step": step, **{k: float(v) for k, v in reduced.items()}})
            infos = []
        batch = next(data_iter)
        last = step == config.num_train_steps - 1
        if (step % val_interval == 0 and step > start) or last:
            validate(step)
        if (step % config.save_interval == 0 and step > start) or last:
            _checkpoints.save_state(manager, state, loader, step)
    manager.wait_until_finished()


def cli() -> None:
    import so101_policy as P

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--val-dataset", default="")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--val-interval", type=int, default=500)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--root", default="/data")
    ap.add_argument("--openpi", default="/openpi")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--num-workers", type=int, default=8)
    a = ap.parse_args()
    config = dataclasses.replace(
        P.train_config(a.exp_name, steps=a.steps, batch_size=a.batch_size, root=a.root, dataset=a.dataset,
                       init_from=a.init_from),
        overwrite=a.overwrite, resume=a.resume, num_workers=a.num_workers)
    vcfg = val_config(config, P.REPO_IDS[a.val_dataset], P.REPO_IDS[a.dataset]) if a.val_dataset else None
    main(config, vcfg, a.val_interval, a.val_batches, a.openpi, mix=a.dataset if a.dataset in P.MIXES else "")


if __name__ == "__main__":
    cli()
