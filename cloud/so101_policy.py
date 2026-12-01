"""openpi policy + training config for the simulated SO-101 pick task.

Runs only inside the openpi image (cloud/train_modal.py adds this file to it);
it imports openpi, which is not installed locally.

Data flow, per training sample:
    LeRobot frame {image, wrist_image, state (6), actions (10 x 6), prompt}
    -> repack to LIBERO's key names
    -> LiberoInputs: scene image -> base camera slot, wrist image -> left-wrist slot,
       right-wrist slot blank and masked
    -> DeltaActions: arm joints become targets relative to the current state,
       gripper stays absolute (mask = 5 True, 1 False)
    -> normalise with norm stats, tokenize the prompt, pad state/actions to 32
At inference the output side runs in reverse: un-normalise, AbsoluteActions
(add the state back), then keep the first 6 action dims.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies import libero_policy
from openpi.training import config as _config
from openpi.training import weight_loaders

REPO_IDS = {  # LeRobot dataset per recording: v1 = 3 cubes (sim/tabletop.py), v2 = sim/pickworld.py
    "v1": "talos/so101_sim_pick",
    "v2": "talos/so101_sim_pick_v2",
    "v2g": "talos/so101_sim_pick_v2g",  # v2 + 10 mm approach gap + near-grasp offsets with corrections
    # Sim vs real comparison (docs/experiment_plan.md): pick-and-place into the bowl, real cameras.
    "v3sim": "talos/so101_place_v3_sim",    # SIM: sim/pickworld.py v3 place episodes
    "v3real": "talos/so101_place_v3_real",  # REAL: converted teleop episodes
    "v3mix": "talos/so101_place_v3_mix",    # SIM+REAL: both, real episodes repeated for a ~70/30 real/sim mix
    "v5sim": "talos/so101_place_v5_sim",    # v5 SIM training episodes (retries, pacing, fixed world)
    "v5sim_val": "talos/so101_place_v5_sim_val",  # held-out v5 episodes: validation loss only, never trained on
    "v5real": "talos/so101_place_v5_real",  # REAL: David's v5 teleop episodes (scripts/convert_real.py)
    "v5real_val": "talos/so101_place_v5_real_val",
    "v5mix": "talos/so101_place_v5_mix",  # SIM+REAL: no data of its own, only the mixture's norm stats (MIXES)
}
# Mixtures: dataset key -> [(component dataset key, share of every batch)]. Sampled per example, so each batch is
# ~70 % real / ~30 % sim however many episodes each side has (experiment plan, SIM+REAL).
# Big recordings are converted in parallel shards (cloud/prep_data.py convert --shards N): LeRobot writes ~5 frames/s
# per process. A shard group trains like one dataset: its components get share None = sampled by size.
SIM_SHARDS = 16
for _i in range(SIM_SHARDS):
    REPO_IDS[f"v5sim_s{_i}"] = f"talos/so101_place_v5_sim_s{_i}"
REPO_IDS["v5simsh"] = "talos/so101_place_v5_simsh"  # norm stats of the whole sharded sim set
# Start-pose robustness fine-tune (docs/results/modal_dec_push_2026-11.md): raw/v5_place_wide = 300 new episodes
# from wide start poses (sim/record.py --start-noise wide) + 300 of the original v5 rest-start episodes, converted in
# WIDE_SHARDS shards. Normalised with v5simsh's stats (asset id below), the stats of the v5_sim model it starts from.
WIDE_SHARDS = 16
for _i in range(WIDE_SHARDS):
    REPO_IDS[f"v5wide_s{_i}"] = f"talos/so101_place_v5_wide_s{_i}"
REPO_IDS["v5wide"] = REPO_IDS["v5simsh"]
MIXES = {
    "v5simsh": [(f"v5sim_s{_i}", None) for _i in range(SIM_SHARDS)],
    "v5mix": [("v5real", 0.7), ("v5simsh", 0.3)],
    "v5wide": [(f"v5wide_s{_i}", None) for _i in range(WIDE_SHARDS)],
}


def mixed_dataset(config, dataset: str, *, normalize: bool = True):
    """(ConcatDataset of the mixture's components, per-example sampling weights). Every component is normalised with
    the mixture's own norm stats (asset id = the mixture's repo id)."""
    import torch
    from openpi.training import data_loader as _dl

    def leaves(key: str) -> list[str]:
        """Leaf dataset keys of `key` (a shard group like v5simsh flattens to its shards)."""
        return [leaf for k, _ in MIXES[key] for leaf in leaves(k)] if key in MIXES else [key]

    tops = MIXES[dataset]
    assert all(s is None for _, s in tops) or all(s is not None for _, s in tops), "mix None and shares"
    parts, sizes, shares = [], [], []
    for top_key, top_share in tops:
        group_parts = []
        for key in leaves(top_key):
            data = dataclasses.replace(config.data, repo_id=REPO_IDS[key],
                                       assets=_config.AssetsConfig(asset_id=REPO_IDS[dataset]))
            data_config = data.create(config.assets_dirs, config.model)
            ds = _dl.create_torch_dataset(data_config, config.model.action_horizon, config.model)
            if normalize:
                ds = _dl.transform_dataset(ds, data_config)
            else:
                ds = _dl.TransformedDataset(ds, [*data_config.repack_transforms.inputs,
                                                 *data_config.data_transforms.inputs, RemoveStrings()])
            group_parts.append(ds)
        n = sum(len(d) for d in group_parts)
        for ds in group_parts:  # within a group every example is equally likely; the group gets top_share
            parts.append(ds)
            sizes.append(len(ds))
            shares.append(len(ds) if top_share is None else top_share * len(ds) / n)  # None: by size
    total = sum(shares)
    weights = [np.full(n, s / total / n) for n, s in zip(sizes, shares)]
    return torch.utils.data.ConcatDataset(parts), np.concatenate(weights)
ACTION_DIM = 6  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
DELTA_MASK = _transforms.make_bool_mask(5, -1)  # arm joints relative, gripper absolute
ACTION_HORIZON = 10  # 1 s of motion at 10 Hz per chunk


@dataclasses.dataclass(frozen=True)
class SO101Outputs(_transforms.DataTransformFn):
    """Keep the robot's 6 action dims out of the model's 32 padded ones."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}


class RemoveStrings(_transforms.DataTransformFn):
    """Drop string fields (the prompt) before computing norm stats; module-level so it pickles."""

    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


@dataclasses.dataclass(frozen=True)
class SO101SimDataConfig(_config.DataConfigFactory):
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[SO101Outputs()],
        ).push(
            inputs=[_transforms.DeltaActions(DELTA_MASK)],
            outputs=[_transforms.AbsoluteActions(DELTA_MASK)],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=_config.ModelTransformFactory()(model_config),
        )


def train_config(exp_name: str, steps: int, batch_size: int = 32, root: str = "/data",
                 dataset: str = "v1", init_from: str = "") -> _config.TrainConfig:
    """π₀.₅ base + LoRA adapters (only the adapters train; the 3B base stays frozen).

    init_from="v2/3999" starts from that fine-tuned checkpoint's weights instead of the π₀.₅ base.
    """
    model = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_horizon=ACTION_HORIZON,
        discrete_state_input=False,  # as openpi's pi05_libero: state goes in as numbers, not prompt tokens
    )
    return _config.TrainConfig(
        name="pi05_so101_sim_lora",
        exp_name=exp_name,
        model=model,
        data=SO101SimDataConfig(repo_id=REPO_IDS[dataset], base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            f"{root}/checkpoints/pi05_so101_sim_lora/{init_from}/params" if init_from
            else "gs://openpi-assets/checkpoints/pi05_base/params"
        ),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,  # openpi turns EMA off for LoRA
        num_train_steps=steps,
        batch_size=batch_size,
        save_interval=1000,
        keep_period=2000,  # openpi keeps only the latest checkpoint plus multiples of this (~11 GB each)
        log_interval=50,
        assets_base_dir=f"{root}/assets",
        checkpoint_base_dir=f"{root}/checkpoints",
        wandb_enabled=False,
    )
