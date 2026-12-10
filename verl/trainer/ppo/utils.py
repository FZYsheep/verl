# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import warnings
from enum import Enum

from omegaconf import DictConfig

from verl.single_controller.base import Worker
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.core_algos import AdvantageEstimator

WorkerType = type[Worker]

MINI_BATCH_MODE_FIXED_TRAJECTORY = "fixed_trajectory"
MINI_BATCH_MODE_FIXED_SAMPLE = "fixed_sample"
MINI_BATCH_MODES = (MINI_BATCH_MODE_FIXED_TRAJECTORY, MINI_BATCH_MODE_FIXED_SAMPLE)


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
    Env = 7
    TeacherModel = 8

    def __str__(self):
        return self._get_role_string()

    def _get_role_string(self):
        role_mapping = {
            Role.Actor: "actor",
            Role.Rollout: "rollout",
            Role.ActorRollout: "actor_rollout",
            Role.Critic: "critic",
            Role.RefPolicy: "ref",
            Role.RewardModel: "rm",
            Role.ActorRolloutRef: "actor_rollout_ref",
            Role.TeacherModel: "teacher",
        }
        return role_mapping.get(self, self.name.lower())

    @classmethod
    def from_string(cls, name: str):
        string_mapping = {
            "actor": cls.Actor,
            "rollout": cls.Rollout,
            "actor_rollout": cls.ActorRollout,
            "critic": cls.Critic,
            "ref": cls.RefPolicy,
            "rm": cls.RewardModel,
            "actor_rollout_ref": cls.ActorRolloutRef,
        }
        role = string_mapping.get(name.lower())
        if role is None:
            raise ValueError(f"No Role found for string: {name}")
        return role


def need_reference_policy(
    config: DictConfig,
) -> bool:
    """Given the config, do we need ref policy."""
    return config.algorithm.get("use_kl_in_reward", False) or config.actor_rollout_ref.actor.use_kl_loss


def need_teacher_policy(
    config: DictConfig,
) -> bool:
    """Given the config, do we need distillation policy."""
    return is_distillation_enabled(config.get("distillation"))


def need_reward_model(
    config: DictConfig,
) -> bool:
    """Given the config, do we need reward model."""
    return config.reward.reward_model.enable


def need_critic(config: DictConfig) -> bool:
    """Given a config, do we need critic."""
    if config.critic.enable is not None:
        return bool(config.critic.enable)
    elif config.algorithm.adv_estimator == AdvantageEstimator.GAE:
        return True
    else:
        warnings.warn(
            "Disabled critic as algorithm.adv_estimator != gae. If it is not intended, please set critic.enable=True",
            stacklevel=2,
        )
        return False


EP_SUPPORTED_STRATEGIES = ("megatron", "veomni", "torchtitan", "automodel", "fsdp_turbo")
EPLB_TRAINER_MODES = ("static", "step", "micro_step")
EPLB_PACK_MODES = ("auto", "off", "lightweight", "full")
EPLB_COST_CALIBRATION_KEYS = ("c_lin_fwd", "c_lin_train", "moe_hw_fwd", "moe_hw_train")


def resolve_eplb_pack_mode(v1_config: dict | DictConfig | None) -> str:
    """Resolve effective EDPAwarePack mode into one of ``'off'``, ``'lightweight'``, ``'full'``.

    When ``eplb_pack_mode == 'auto'`` (default), preserves legacy semantics:
    ``eplb_aware_balance=False`` -> ``'off'``; ``eplb_aware_balance=True`` with
    ``eplb_pack_moe_weight <= 0`` -> ``'lightweight'``; otherwise ``'full'``.
    Explicit ``'off'`` / ``'lightweight'`` / ``'full'`` overrides ``eplb_aware_balance``.
    """
    cfg = v1_config or {}
    mode = cfg.get("eplb_pack_mode", "auto")
    if mode is None:
        mode = "auto"
    if mode == "auto":
        if not bool(cfg.get("eplb_aware_balance", False)):
            return "off"
        return "lightweight" if float(cfg.get("eplb_pack_moe_weight", 1.0)) <= 0.0 else "full"
    return str(mode)


def validate_minibatching_config(config: DictConfig, use_critic: bool) -> None:
    """Validate the PPO optimizer mini-batch mode and its shuffle constraints."""
    v1_config = config.trainer.get("v1") or {}
    mode = v1_config.get("mini_batch_mode", MINI_BATCH_MODE_FIXED_TRAJECTORY)
    if mode not in MINI_BATCH_MODES:
        raise ValueError(f"trainer.v1.mini_batch_mode must be one of {MINI_BATCH_MODES}, got {mode!r}")
    eplb_trainer_mode = v1_config.get("eplb_trainer_mode", "static")
    if eplb_trainer_mode not in EPLB_TRAINER_MODES:
        raise ValueError(f"trainer.v1.eplb_trainer_mode must be one of {EPLB_TRAINER_MODES}, got {eplb_trainer_mode!r}")
    eplb_pack_mode = v1_config.get("eplb_pack_mode", "auto")
    if eplb_pack_mode is not None and eplb_pack_mode not in EPLB_PACK_MODES:
        raise ValueError(f"trainer.v1.eplb_pack_mode must be one of {EPLB_PACK_MODES}, got {eplb_pack_mode!r}")
    stratify_cfg = v1_config.get("eplb_stratify_minibatch", None)
    if stratify_cfg is not None and not isinstance(stratify_cfg, bool):
        raise ValueError(
            f"trainer.v1.eplb_stratify_minibatch must be a bool or null, got {stratify_cfg!r}"
        )
    cal_cfg = v1_config.get("eplb_pack_cost_calibration", None)
    if cal_cfg is not None:
        if not isinstance(cal_cfg, dict | DictConfig):
            raise ValueError(
                f"trainer.v1.eplb_pack_cost_calibration must be a mapping or null, got {type(cal_cfg).__name__}"
            )
        for k, v in cal_cfg.items():
            if k not in EPLB_COST_CALIBRATION_KEYS:
                raise ValueError(
                    f"Unknown key {k!r} in trainer.v1.eplb_pack_cost_calibration; "
                    f"allowed keys are {EPLB_COST_CALIBRATION_KEYS}"
                )
            if v is not None and (
                isinstance(v, bool)
                or not isinstance(v, int | float)
                or not (math.isfinite(v) and v >= 0.0)
            ):
                raise ValueError(
                    f"trainer.v1.eplb_pack_cost_calibration.{k} must be a finite float >= 0.0 or null, got {v!r}"
                )
    pack_num_seeds = v1_config.get("eplb_pack_num_seeds", 2)
    if isinstance(pack_num_seeds, bool) or not isinstance(pack_num_seeds, int) or pack_num_seeds < 1:
        raise ValueError(f"trainer.v1.eplb_pack_num_seeds must be an integer >= 1, got {pack_num_seeds!r}")
    pack_refine_passes = v1_config.get("eplb_pack_refine_passes", 2)
    if isinstance(pack_refine_passes, bool) or not isinstance(pack_refine_passes, int) or pack_refine_passes < 0:
        raise ValueError(f"trainer.v1.eplb_pack_refine_passes must be an integer >= 0, got {pack_refine_passes!r}")
    pack_moe_weight = v1_config.get("eplb_pack_moe_weight", 1.0)
    if (
        isinstance(pack_moe_weight, bool)
        or not isinstance(pack_moe_weight, int | float)
        or not (math.isfinite(pack_moe_weight) and pack_moe_weight >= 0.0)
    ):
        raise ValueError(f"trainer.v1.eplb_pack_moe_weight must be a finite float >= 0.0, got {pack_moe_weight!r}")
    eplb_aware = resolve_eplb_pack_mode(v1_config) != "off"
    actor_strategy = config.actor_rollout_ref.actor.get("strategy", None)
    if (
        eplb_aware
        and eplb_trainer_mode == "step"
        and actor_strategy is not None
        and actor_strategy not in EP_SUPPORTED_STRATEGIES
    ):
        raise ValueError(
            f"trainer.v1.eplb_trainer_mode='step' is not supported for actor strategy {actor_strategy!r}; "
            f"supported EP-capable strategies are {EP_SUPPORTED_STRATEGIES}."
        )
    if mode == MINI_BATCH_MODE_FIXED_TRAJECTORY:
        return

    models = [("actor", config.actor_rollout_ref.actor)]
    if use_critic:
        models.append(("critic", config.critic))
    for name, model in models:
        if model.shuffle and model.ppo_epochs > 1:
            raise ValueError(
                f"fixed_sample mini-batching does not support {name}.shuffle=true with "
                f"{name}.ppo_epochs={model.ppo_epochs}. Multi-epoch row shuffling would split UID groups "
                "and invalidate per-mini-batch DP balancing. Set shuffle=false or ppo_epochs=1."
            )


def get_balance_unit_size(
    config: DictConfig,
    *,
    use_critic: bool,
    update_actor: bool,
    mini_batch_mode: str,
) -> int:
    """Return the shared actor/critic balancing-unit size.

    The unit is measured in trajectories for ``fixed_trajectory`` and source
    prompt/UID samples for ``fixed_sample``.
    """
    models = [config.critic] if use_critic else []
    models += [config.actor_rollout_ref.actor] if update_actor else []
    scale = config.actor_rollout_ref.rollout.n if mini_batch_mode == MINI_BATCH_MODE_FIXED_TRAJECTORY else 1
    return math.gcd(*(model.ppo_mini_batch_size * scale for model in models)) if models else 0


def _global_micro_batch_multiple(
    config: DictConfig,
    *,
    dp_size: int,
    dynamic_key: str,
    per_gpu_key: str,
) -> int:
    """Resolve one stage's required global row multiple; dynamic batching needs only DP divisibility."""
    if config.get(dynamic_key, False):
        return dp_size
    per_gpu_size = config.get(per_gpu_key, None)
    if per_gpu_size is None:
        raise ValueError(f"Static batching requires {per_gpu_key} to be configured for {config}.")
    return dp_size * int(per_gpu_size)


def get_minibatch_padding_multiple(
    config: DictConfig,
    *,
    dp_size: int,
    use_critic: bool,
    use_reference_policy: bool,
    update_actor: bool,
) -> int:
    """Return the row multiple required by every stage in a training batch."""
    multiples = [dp_size]
    multiples.append(
        _global_micro_batch_multiple(
            config.actor_rollout_ref.rollout,
            dp_size=dp_size,
            dynamic_key="log_prob_use_dynamic_bsz",
            per_gpu_key="log_prob_micro_batch_size_per_gpu",
        )
    )
    if use_reference_policy:
        multiples.append(
            _global_micro_batch_multiple(
                config.actor_rollout_ref.ref,
                dp_size=dp_size,
                dynamic_key="log_prob_use_dynamic_bsz",
                per_gpu_key="log_prob_micro_batch_size_per_gpu",
            )
        )
    if use_critic:
        critic = config.critic
        multiples.append(
            _global_micro_batch_multiple(
                critic,
                dp_size=dp_size,
                dynamic_key="use_dynamic_bsz",
                per_gpu_key="ppo_micro_batch_size_per_gpu",
            )
        )
        if critic.get("forward_micro_batch_size_per_gpu", None) is not None:
            forward_per_gpu_key = "forward_micro_batch_size_per_gpu"
        elif critic.get("ppo_infer_micro_batch_size_per_gpu", None) is not None:
            forward_per_gpu_key = "ppo_infer_micro_batch_size_per_gpu"
        else:
            # Backends without a separate forward-only setting reuse the PPO micro-batch size.
            forward_per_gpu_key = "ppo_micro_batch_size_per_gpu"
        multiples.append(
            _global_micro_batch_multiple(
                critic,
                dp_size=dp_size,
                dynamic_key="use_dynamic_bsz",
                per_gpu_key=forward_per_gpu_key,
            )
        )
    if update_actor:
        multiples.append(
            _global_micro_batch_multiple(
                config.actor_rollout_ref.actor,
                dp_size=dp_size,
                dynamic_key="use_dynamic_bsz",
                per_gpu_key="ppo_micro_batch_size_per_gpu",
            )
        )
    return math.lcm(*multiples)


def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train=True, max_samples: int = -1):
    """Create a dataset.

    Arguments:
        data_paths: List of paths to data files.
        data_config: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """

    from verl.utils.dataset.rl_dataset import get_dataset_class

    # Get the dataset class
    dataset_cls = get_dataset_class(data_config)

    # Instantiate the dataset using the determined dataset class
    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
        max_samples=max_samples,
    )

    return dataset


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset.

    Arguments:
        data_config: The data config.
        dataset (Dataset): The dataset.

    Returns:
        sampler (Sampler): The sampler.
    """
    import torch
    from torch.utils.data import SequentialSampler

    # torch.utils.data.RandomSampler could not recover properly
    from torchdata.stateful_dataloader.sampler import RandomSampler

    # Use a sampler to facilitate checkpoint resumption.
    # If shuffling is enabled in the data configuration, create a random sampler.
    if data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        seed = data_config.get("seed")
        if seed is not None:
            train_dataloader_generator.manual_seed(seed)
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        # If shuffling is disabled, use a sequential sampler to iterate through the dataset in order.
        sampler = SequentialSampler(data_source=dataset)

    return sampler
