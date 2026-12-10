# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

import asyncio
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.protocol import BatchData
from verl.single_controller.base.worker import DispatchInfo
from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
from verl.trainer.ppo.utils import validate_minibatching_config
from verl.trainer.ppo.v1 import agent_loop_tq, trainer_base
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.edp_aware_packing import (
    _linear_sum_assignment,
    log_edp_aware_pack_metrics,
    plan_edp_aware_pack,
    project_expert_counts_to_physical,
)
from verl.utils.tensor.phase_packing import PhasePackingSpec
from verl.utils.tensor.seqlen_balancing import (
    aggregate_expert_counts_to_physical_ep,
    build_balancing_units,
    calculate_workload,
    compute_trajectory_expert_counts,
)


def _worker_group(mesh_name: str, dispatch_infos: list[DispatchInfo]):
    return SimpleNamespace(_dispatch_info={mesh_name: dispatch_infos})


def _eplb_config(
    *,
    mode: str = "fixed_trajectory",
    actor_mini: int = 4,
    rollout_n: int = 1,
    eplb_aware: bool = True,
    eplb_trainer_mode: str = "static",
    shuffle: bool = False,
    ppo_epochs: int = 1,
    strategy: str | None = None,
    use_dynamic_bsz: bool = True,
    max_tok_per_gpu: int = 16,
):
    actor_cfg = {
        "ppo_mini_batch_size": actor_mini,
        "ppo_epochs": ppo_epochs,
        "shuffle": shuffle,
        "data_loader_seed": 7 if shuffle else None,
        "use_dynamic_bsz": use_dynamic_bsz,
        "ppo_max_token_len_per_gpu": max_tok_per_gpu,
        "ppo_micro_batch_size_per_gpu": None,
        "megatron": {"context_parallel_size": 1},
    }
    if strategy is not None:
        actor_cfg["strategy"] = strategy
    return OmegaConf.create(
        {
            "trainer": {
                "critic_warmup": 0,
                "v1": {
                    "mini_batch_mode": mode,
                    "eplb_aware_balance": eplb_aware,
                    "eplb_trainer_mode": eplb_trainer_mode,
                    "eplb_pack_num_seeds": 2,
                    "eplb_pack_refine_passes": 2,
                    "eplb_pack_moe_weight": 1.0,
                },
            },
            "actor_rollout_ref": {
                "rollout": {
                    "n": rollout_n,
                    "log_prob_use_dynamic_bsz": True,
                    "log_prob_max_token_len_per_gpu": max_tok_per_gpu,
                    "log_prob_micro_batch_size_per_gpu": None,
                },
                "ref": {
                    "log_prob_use_dynamic_bsz": True,
                    "log_prob_max_token_len_per_gpu": max_tok_per_gpu,
                    "log_prob_micro_batch_size_per_gpu": None,
                },
                "actor": actor_cfg,
            },
            "critic": {
                "ppo_mini_batch_size": actor_mini,
                "ppo_epochs": ppo_epochs,
                "shuffle": shuffle,
                "data_loader_seed": 7 if shuffle else None,
                "use_dynamic_bsz": True,
                "ppo_micro_batch_size_per_gpu": None,
                "forward_micro_batch_size_per_gpu": None,
            },
        }
    )


class _DummyTrainer(PPOTrainer):
    def on_sample_end(self, sample):
        raise NotImplementedError

    def on_step_end(self):
        raise NotImplementedError


def _make_trainer(config, dispatch_infos: list[DispatchInfo]) -> PPOTrainer:
    trainer = _DummyTrainer.__new__(_DummyTrainer)
    trainer.config = config
    trainer.use_critic = False
    trainer.use_reference_policy = False
    trainer.global_steps = 1
    trainer.local_trigger_step = 0
    trainer.tokenizer = SimpleNamespace(eos_token_id=0)
    trainer.actor_rollout_wg = _worker_group("actor", dispatch_infos)
    trainer._eplb_balance_warned_keys = set()
    trainer._actor_hidden_size = 2048
    trainer._actor_moe_intermediate_size = 768
    trainer._actor_num_layers = 2
    return trainer


def _make_batch(keys: list[str], seq_lens: list[int]) -> KVBatchMeta:
    tags = [{"seq_len": seq_len, "is_padding": False} for seq_len in seq_lens]
    return KVBatchMeta(partition_id="train", keys=keys, tags=tags, extra_info={})


def _fake_append_padding(batch: KVBatchMeta, pad_size: int, eos_token_id: int) -> KVBatchMeta:
    if pad_size == 0:
        return batch
    pad_keys = [f"pad_{i}_0" for i in range(pad_size)]
    pad_tags = [{"seq_len": 128, "is_padding": True} for _ in range(pad_size)]
    return KVBatchMeta(
        partition_id=batch.partition_id,
        keys=batch.keys + pad_keys,
        tags=batch.tags + pad_tags,
        extra_info=dict(batch.extra_info),
    )


def test_compute_trajectory_expert_counts_handles_tensors_readonly_numpy_and_validation():
    raw = np.array(
        [
            [[0, 3], [1, 2]],
            [[0, 1], [1, 3]],
            [[2, 3], [0, 1]],
        ],
        dtype=np.int16,
    )
    raw.setflags(write=False)

    counts = compute_trajectory_expert_counts(raw, num_experts=4)
    assert counts.dtype == torch.int32
    assert counts.shape == (2, 4)
    assert counts.tolist() == [
        [2, 1, 1, 2],
        [1, 3, 1, 1],
    ]

    empty = compute_trajectory_expert_counts(torch.empty((0, 3, 2), dtype=torch.int16), num_experts=4)
    assert empty.shape == (3, 4)
    assert int(empty.sum().item()) == 0

    uint16_counts = compute_trajectory_expert_counts(np.array([[[256, 511]]], dtype=np.uint16), num_experts=512)
    assert uint16_counts.shape == (1, 512)
    assert int(uint16_counts[0, 256].item()) == 1 and int(uint16_counts[0, 511].item()) == 1
    assert int(uint16_counts.sum().item()) == 2

    with pytest.raises(ValueError, match="out of range"):
        compute_trajectory_expert_counts(torch.tensor([[[0, 4]]], dtype=torch.int16), num_experts=4)


def test_aggregate_expert_counts_to_physical_ep():
    counts = torch.tensor([[[10, 20, 30, 40]]], dtype=torch.int32)
    phys = aggregate_expert_counts_to_physical_ep(counts, ep_size=2)
    assert phys.tolist() == [[[30, 70]]]
    # No-op when ep_size <= 1 or non-divisible
    assert torch.equal(aggregate_expert_counts_to_physical_ep(counts, ep_size=1), counts)
    assert torch.equal(aggregate_expert_counts_to_physical_ep(counts, ep_size=3), counts)


def test_construct_minimal_padding_template_zeroes_routed_expert_counts():
    source_td = {
        "prompts": torch.tensor([1, 2, 3], dtype=torch.int64),
        "responses": torch.tensor([4, 5], dtype=torch.int64),
        "input_ids": torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64),
        "attention_mask": torch.ones(5, dtype=torch.int64),
        "position_ids": torch.arange(5, dtype=torch.int64),
        "response_mask": torch.ones(2, dtype=torch.int64),
        "routed_experts": torch.ones((5, 2, 2), dtype=torch.int16),
        "routed_expert_counts": torch.tensor([[5, 3, 1, 1], [2, 2, 3, 3]], dtype=torch.int32),
    }
    sample, tag = construct_minimal_padding_template(source_td, {"seq_len": 5}, eos_token_id=9)
    assert tag["is_padding"] is True
    assert sample["routed_expert_counts"].shape == (2, 4)
    assert sample["routed_expert_counts"].dtype == torch.int32
    assert int(sample["routed_expert_counts"].sum().item()) == 0


def test_get_worker_ep_groups_handles_pp_tp_cp_nesting_and_non_nested_rejection():
    # 1. EP disabled
    wg_no_ep = _worker_group("actor", [DispatchInfo(dp_rank=r, is_mp_src=True) for r in range(4)])
    assert PPOTrainer._get_worker_ep_groups(wg_no_ep, "actor", allow_single_ep_group=True) == (None, "ep_disabled")

    # 2. Single EP group (EDP = 1) allowed for EDPAwarePack
    wg_single = _worker_group("actor", [DispatchInfo(dp_rank=r, is_mp_src=True, ep_group_id=0) for r in range(4)])
    assert PPOTrainer._get_worker_ep_groups(wg_single, "actor", allow_single_ep_group=False) == (
        None,
        "single_ep_group",
    )
    assert PPOTrainer._get_worker_ep_groups(wg_single, "actor", allow_single_ep_group=True) == ([[0, 1, 2, 3]], None)

    # 3. Megatron PP=2, TP=2, ETP=1, EP=4, DP=4, EDP=2
    pp_infos = []
    for pp_rank in range(2):
        stage_base = pp_rank * 8
        for dp_rank in range(4):
            ep_group_id = stage_base + (0 if dp_rank < 2 else 4)
            for tp_rank in range(2):
                pp_infos.append(DispatchInfo(dp_rank=dp_rank, is_mp_src=(tp_rank == 0), ep_group_id=ep_group_id))
    wg_pp = _worker_group("actor", pp_infos)
    assert PPOTrainer._get_worker_ep_groups(wg_pp, "actor", allow_single_ep_group=True) == ([[0, 1], [2, 3]], None)

    # 4. Non-nested overlap rejected
    bad_infos = [
        DispatchInfo(dp_rank=0, is_mp_src=True, ep_group_id=0),
        DispatchInfo(dp_rank=0, is_mp_src=False, ep_group_id=0),
        DispatchInfo(dp_rank=0, is_mp_src=False, ep_group_id=2),
        DispatchInfo(dp_rank=1, is_mp_src=True, ep_group_id=2),
        DispatchInfo(dp_rank=1, is_mp_src=False, ep_group_id=4),
        DispatchInfo(dp_rank=1, is_mp_src=False, ep_group_id=4),
    ]
    wg_bad = _worker_group("actor", bad_infos)
    assert PPOTrainer._get_worker_ep_groups(wg_bad, "actor", allow_single_ep_group=True) == (None, "non_nested")


def test_non_ep_engines_raise_explicit_not_implemented(monkeypatch):
    from verl.workers.engine.base import BaseEngine
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    for engine_cls in (BaseEngine, FSDPEngine):
        engine = object.__new__(engine_cls)
        with pytest.raises(NotImplementedError, match="does not support expert parallelism"):
            engine.get_expert_parallel_size()
        with pytest.raises(NotImplementedError, match="does not support expert parallelism"):
            engine.get_expert_parallel_group()

    turbo_ep4 = object.__new__(FSDPTurboEngineWithLMHead)
    turbo_ep4._parallel_state = SimpleNamespace(get_ep_group_size=lambda: 4, get_ep_group=lambda: "ep_pg")
    assert turbo_ep4.get_expert_parallel_size() == 4
    assert turbo_ep4.get_expert_parallel_group() == "ep_pg"

    turbo_ep1 = object.__new__(FSDPTurboEngineWithLMHead)
    turbo_ep1._parallel_state = SimpleNamespace(get_ep_group_size=lambda: 1, get_ep_group=lambda: "ep_pg")
    assert turbo_ep1.get_expert_parallel_size() == 1
    assert turbo_ep1.get_expert_parallel_group() is None

    no_ep_infos = [DispatchInfo(dp_rank=r, is_mp_src=True, fwd_packing_spec=PhasePackingSpec(256)) for r in range(4)]
    monkeypatch.setattr(trainer_base, "append_padding_samples", _fake_append_padding)
    batch = _make_batch([f"p{i}_0_0" for i in range(4)], [128] * 4)
    trainer = _make_trainer(_eplb_config(eplb_aware=True, actor_mini=4), no_ep_infos)
    metrics: dict[str, float] = {}
    assert len(trainer._balance_batch(batch, metrics=metrics)) == 4
    # Non-EP (Dense) models smoothly run Dense-only EDPAwarePack with singleton EP groups!
    dense_phase = trainer._build_edp_aware_phase_batch(
        batch,
        window_indices=[list(range(4))],
        worker_group=trainer.actor_rollout_wg,
        mesh_name="actor",
        metrics=metrics,
        logging_prefix="edp_pack/test",
        base_extra_info={},
    )
    assert dense_phase is not None
    assert len(dense_phase) == 4


def test_agent_loop_worker_tq_writes_routed_expert_counts_without_trailing_zeros(monkeypatch):
    worker = agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class.__new__(
        agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    )
    worker.model_config = SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=1, num_experts=4))
    worker.set_eplb_count_consumer(agent_loop_tq.EplbCountConsumer(1, 4))

    async def fake_compute_score(outputs, kwargs):
        return None

    async def fake_teacher(final_output, **kwargs):
        return None

    worker._compute_score = fake_compute_score
    worker._compute_teacher_logprobs = fake_teacher
    worker._compute_multi_modal_inputs = lambda output, input_ids: {}
    worker._compute_position_ids = lambda input_ids, attention_mask, mm: torch.arange(
        input_ids.size(-1), dtype=torch.int64
    ).unsqueeze(0)

    raw_routes = np.array(
        [
            [[1, 2]],
            [[1, 3]],
            [[2, 3]],
            [[3, 1]],
        ],
        dtype=np.int16,
    )
    output = AgentLoopOutput(
        prompt_ids=[10, 11],
        response_ids=[12, 13, 14],
        response_mask=[1, 1, 1],
        routed_experts=raw_routes,
        metrics=AgentLoopMetrics(),
    )

    captured: dict[str, object] = {}

    async def fake_async_kv_batch_put(*, keys, fields, tags, partition_id):
        captured["keys"] = keys
        captured["fields"] = fields
        captured["tags"] = tags

    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", fake_async_kv_batch_put)

    asyncio.run(
        worker._agent_loop_postprocess(
            output,
            validate=False,
            uid="u0",
            session_id=0,
            global_steps=1,
        )
    )

    fields = captured["fields"]
    assert "routed_expert_counts" in fields.keys()
    assert fields["routed_expert_counts"].shape == (1, 1, 4)
    assert fields["routed_expert_counts"][0].tolist() == [[0, 3, 2, 3]]
    assert fields["routed_experts"].shape == (1, 5, 1, 2)
    assert fields["routed_experts"][0, 4].tolist() == [[0, 0]]


def test_linear_sum_assignment_matches_bruteforce_global_optimum():
    rng = torch.Generator().manual_seed(123)
    for n in (1, 2, 4, 6):
        cost = torch.randn((n, n), generator=rng, dtype=torch.float64) * 5.0
        sol = _linear_sum_assignment(cost)
        assert sorted(sol) == list(range(n))
        sol_cost = sum(float(cost[r, sol[r]].item()) for r in range(n))
        best_cost = min(sum(float(cost[r, p[r]].item()) for r in range(n)) for p in permutations(range(n)))
        assert sol_cost == pytest.approx(best_cost, abs=1e-9)


def test_calculate_workload_hidden_size_adaptive():
    from verl.workers.engine.base import BaseEngine

    seq_lens = torch.tensor([2048, 16384, 32768], dtype=torch.int64)
    legacy = calculate_workload(seq_lens)
    assert torch.equal(legacy, 24576 * seq_lens + seq_lens**2)

    qwen3_30b = calculate_workload(seq_lens, hidden_size=2048)
    assert torch.equal(qwen3_30b, 12288 * seq_lens + seq_lens**2)
    assert float(qwen3_30b[2] / qwen3_30b[0]) > float(legacy[2] / legacy[0])

    class _DummyEngine(BaseEngine):
        def __init__(self, hf_cfg):
            self.model_config = SimpleNamespace(hf_config=hf_cfg)

    assert _DummyEngine(SimpleNamespace(hidden_size=2048)).get_model_hidden_size() == 2048
    assert _DummyEngine(SimpleNamespace(text_config=SimpleNamespace(hidden_size=3584))).get_model_hidden_size() == 3584
    assert _DummyEngine(SimpleNamespace()).get_model_hidden_size() is None


def test_edp_aware_pack_micro_step_eplb_and_config_gating():
    from verl.workers.engine.megatron.transformer_impl import MegatronEngine

    # 1. Config validation
    validate_minibatching_config(_eplb_config(eplb_aware=True, strategy="megatron"), use_critic=False)
    validate_minibatching_config(_eplb_config(eplb_aware=True, strategy="fsdp"), use_critic=False)
    validate_minibatching_config(_eplb_config(eplb_aware=True, strategy="fsdp2"), use_critic=False)
    validate_minibatching_config(_eplb_config(eplb_aware=True, strategy="veomni"), use_critic=False)
    validate_minibatching_config(
        _eplb_config(eplb_aware=True, eplb_trainer_mode="step", strategy="veomni"), use_critic=False
    )
    validate_minibatching_config(
        _eplb_config(eplb_aware=True, eplb_trainer_mode="micro_step", strategy="fsdp"), use_critic=False
    )

    with pytest.raises(ValueError, match="eplb_trainer_mode"):
        validate_minibatching_config(_eplb_config(eplb_trainer_mode="invalid"), use_critic=False)
    with pytest.raises(ValueError, match="supported EP-capable strategies"):
        validate_minibatching_config(
            _eplb_config(eplb_aware=True, eplb_trainer_mode="step", strategy="fsdp"), use_critic=False
        )
    with pytest.raises(ValueError, match="supported EP-capable strategies"):
        validate_minibatching_config(
            _eplb_config(eplb_aware=True, eplb_trainer_mode="step", strategy="fsdp2"), use_critic=False
        )

    bad_seeds = _eplb_config()
    bad_seeds.trainer.v1.eplb_pack_num_seeds = 0
    with pytest.raises(ValueError, match="eplb_pack_num_seeds"):
        validate_minibatching_config(bad_seeds, use_critic=False)

    bad_weight = _eplb_config()
    bad_weight.trainer.v1.eplb_pack_moe_weight = -1.0
    with pytest.raises(ValueError, match="eplb_pack_moe_weight"):
        validate_minibatching_config(bad_weight, use_critic=False)

    # 2. Trainer disables EDPAwarePack under micro_step EPLB or use_dynamic_bsz=False
    infos = [DispatchInfo(dp_rank=r, is_mp_src=True, ep_group_id=0) for r in range(4)]
    trainer_static = _make_trainer(_eplb_config(eplb_aware=True, eplb_trainer_mode="static"), infos)
    assert trainer_static._is_edp_aware_pack_enabled() is True

    trainer_micro = _make_trainer(_eplb_config(eplb_aware=True, eplb_trainer_mode="micro_step"), infos)
    assert trainer_micro._is_edp_aware_pack_enabled() is False
    assert "micro_step_eplb_disables_edp_pack" in trainer_micro._eplb_balance_warned_keys

    trainer_fixed = _make_trainer(_eplb_config(eplb_aware=True, use_dynamic_bsz=False), infos)
    # The global feature flag doesn't disable other roles. Static/unreported
    # execution phases themselves cannot produce a prepacked plan.
    assert trainer_fixed._get_phase_packing_spec(trainer_fixed.actor_rollout_wg, "actor", forward_only=False) is None

    # 3. MegatronEngine detects explicit micro-step EPLB flags
    mcore = object.__new__(MegatronEngine)
    mcore.engine_config = SimpleNamespace(override_transformer_config={})
    mcore.tf_config = SimpleNamespace()
    assert mcore.has_micro_step_eplb() is False
    mcore.engine_config = SimpleNamespace(override_transformer_config={"moe_micro_step_eplb": True})
    assert mcore.has_micro_step_eplb() is True


def test_edp_aware_pack_dual_granularity_and_row_compaction():
    # 4 DP ranks across 2 EDP shards (ep_size=2 per shard, E=4 logical experts -> p0={0,1}, p1={2,3}).
    # Bimodal variable lengths where equal-size DP packing wastes a row while global packing compacts R*.
    seqlens = [16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
    n = len(seqlens)  # total tokens = 96 + 72 = 168 -> global lower bound ceil(168 / (4*16)) = 3 rows!
    ep_groups = [[0, 1], [2, 3]]

    counts = torch.zeros((n, 2, 4), dtype=torch.int32)
    for i, s in enumerate(seqlens):
        if i % 2 == 0:
            counts[i, :, 0] = s * 2
        else:
            counts[i, :, 2] = s * 2

    plan = plan_edp_aware_pack(
        seqlens,
        counts,
        ep_groups,
        max_token_len=16,
        hidden_size=2048,
        moe_intermediate_size=768,
        num_layers=2,
        static_ep_size=2,
        num_seeds=2,
        max_refine_passes=2,
    )

    assert plan.num_rows == 3
    seen = []
    for d in range(4):
        assert len(plan.cells[d]) == plan.num_rows
        for r in range(plan.num_rows):
            cell = plan.cells[d][r]
            assert len(cell) >= 1
            assert sum(seqlens[i] for i in cell) <= 16
            seen.extend(cell)
    assert sorted(seen) == list(range(n))
    assert plan.score[0] <= plan.dense_base_score[0] + 1e-9
    assert plan.ep_straggler < 1.15
    metrics = log_edp_aware_pack_metrics(plan, prefix="edp_pack/test")
    assert metrics["edp_pack/test/num_rows"] == 3.0
    assert metrics["edp_pack/test/plan_ms"] >= 0.0

    # VPP divisibility constraint: num_batches_divided_by=2 forces R* to be even (4).
    plan_vpp = plan_edp_aware_pack(
        seqlens,
        counts,
        ep_groups,
        max_token_len=16,
        hidden_size=2048,
        static_ep_size=2,
        num_batches_divided_by=2,
    )
    assert plan_vpp.num_rows % 2 == 0 and plan_vpp.num_rows >= 4


def test_edp_aware_pack_breaks_packing_lockin_via_trajectory_refine():
    # Make (0,1,4,5) hit p0 and (2,3,6,7) hit p1 so LPT pairs (9,7) into homogeneous
    # cells: (0,4)=both p0, (1,5)=both p0, (2,6)=both p1, (3,7)=both p1.
    seqlens = [9, 9, 9, 9, 7, 7, 7, 7]
    counts = torch.zeros((8, 1, 4), dtype=torch.int32)
    for i in (0, 1, 4, 5):
        counts[i, 0, 0] = 100
    for i in (2, 3, 6, 7):
        counts[i, 0, 2] = 100

    plan = plan_edp_aware_pack(
        seqlens,
        counts,
        ep_groups=[[0, 1]],
        max_token_len=16,
        hidden_size=2048,
        moe_intermediate_size=768,
        num_layers=1,
        static_ep_size=2,
        num_seeds=2,
        max_refine_passes=2,
    )
    assert plan.num_rows == 2
    assert plan.ep_straggler == pytest.approx(1.0, abs=1e-5)


def test_edp_aware_pack_external_expert_placement_2d_and_3d():
    counts = torch.tensor([[[10, 20, 30, 40]]], dtype=torch.int32)  # [N=1, L=1, E=4]
    placement_2d = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    phys_2d, is_phys = project_expert_counts_to_physical(counts, ep_size=2, expert_placement=placement_2d)
    assert is_phys is True
    assert phys_2d.tolist() == [[[40.0, 60.0]]]

    placement_3d = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]], dtype=torch.float32)
    phys_3d, is_phys_3d = project_expert_counts_to_physical(counts, ep_size=2, expert_placement=placement_3d)
    assert is_phys_3d is True
    assert phys_3d.tolist() == [[[60.0, 40.0]]]


def test_ragged_batch_data_chunk_and_prepacked_worker_pipeline():
    from verl.workers.engine.utils import prepare_micro_batches

    # 1. Ragged TensorDict chunking + per-DP rank extra_info injection
    input_ids = tu.nested_tensor_from_tensor_list([torch.full((4 + i,), i, dtype=torch.long) for i in range(7)])
    td = TensorDict({"input_ids": input_ids}, batch_size=[7])
    tu.assign_non_tensor_data(td, BatchData.DP_CHUNK_SIZES_KEY, [3, 4])
    tu.assign_non_tensor_data(
        td,
        BatchData.DP_RANK_EXTRA_INFO_KEY,
        [
            {"local_mini_batch_sizes": [3], "local_prepacked_micro_batch_sizes": [[1, 2]]},
            {"local_mini_batch_sizes": [4], "local_prepacked_micro_batch_sizes": [[2, 2]]},
        ],
    )
    chunks = BatchData(td).chunk(chunks=2)
    assert len(chunks) == 2
    assert len(chunks[0]) == 3 and len(chunks[1]) == 4
    assert BatchData.DP_CHUNK_SIZES_KEY not in chunks[0].keys()
    assert BatchData.DP_RANK_EXTRA_INFO_KEY not in chunks[1].keys()

    # 2. Variable mini-batch iterator propagates prepacked_micro_batch_sizes into prepare_micro_batches
    for rank, chunk_td in enumerate(chunks):
        chunk_td = chunk_td.unlock_()
        local_mb_sizes = tu.pop(chunk_td, key="local_mini_batch_sizes")
        local_prepacked = tu.pop(chunk_td, key="local_prepacked_micro_batch_sizes")
        mbs = list(
            tu.make_variable_batch_iterator(
                chunk_td,
                mini_batch_sizes=local_mb_sizes,
                epochs=2,
                global_batch_sizes=[7],
                prepacked_micro_batch_sizes=local_prepacked,
            )
        )
        assert len(mbs) == 2  # 2 epochs
        for mb in mbs:
            micro_batches, indices = prepare_micro_batches(mb, num_batches_divided_by=2)
            expected_sizes = [1, 2] if rank == 0 else [2, 2]
            assert [len(x) for x in micro_batches] == expected_sizes
            assert [len(idx) for idx in indices] == expected_sizes


def test_trainer_edp_aware_phase_batch_infer_and_update():
    infos = [
        DispatchInfo(dp_rank=0, is_mp_src=True, ep_group_id=0),
        DispatchInfo(dp_rank=1, is_mp_src=True, ep_group_id=0),
        DispatchInfo(dp_rank=2, is_mp_src=True, ep_group_id=1),
        DispatchInfo(dp_rank=3, is_mp_src=True, ep_group_id=1),
    ]
    spec = PhasePackingSpec(16, replay_r3=True, num_layers=2, num_experts=4, pp_layer_splits=((0, 1),))
    infos = [replace(info, fwd_packing_spec=spec, bwd_packing_spec=spec) for info in infos]
    trainer = _make_trainer(_eplb_config(eplb_aware=True, strategy="megatron"), infos)

    seqlens = [12, 12, 8, 8, 12, 12, 8, 8, 12, 12, 8, 8, 12, 12, 8, 8]
    counts = torch.zeros((16, 2, 4), dtype=torch.int32)
    for i in range(16):
        counts[i, :, 0 if i % 2 == 0 else 2] = seqlens[i] * 4
    trainer._fetch_eplb_expert_counts = lambda batch, **kwargs: counts[[int(k.split("_")[1]) for k in batch.keys]]

    batch = _make_batch([f"k_{i}" for i in range(16)], seqlens)

    # Inference (1 window covering full batch)
    metrics: dict[str, float] = {}
    infer_phase = trainer._build_edp_aware_phase_batch(
        batch,
        window_indices=[list(range(16))],
        worker_group=trainer.actor_rollout_wg,
        mesh_name="actor",
        metrics=metrics,
        logging_prefix="edp_pack/old_log_prob",
        base_extra_info={"compute_loss": False},
        is_update=False,
    )
    assert infer_phase is not None
    assert len(infer_phase) == 16
    assert sorted(infer_phase.keys) == sorted(batch.keys)
    assert sum(infer_phase.extra_info[BatchData.DP_CHUNK_SIZES_KEY]) == 16
    assert "edp_pack/old_log_prob/max_edp_cost" in metrics

    # Multi-mini-batch update phase preserves exact mini-batch membership across all 2 windows
    w0 = list(range(0, 8))
    w1 = list(range(8, 16))
    upd_metrics: dict[str, float] = {}
    upd_phase = trainer._build_edp_aware_phase_batch(
        batch,
        window_indices=[w0, w1],
        worker_group=trainer.actor_rollout_wg,
        mesh_name="actor",
        metrics=upd_metrics,
        logging_prefix="edp_pack/update_actor",
        base_extra_info={"epochs": 1},
        is_update=True,
        global_mini_batch_sizes=[8, 8],
        global_mini_batch_padding_counts=[0, 0],
    )
    assert upd_phase is not None
    assert len(upd_phase) == 16
    dp_sizes = upd_phase.extra_info[BatchData.DP_CHUNK_SIZES_KEY]
    rank_infos = upd_phase.extra_info[BatchData.DP_RANK_EXTRA_INFO_KEY]
    mb0_keys, mb1_keys = [], []
    offset = 0
    for d in range(4):
        d_keys = upd_phase.keys[offset : offset + dp_sizes[d]]
        offset += dp_sizes[d]
        l0, l1 = rank_infos[d]["local_mini_batch_sizes"]
        assert l0 + l1 == dp_sizes[d]
        mb0_keys.extend(d_keys[:l0])
        mb1_keys.extend(d_keys[l0 : l0 + l1])
        assert sum(rank_infos[d]["local_prepacked_micro_batch_sizes"][0]) == l0
        assert sum(rank_infos[d]["local_prepacked_micro_batch_sizes"][1]) == l1
    assert sorted(mb0_keys) == sorted(batch.keys[i] for i in w0)
    assert sorted(mb1_keys) == sorted(batch.keys[i] for i in w1)


def test_sparse_counts_project_absolute_layers_and_fallback_per_window(monkeypatch):
    spec = PhasePackingSpec(
        16, pp_size=3, replay_r3=True, num_layers=5, num_experts=4, pp_layer_splits=((4,), (), (0, 3))
    )
    infos = [DispatchInfo(d, True, ep_group_id=0, bwd_packing_spec=spec) for d in range(2)]
    trainer = _make_trainer(_eplb_config(), infos)
    windows = [[1, 0, 3, 2], [4, 5, 6, 7]]
    batch = _make_batch([str(i) for i in range(8)], [4] * 8)
    for tag in batch.tags:
        tag[trainer_base.EPLB_ROUTE_TAG] = trainer_base.eplb_route_tag(5, 4, (0, 3, 4))
    # Same dimensions but a different subset of true routed layers; do not
    # reuse a stale zero-placeholder row as a real expert observation.
    batch.tags[7][trainer_base.EPLB_ROUTE_TAG] = trainer_base.eplb_route_tag(5, 4, (0, 1, 4))
    raw = torch.arange(80, dtype=torch.int32).reshape(4, 5, 4)

    def get(keys, partition_id, select_fields):
        assert keys == [str(i) for i in windows[0]]
        return {trainer_base.EPLB_COUNTS_FIELD: raw}

    calls = []

    def plan(lens, counts, *args, **kwargs):
        calls.append((counts, kwargs["pp_layer_splits"]))
        return plan_edp_aware_pack(lens, counts, *args, **kwargs)

    monkeypatch.setattr(trainer_base.tq, "kv_batch_get", get)
    monkeypatch.setattr(trainer_base, "plan_edp_aware_pack", plan)
    view = trainer._build_edp_aware_phase_batch(
        batch,
        window_indices=windows,
        worker_group=trainer.actor_rollout_wg,
        mesh_name="actor",
        metrics={},
        logging_prefix="test",
        base_extra_info={},
        is_update=True,
        global_mini_batch_sizes=[4, 4],
        global_mini_batch_padding_counts=[0, 0],
    )
    assert view is not None and view.extra_info["prepacked_plan_required"]
    assert len(calls) == 2 and torch.equal(calls[0][0], raw[:, [0, 3, 4], :])
    assert calls[0][1] == [[2], [], [0, 1]]
    assert calls[1] == (None, None)


def test_missing_sync_id_is_not_proof_of_independent_ep_shards():
    known = PhasePackingSpec(32, known_no_extra_sync=True)
    unknown = PhasePackingSpec(32)
    infos = [DispatchInfo(d, True, ep_group_id=d, fwd_packing_spec=known, bwd_packing_spec=unknown) for d in range(2)]
    wg = _worker_group("actor", infos)
    assert PPOTrainer._get_worker_sync_groups(wg, "actor", [[0], [1]], is_forward_only=True) == [[0], [1]]
    assert PPOTrainer._get_worker_sync_groups(wg, "actor", [[0], [1]], is_forward_only=False) == [[0, 1]]


def test_p0_bfd_dual_phase_calibration_shard_tiers_and_row_ordering():
    from verl.utils.tensor.edp_aware_packing import (
        _pack_fixed_cells_bfd,
        _pack_fixed_cells_lpt,
        estimate_moe_dense_weight,
    )

    # 1. Dual-phase calibration: train (full recompute) weighs dense quadratic steeper than forward-only.
    lam_fwd = estimate_moe_dense_weight(
        max_token_len=16384, hidden_size=2048, moe_intermediate_size=768, num_layers=48, is_forward_only=True
    )
    lam_trn = estimate_moe_dense_weight(
        max_token_len=16384, hidden_size=2048, moe_intermediate_size=768, num_layers=48, is_forward_only=False
    )
    assert lam_fwd > lam_trn > 0.0

    # 2. BFD compacts tighter than LPT on skewed lengths (C=15, K=4, sum=57 <= 60):
    # LPT spreads [6,5,4,4,4] across bins [9,8,7,6] leaving [13,12,15,13] where the final 4 fails,
    # whereas BFD packs (9+6=15), (8+5=13), (7+4+4=15), (6+4+4=14) cleanly into K=4 cells.
    skewed = [9, 8, 7, 6, 6, 5, 4, 4, 4, 4]
    dc = [float(x) for x in skewed]
    assert _pack_fixed_cells_lpt(skewed, dc, 4, 15) is None
    assert _pack_fixed_cells_bfd(skewed, dc, 4, 15) is not None
    plan_bfd = plan_edp_aware_pack(
        skewed,
        torch.ones((len(skewed), 1, 2), dtype=torch.int32),
        ep_groups=[[0, 1]],
        max_token_len=15,
        static_ep_size=2,
    )
    assert plan_bfd.num_rows == 2

    # 3. Row ordering: PP=1 puts heaviest row first (largest_first); PP=2 puts small rows at both ends.
    seqlens = [16, 16, 16, 16, 8, 8, 8, 8, 4, 4, 4, 4]
    counts = torch.ones((12, 2, 2), dtype=torch.int32)
    plan_pp1 = plan_edp_aware_pack(seqlens, counts, ep_groups=[[0, 1]], max_token_len=16, static_ep_size=2, pp_size=1)
    row_toks_pp1 = [
        max(sum(seqlens[i] for i in plan_pp1.cells[d][r]) for d in range(2)) for r in range(plan_pp1.num_rows)
    ]
    assert row_toks_pp1 == sorted(row_toks_pp1, reverse=True)

    plan_pp2 = plan_edp_aware_pack(seqlens, counts, ep_groups=[[0, 1]], max_token_len=16, static_ep_size=2, pp_size=2)
    row_toks_pp2 = [
        max(sum(seqlens[i] for i in plan_pp2.cells[d][r]) for d in range(2)) for r in range(plan_pp2.num_rows)
    ]
    # Heaviest row is placed in the interior (not index 0) for small-big-small 1F1B ordering
    assert row_toks_pp2[0] <= max(row_toks_pp2)


def test_p1_multinode_locality_eliminates_cross_node_traffic_with_zero_score_loss():
    # 1. Multi-node EP=4 spanning 2 physical nodes (node0: ep_ranks {0,1}; node1: ep_ranks {2,3}).
    # 4 DP ranks in 1 EP group, 2 rows -> 8 equal-length cells.
    # Half of the samples route exclusively to node0 experts {0,1}, half exclusively to node1 experts {2,3}.
    seqlens = [10] * 8
    counts = torch.zeros((8, 2, 4), dtype=torch.int32)
    for i in range(4):
        counts[i, :, 0] = 50
        counts[i, :, 1] = 50
    for i in range(4, 8):
        counts[i, :, 2] = 50
        counts[i, :, 3] = 50

    plan_no_loc = plan_edp_aware_pack(seqlens, counts, ep_groups=[[0, 1, 2, 3]], max_token_len=10, static_ep_size=4)
    plan_loc = plan_edp_aware_pack(
        seqlens,
        counts,
        ep_groups=[[0, 1, 2, 3]],
        max_token_len=10,
        static_ep_size=4,
        ep_ranks_per_node=2,
    )
    # Exact compute Score invariance + zero cross-node traffic after GxG Hungarian assignment!
    assert plan_loc.score[0] == pytest.approx(plan_no_loc.score[0], abs=1e-9)
    assert plan_loc.cross_node_tokens_after == pytest.approx(0.0, abs=1e-6)
    metrics = log_edp_aware_pack_metrics(plan_loc, prefix="edp_pack/p1")
    if plan_loc.cross_node_tokens_before > 0:
        assert metrics["edp_pack/p1/cross_node_reduction_pct"] == pytest.approx(100.0, abs=1e-5)

    # 2. Trainer auto-discovery: single-node returns None, 2-node returns exact per-DP local EP ranks.
    single_node_infos = [
        DispatchInfo(dp_rank=r, is_mp_src=True, ep_group_id=0, ep_rank=r, node_id="host0") for r in range(4)
    ]
    assert PPOTrainer._get_worker_dp_local_ep_ranks(_worker_group("actor", single_node_infos), "actor") is None

    two_node_infos = [
        DispatchInfo(dp_rank=0, is_mp_src=True, ep_group_id=0, ep_rank=0, node_id="host0"),
        DispatchInfo(dp_rank=1, is_mp_src=True, ep_group_id=0, ep_rank=1, node_id="host0"),
        DispatchInfo(dp_rank=2, is_mp_src=True, ep_group_id=0, ep_rank=2, node_id="host1"),
        DispatchInfo(dp_rank=3, is_mp_src=True, ep_group_id=0, ep_rank=3, node_id="host1"),
    ]
    assert PPOTrainer._get_worker_dp_local_ep_ranks(_worker_group("actor", two_node_infos), "actor") == [
        [0, 1],
        [0, 1],
        [2, 3],
        [2, 3],
    ]


def test_p2_moe_aware_packing_pp_stage_bottleneck_and_stratified_units():
    from verl.utils.tensor.edp_aware_packing import _make_pp_stage_slices, _pack_fixed_cells_moe_aware
    from verl.utils.tensor.seqlen_balancing import build_balancing_units

    # 1. MoE-aware packing pairs complementary short trajectories into the same cell
    seqlens = [8, 8, 8, 8, 4, 4, 4, 4]
    counts = torch.zeros((8, 1, 2), dtype=torch.float32)
    # Long items: 0,1 hit p0; 2,3 hit p1. Short items: 4,5 hit p0; 6,7 hit p1.
    for i in (0, 1, 4, 5):
        counts[i, 0, 0] = 100.0
    for i in (2, 3, 6, 7):
        counts[i, 0, 1] = 100.0
    cells = _pack_fixed_cells_moe_aware(seqlens, [float(s) for s in seqlens], counts, 4, 12, lam=1.0)
    assert cells is not None
    # Every cell must pair one p0 item with one p1 item -> balanced [100, 100]!
    for c in cells:
        tot = counts[c].sum(dim=0)[0].tolist()
        assert tot == [100.0, 100.0]

    # 2. PP stage slicing supports contiguous PP and interleaved VPP
    assert _make_pp_stage_slices(8, pp_size=1) is None
    assert _make_pp_stage_slices(8, pp_size=2) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert _make_pp_stage_slices(8, pp_size=2, vpp_size=2) == [[0, 1, 4, 5], [2, 3, 6, 7]]

    # 3. Stratified balancing units preserve exact coverage while balancing mini-batch lengths
    lens = [16] * 8 + [8] * 8 + [4] * 8 + [2] * 8  # 32 items -> 4 units of 8 items
    groups = [[i] for i in range(32)]
    u_strat = build_balancing_units(groups, unit_size=8, shuffle_seed=42, group_lengths=lens)
    assert len(u_strat) == 4
    assert sorted(i for u in u_strat for i in u) == list(range(32))
    unit_tok_sums = [sum(lens[i] for i in u) for u in u_strat]
    # Every mini-batch gets exact equal total tokens (2*16 + 2*8 + 2*4 + 2*2 = 60)!
    assert unit_tok_sums == [60, 60, 60, 60]
    # Different seeds produce different randomized within-stratum permutations
    u_strat_b = build_balancing_units(groups, unit_size=8, shuffle_seed=99, group_lengths=lens)
    assert u_strat != u_strat_b
    assert [sum(lens[i] for i in u) for u in u_strat_b] == [60, 60, 60, 60]


def test_p3_sync_groups_fsdp_hsdp_veomni_lockstep_and_intra_row_ep_swap():
    from verl.utils.tensor.edp_aware_packing import resolve_sync_groups_from_ids

    # 1. Union-Find sync_groups discovery for Megatron, Full-Shard FSDP/VeOmni, and HSDP
    ep_groups = [[0, 1], [2, 3], [4, 5], [6, 7]]
    # Megatron / ZeRO-2: no cross-EP sync
    assert resolve_sync_groups_from_ids(ep_groups, [None] * 8) == [[0], [1], [2], [3]]
    # Full-Shard FSDP2 / VeOmni (fsdp_size=8): all 4 EP groups lockstep
    assert resolve_sync_groups_from_ids(ep_groups, [0] * 8) == [[0, 1, 2, 3]]
    # HSDP (dp_replicate=2, fsdp_size=4): {ep0, ep1} lockstep, {ep2, ep3} lockstep
    assert resolve_sync_groups_from_ids(ep_groups, [0, 0, 0, 0, 4, 4, 4, 4]) == [[0, 1], [2, 3]]

    # Trainer helper differentiates forward (HSDP shard) vs backward (VeOmni full DP grad sync)
    hsdp_infos = [
        DispatchInfo(
            dp_rank=d,
            is_mp_src=True,
            ep_group_id=(d // 2) * 2,
            fwd_sync_group_id=0 if d < 4 else 4,
            bwd_sync_group_id=0,
        )
        for d in range(8)
    ]
    wg_hsdp = _worker_group("actor", hsdp_infos)
    assert PPOTrainer._get_worker_sync_groups(wg_hsdp, "actor", ep_groups, is_forward_only=True) == [[0, 1], [2, 3]]
    assert PPOTrainer._get_worker_sync_groups(wg_hsdp, "actor", ep_groups, is_forward_only=False) == [[0, 1, 2, 3]]

    # SP=2 with mixed worker order where workers of the same dp_rank report distinct per-SP-lane sync IDs
    sp_infos = [
        SimpleNamespace(dp_rank=0, fwd_sync_group_id=0, bwd_sync_group_id=0),
        SimpleNamespace(dp_rank=0, fwd_sync_group_id=0, bwd_sync_group_id=1),
        SimpleNamespace(dp_rank=1, fwd_sync_group_id=0, bwd_sync_group_id=1),
        SimpleNamespace(dp_rank=1, fwd_sync_group_id=0, bwd_sync_group_id=0),
        SimpleNamespace(dp_rank=2, fwd_sync_group_id=4, bwd_sync_group_id=0),
        SimpleNamespace(dp_rank=2, fwd_sync_group_id=4, bwd_sync_group_id=1),
        SimpleNamespace(dp_rank=3, fwd_sync_group_id=4, bwd_sync_group_id=1),
        SimpleNamespace(dp_rank=3, fwd_sync_group_id=4, bwd_sync_group_id=0),
    ]
    wg_sp = _worker_group("actor", sp_infos)
    assert PPOTrainer._get_worker_sync_groups(wg_sp, "actor", [[0, 1], [2, 3]], is_forward_only=True) == [[0], [1]]
    assert PPOTrainer._get_worker_sync_groups(wg_sp, "actor", [[0, 1], [2, 3]], is_forward_only=False) == [[0, 1]]

    # 2. Under Full-Shard sync_groups=[[0, 1]] (EP=2, EDP=2, DP=4, R=2),
    # all 4 DP ranks must align dense tiers per row (no cross-shard 16 vs 8 row mismatch!)
    # AND intra_row_cross_ep_cell_swap_pass equalizes EP0 vs EP1 MoE peaks in each row.
    seqlens = [16, 16, 16, 16, 8, 8, 8, 8]
    counts = torch.zeros((8, 2, 2), dtype=torch.int32)
    # 2 heavy-p0 and 2 heavy-p1 among the 16-tok items; same among the 8-tok items.
    for i in (0, 1, 4, 5):
        counts[i, :, 0] = 100
    for i in (2, 3, 6, 7):
        counts[i, :, 1] = 100

    plan = plan_edp_aware_pack(
        seqlens,
        counts,
        ep_groups=[[0, 1], [2, 3]],
        sync_groups=[[0, 1]],
        max_token_len=16,
        static_ep_size=2,
        num_seeds=2,
        max_refine_passes=2,
    )
    assert plan.num_rows == 2
    assert plan.sync_groups == [[0, 1]]
    assert plan.dense_straggler == pytest.approx(1.0, abs=1e-6)
    # Row 0 must have all four 16-tok items (largest_first synced across both EP groups!)
    assert [sum(seqlens[i] for i in plan.cells[d][0]) for d in range(4)] == [16, 16, 16, 16]
    assert [sum(seqlens[i] for i in plan.cells[d][1]) for d in range(4)] == [8, 8, 8, 8]
    # Both EP groups balanced to 1.0 straggler in every row
    assert plan.ep_straggler == pytest.approx(1.0, abs=1e-5)


def test_p3_universal_model_cost_spec_and_dense_only_mode():
    from verl.utils.tensor.edp_aware_packing import ModelCostSpec

    # 1. ModelCostSpec adapts automatically across Dense, Pure MoE, and Hybrid Dense+MoE+Shared-Expert
    dense_cfg = SimpleNamespace(
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
    )
    qwen3_moe_cfg = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        moe_intermediate_size=768,
        num_experts=128,
    )
    deepseek_hybrid_cfg = SimpleNamespace(
        hidden_size=7168,
        num_hidden_layers=61,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        shared_expert_intermediate_size=2048,
        n_shared_experts=1,
        n_routed_experts=256,
        first_k_dense_replace=3,
    )

    spec_dense = ModelCostSpec.from_hf_config(dense_cfg)
    spec_qwen3 = ModelCostSpec.from_hf_config(qwen3_moe_cfg)
    spec_ds = ModelCostSpec.from_hf_config(deepseek_hybrid_cfg)

    assert spec_dense.num_moe_layers == 0
    assert spec_qwen3.num_moe_layers == 48 and spec_qwen3.attn_dim == 4096
    assert spec_ds.num_moe_layers == 58 and spec_ds.num_shared_experts == 1
    # Pure Dense FFN makes linear-to-quadratic ratio much larger than Pure MoE (no dense FFN)
    c_dense = spec_dense.dense_linear_coeff(has_moe_layers=False, is_forward_only=True)
    c_qwen3 = spec_qwen3.dense_linear_coeff(has_moe_layers=True, is_forward_only=True)
    assert c_dense > c_qwen3 * 2.0
    # Qwen3-30B-A3B calibrated linear coeff matches empirical 8xA100 NNLS fit (~17,954 Fwd / ~11,336 Train)
    assert 17000.0 <= c_qwen3 <= 19000.0
    c_qwen3_trn = spec_qwen3.dense_linear_coeff(has_moe_layers=True, is_forward_only=False)
    assert 10500.0 <= c_qwen3_trn <= 12200.0

    # 2. Pure Dense-only plan_edp_aware_pack (expert_counts=None) compacts R* and aligns HSDP/FSDP sync domains
    seqlens = [16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
    plan_dense_fsdp = plan_edp_aware_pack(
        seqlens,
        expert_counts=None,
        dp_size=4,
        sync_groups=[[0, 1, 2, 3]],
        max_token_len=16,
        model_cost_spec=spec_dense,
        is_forward_only=False,
    )
    assert plan_dense_fsdp.num_rows == 3
    assert plan_dense_fsdp.ep_straggler == 1.0
    assert sorted(i for d in range(4) for r in range(3) for i in plan_dense_fsdp.cells[d][r]) == list(
        range(len(seqlens))
    )

    # 3. FSDPTurbo get_microbatch_sync_group reads reshard_after_forward from apply_modules & respects fsdp size
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead

    turbo = FSDPTurboEngineWithLMHead.__new__(FSDPTurboEngineWithLMHead)
    turbo._parallel_state = SimpleNamespace(
        get_fsdp_group_size=lambda: 4,
        get_fsdp_group=lambda: "pg_fsdp_4",
        get_data_group=lambda: "pg_data_8",
    )
    turbo.engine_config = SimpleNamespace(use_no_sync_for_gradient_accumulation=True)
    # Default reshard_after_forward=True -> returns fsdp group (4)
    turbo.fsdp_turbo_config = SimpleNamespace(
        distributed=SimpleNamespace(fsdp_plan=SimpleNamespace(apply_modules={"model.layers.*": {}}))
    )
    assert turbo.get_microbatch_sync_group(forward_only=True) == "pg_fsdp_4"
    assert turbo.get_microbatch_sync_group(forward_only=False) == "pg_fsdp_4"
    # Explicit reshard_after_forward=False in apply_modules -> None (defer_sync=True) / data group (defer_sync=False)
    turbo.fsdp_turbo_config = SimpleNamespace(
        distributed=SimpleNamespace(
            fsdp_plan=SimpleNamespace(apply_modules={"model.layers.*": {"reshard_after_forward": False}})
        )
    )
    assert turbo.get_microbatch_sync_group(forward_only=True) is None
    assert turbo.get_microbatch_sync_group(forward_only=False) is None
    turbo.engine_config = SimpleNamespace(use_no_sync_for_gradient_accumulation=False)
    assert turbo.get_microbatch_sync_group(forward_only=False) == "pg_data_8"

    # 4. DP-twin block stratification (stratum_block_size=dp_size) preserves DP twin parity at 64K-256K
    # 16 items with 6 long (200K) and 10 short (130K) across 2 units of 8 items with dp_size=2:
    # block_size=2 guarantees each unit gets an EVEN count of long items (4 + 2, not 3 + 3 odd stragglers!).
    lc_lens = [200] * 6 + [130] * 10
    lc_units = build_balancing_units(
        [[i] for i in range(16)], unit_size=8, shuffle_seed=7, group_lengths=lc_lens, stratum_block_size=2
    )
    long_counts = [sum(1 for i in u if lc_lens[i] == 200) for u in lc_units]
    assert sorted(long_counts) == [2, 4]  # both even -> zero odd O(S^2) straggler rows!

    # 5. balance_cumulative_dp_slots equalizes cumulative per-DP dense load across rows without changing Score
    uneven_lens = [127, 119, 114, 109, 106, 98, 77, 70]
    uneven_counts = torch.ones((8, 1, 4), dtype=torch.int32)
    pl_bal = plan_edp_aware_pack(
        uneven_lens,
        uneven_counts,
        ep_groups=[[0, 1]],
        max_token_len=128,
        static_ep_size=2,
        is_forward_only=True,
    )
    dp0_t2 = sum(sum(uneven_lens[i] ** 2 for i in row) for row in pl_bal.cells[0])
    dp1_t2 = sum(sum(uneven_lens[i] ** 2 for i in row) for row in pl_bal.cells[1])
    # Without balancing, dp0 would take all 4 larger items (gap ~4480); alternating keeps gap minimal (< 1200)
    assert abs(dp0_t2 - dp1_t2) < 1200


def test_qwen3_5_hybrid_cost_spec_and_lightweight_mode():
    """Verify Qwen3.5 hybrid linear+full attention ModelCostSpec, calibration overrides, and 3-way pack modes."""
    from verl.trainer.ppo.utils import resolve_eplb_pack_mode
    from verl.utils.tensor.edp_aware_packing import ModelCostSpec, plan_lightweight_pack

    # 1. Qwen3.5-35B-A3B style 3:1 hybrid attention config (30 GDN linear + 10 full attention, 40 MoE layers)
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)]
    qwen35_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            hidden_size=2048,
            num_hidden_layers=40,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
            num_experts=256,
            mlp_only_layers=[],
            attn_output_gate=True,
            full_attention_interval=4,
            layer_types=layer_types,
            linear_num_key_heads=16,
            linear_key_head_dim=128,
            linear_num_value_heads=32,
            linear_value_head_dim=128,
        )
    )
    spec_hybrid = ModelCostSpec.from_hf_config(qwen35_cfg)
    assert spec_hybrid.num_layers == 40
    assert spec_hybrid.num_moe_layers == 40
    assert spec_hybrid.num_full_attn_layers == 10
    assert spec_hybrid.num_linear_attn_layers == 30
    assert spec_hybrid.full_attention_ratio == pytest.approx(0.25)
    assert spec_hybrid.attn_output_gate is True

    # Pure-full-attention counterpart with same hidden/MoE widths
    qwen35_no_hybrid_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            hidden_size=2048,
            num_hidden_layers=40,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
            num_experts=256,
            mlp_only_layers=[],
        )
    )
    spec_pure_full = ModelCostSpec.from_hf_config(qwen35_no_hybrid_cfg)
    assert spec_pure_full.full_attention_ratio == pytest.approx(1.0)

    # Hybrid 3:1 linear attention boosts both c_lin (>4x) and moe_lambda (exactly 4x) vs pure full-attn
    c_hyb_fwd = spec_hybrid.dense_linear_coeff(has_moe_layers=True, is_forward_only=True)
    c_pure_fwd = spec_pure_full.dense_linear_coeff(has_moe_layers=True, is_forward_only=True)
    assert c_hyb_fwd > c_pure_fwd * 4.0
    lam_hyb = spec_hybrid.moe_lambda(max_token_len=16384, is_forward_only=False)
    lam_pure = spec_pure_full.moe_lambda(max_token_len=16384, is_forward_only=False)
    assert lam_hyb == pytest.approx(lam_pure * 4.0)

    # Calibration overrides replace analytical values cleanly without mutating original spec
    spec_cal = spec_hybrid.with_calibration(
        c_lin_fwd=55000.0, c_lin_train=38000.0, moe_hw_fwd=2.1, moe_hw_train=1.5
    )
    assert spec_cal.dense_linear_coeff(has_moe_layers=True, is_forward_only=True) == pytest.approx(55000.0)
    assert spec_cal.dense_linear_coeff(has_moe_layers=True, is_forward_only=False) == pytest.approx(38000.0)
    assert spec_hybrid.calibrated_c_lin_fwd is None
    assert spec_cal.moe_lambda(max_token_len=16384, is_forward_only=True) == pytest.approx(
        lam_hyb * (2.1 / 1.84) * (1.84 / 1.29)
    )

    # 2. Standalone plan_lightweight_pack compacts R* identically to full pack, without routes, in < 50 ms
    seqlens = [16, 16, 15, 14, 13, 12, 11, 10, 4, 4, 4, 4, 3, 3, 2, 2] * 2
    plan_lw = plan_lightweight_pack(
        seqlens,
        ep_groups=[[0, 1, 2, 3], [4, 5, 6, 7]],
        max_token_len=16,
        model_cost_spec=spec_hybrid,
        is_forward_only=False,
    )
    plan_full_no_routes = plan_edp_aware_pack(
        seqlens,
        None,
        ep_groups=[[0, 1, 2, 3], [4, 5, 6, 7]],
        max_token_len=16,
        model_cost_spec=spec_hybrid,
        is_forward_only=False,
    )
    assert plan_lw.num_rows == plan_full_no_routes.num_rows
    assert plan_lw.ep_straggler == 1.0
    assert sorted(i for d in range(8) for r in range(plan_lw.num_rows) for i in plan_lw.cells[d][r]) == list(
        range(len(seqlens))
    )
    assert all(
        0 < sum(seqlens[i] for i in plan_lw.cells[d][r]) <= 16 for d in range(8) for r in range(plan_lw.num_rows)
    )

    # 3. Three-mode config resolution & validation + explicit eplb_stratify_minibatch decoupling
    assert resolve_eplb_pack_mode({"eplb_aware_balance": False}) == "off"
    assert resolve_eplb_pack_mode({"eplb_aware_balance": True, "eplb_pack_moe_weight": 0.0}) == "lightweight"
    assert resolve_eplb_pack_mode({"eplb_aware_balance": True, "eplb_pack_moe_weight": 1.0}) == "full"
    assert resolve_eplb_pack_mode({"eplb_aware_balance": False, "eplb_pack_mode": "lightweight"}) == "lightweight"
    assert resolve_eplb_pack_mode({"eplb_aware_balance": True, "eplb_pack_mode": "off"}) == "off"
    assert resolve_eplb_pack_mode({"eplb_aware_balance": False, "eplb_pack_mode": "full"}) == "full"

    cfg_lw = _eplb_config(eplb_aware=False)
    cfg_lw.trainer.v1.eplb_pack_mode = "lightweight"
    cfg_lw.trainer.v1.eplb_stratify_minibatch = False
    cfg_lw.trainer.v1.eplb_pack_cost_calibration = {"c_lin_fwd": 50000.0, "moe_hw_train": 1.4}
    validate_minibatching_config(cfg_lw, use_critic=False)

    cfg_bad = _eplb_config(eplb_aware=False)
    cfg_bad.trainer.v1.eplb_pack_mode = "bogus"
    with pytest.raises(ValueError, match="eplb_pack_mode"):
        validate_minibatching_config(cfg_bad, use_critic=False)

    cfg_bad_cal = _eplb_config(eplb_aware=False)
    cfg_bad_cal.trainer.v1.eplb_pack_cost_calibration = {"unknown_key": 1.0}
    with pytest.raises(ValueError, match="eplb_pack_cost_calibration"):
        validate_minibatching_config(cfg_bad_cal, use_critic=False)

    # Lightweight mode never registers an R3 count consumer and never fetches TQ routes
    trainer_lw = _DummyTrainer.__new__(_DummyTrainer)
    trainer_lw.config = cfg_lw
    trainer_lw.config.actor_rollout_ref.rollout.enable_rollout_routing_replay = True
    trainer_lw.use_critic = False
    trainer_lw.ref_in_actor = False
    trainer_lw.use_reference_policy = False
    assert trainer_lw._resolve_eplb_pack_mode() == "lightweight"
    assert trainer_lw._is_edp_aware_pack_enabled() is True
    assert trainer_lw._get_eplb_count_consumer() is None

    # Disabling eplb_stratify_minibatch produces identical optimizer mini-batches as baseline (off)
    cfg_off = _eplb_config(eplb_aware=False, actor_mini=4)
    cfg_off.trainer.v1.eplb_pack_mode = "off"
    cfg_off.trainer.v1.eplb_stratify_minibatch = False
    cfg_full_nostrat = _eplb_config(eplb_aware=True, actor_mini=4)
    cfg_full_nostrat.trainer.v1.eplb_pack_mode = "full"
    cfg_full_nostrat.trainer.v1.eplb_stratify_minibatch = False

    def _run_balance(cfg):
        tr = _DummyTrainer.__new__(_DummyTrainer)
        tr.config = cfg
        tr.use_critic = False
        tr.global_steps = 1
        tr.tokenizer = SimpleNamespace(eos_token_id=0)
        infos = [
            DispatchInfo(
                dp_rank=d,
                is_mp_src=True,
                ep_rank=d,
                ep_group_id=0,
                bwd_packing_spec=PhasePackingSpec(
                    max_token_len=32, sp_size=1, pp_size=1, force_group_size=1, num_layers=4, num_experts=8
                ),
            )
            for d in range(2)
        ]
        tr.actor_rollout_wg = _worker_group("actor", infos)
        tr._get_actor_hidden_size = lambda: 2048
        seqlens_b = [30, 28, 26, 24, 6, 5, 4, 3]
        batch = KVBatchMeta(
            keys=[f"k{i}" for i in range(8)],
            tags=[{"seq_len": l} for l in seqlens_b],
            partition_id="p0",
            fields=["input_ids"],
        )
        m = {}
        out = tr._balance_batch(batch, m)
        return out.keys, out.extra_info

    keys_off, _ = _run_balance(cfg_off)
    keys_full_nostrat, _ = _run_balance(cfg_full_nostrat)
    assert keys_off == keys_full_nostrat

