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
"""Cold-mesh integration tests from PPO phase selection to the rows consumed by each engine."""

import os
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import BatchMeta, KVBatchMeta

from verl.protocol import BatchData
from verl.single_controller.base.decorator import MAGIC_ATTR
from verl.single_controller.base.worker_group import WorkerGroup
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1 import trainer_base
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.distributed import ray_utils
from verl.utils.misc import transferqueue_utils as tq_bridge
from verl.utils.tensor import tensordict_utils as tu
from verl.workers import engine_workers
from verl.workers.engine import BaseEngine, EngineRegistry, prepacked
from verl.workers.engine.utils import prepare_micro_batches
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

_PLAN_FIELDS = {
    BatchData.DP_CHUNK_SIZES_KEY,
    BatchData.DP_RANK_EXTRA_INFO_KEY,
    "prepacked_plan_required",
    "prepacked_plan_version",
    "prepacked_update_id",
    "prepacked_update_signature",
    "prepacked_update_lengths",
    "prepacked_update_offsets",
    "prepacked_micro_batch_sizes",
    "local_mini_batch_sizes",
    "local_prepacked_micro_batch_sizes",
}


class _ProbeEngine(BaseEngine):
    """CPU engine double. Preparation uses execution defaults, never the controller's published spec."""

    def __init__(self, *, engine_config, model_config, **_):
        self.engine_config, self.model_config = engine_config, model_config
        self.rank = int(os.environ["RANK"])
        self.windows = []
        self.disable_adapter_calls = 0

    def initialize(self):
        self.module = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=8, hidden_size=128))

    def get_phase_packing_specs(self, **_):
        c = self.engine_config
        specs = self._build_phase_packing_specs(
            sp_size=c.sp, pp_size=c.pp, num_batches_divided_by=c.divisor, min_num_micro_batch=c.min_rows
        )
        return tuple(replace(s, force_group_size=c.group_size) for s in specs)

    def get_data_parallel_rank(self):
        return self.rank % 2

    def get_data_parallel_size(self):
        return 2

    def get_data_parallel_group(self):
        return None

    def is_mp_src_rank(self):
        return self.rank < 2

    def is_mp_src_rank_with_outputs(self):
        return self.rank // 2 == self.engine_config.pp - 1

    def disable_adapter(self):
        self.disable_adapter_calls += 1
        return nullcontext()

    def forward_backward_batch(self, data, loss_function=None, forward_only=False):
        c = self.engine_config
        tu.assign_non_tensor_data(data, "sp_size", c.sp)
        if c.group_size != 1:
            tu.assign_non_tensor_data(data, "force_group_size", c.group_size)
        rows, _ = prepare_micro_batches(data, num_batches_divided_by=c.divisor, min_num_micro_batch=c.min_rows)
        self.windows.append(
            (
                tu.get_non_tensor_data(data, "prepacked_plan_required", None),
                [row["sample_id"].tolist() for row in rows],
            )
        )
        return {"metrics": {}, "model_output": {}}

    def train_mode(self, **kwargs):
        return nullcontext()

    eval_mode = train_mode

    def optimizer_zero_grad(self):
        pass

    def optimizer_step(self):
        pass

    def lr_scheduler_step(self):
        pass


class _WorkersPrepared(Exception):
    """Stop at the tested boundary, before trainer metric calculation / log-prob writeback."""


class _AtUpdateVote(Exception):
    """Suspend a simulated rank at the numeric MAX vote, before it can enter train_mode."""


class _LocalGroup(WorkerGroup):
    def __init__(self, role, config, monkeypatch):
        super().__init__(resource_pool=None)
        pp = config.ref.engine.pp if role == Role.RefPolicy else config.actor.engine.pp
        monkeypatch.setenv("WORLD_SIZE", str(pp * 2))
        for rank in range(pp * 2):
            monkeypatch.setenv("RANK", str(rank))
            worker = ActorRolloutRefWorker(config=deepcopy(config), role=str(role))
            worker.init_model()  # TrainingWorker registers "train"; init_model must publish under its outer role.
            self._workers.append(worker)
        self.rpc = None

    def _query_dispatch_info(self, mesh_name):
        return [w._query_dispatch_info(mesh_name) for w in self._workers]

    def dispatch(self, name, batch):
        self.rpc = (name, batch)
        method = getattr(ActorRolloutRefWorker, name)
        dispatch = getattr(method, MAGIC_ATTR)["dispatch_mode"]["dispatch_fn"]
        (shards,), _ = dispatch(self, batch)
        ranks = list(zip(self._workers, shards, strict=True))
        with pytest.MonkeyPatch.context() as patch:
            if name == "update_actor" and "prepacked_plan_required" in batch.extra_info:
                # First reach the collective on every physical rank; don't synthesize peers from one DP shard.
                def suspend(status):
                    raise _AtUpdateVote(status)

                patch.setattr(prepacked, "_vote_max", suspend)
                reports = []
                for worker, shard in ranks:
                    with pytest.raises(_AtUpdateVote) as pending:
                        worker.update_actor(shard)
                    reports.append(pending.value.args[0])

                local_reports = iter(reports)
                assert all(len(status) == 3 for status in reports)
                reduced = list(map(max, zip(*reports, strict=True)))

                def vote(status):
                    assert status == next(local_reports)
                    return reduced

                patch.setattr(prepacked, "_vote_max", vote)
            for worker, shard in ranks:
                getattr(worker, name)(shard)
        raise _WorkersPrepared

    def compute_ref_log_prob(self, batch):
        self.dispatch("compute_ref_log_prob", batch)

    def compute_log_prob(self, batch):
        self.dispatch("compute_log_prob", batch)

    def update_actor(self, batch):
        self.dispatch("update_actor", batch)

    @property
    def engines(self):
        role = "ref" if self.rpc[0] == "compute_ref_log_prob" else "actor"
        return [getattr(worker, role).engine for worker in self._workers]


class _Trainer(PPOTrainer):
    def on_sample_end(self, sample):
        raise NotImplementedError

    def on_step_end(self):
        raise NotImplementedError


@pytest.fixture
def cluster(monkeypatch):
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setattr(EngineRegistry, "new", _ProbeEngine)
    monkeypatch.setattr(engine_workers, "initialize_global_process_group_ray", lambda **_: None)
    monkeypatch.setattr(engine_workers, "set_numa_affinity", lambda: None)
    monkeypatch.setattr(engine_workers, "aggressive_empty_cache", lambda **_: None)
    monkeypatch.setattr(engine_workers, "omega_conf_to_dataclass", lambda cfg, **_: deepcopy(cfg) if cfg else None)
    monkeypatch.setattr(engine_workers.CheckpointEngineRegistry, "new", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers, "dispatch_rollout_weight_quantizer", lambda **_: None)
    monkeypatch.setattr(engine_workers, "init_device_mesh", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers, "get_rollout_class", lambda *args: SimpleNamespace)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: int(os.environ["RANK"]))
    # train_mini_batch gathers token counts for MFU; no distributed metrics or optimizer is under test.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda dst, value, group: dst.__setitem__(0, value))
    monkeypatch.setattr(TrainingWorker, "_postprocess_output", lambda *a, **kw: tu.get_tensordict({}, {"metrics": {}}))
    monkeypatch.setattr(ray_utils, "parallel_put", lambda shards, **_: shards)

    # Mock only storage I/O: production BatchData.chunk and TQ bridge propagate rank-local and common metadata.
    lengths = {}

    async def retrieve(keys, partition_id, create):
        return BatchMeta(global_indexes=[int(k) for k in keys], partition_ids=[partition_id] * len(keys))

    async def read(meta):
        ids = meta.global_indexes
        tokens = tu.nested_tensor_from_tensor_list([torch.full((lengths[i],), i) for i in ids])
        return TensorDict({"input_ids": tokens, "sample_id": torch.tensor(ids)}, batch_size=[len(ids)])

    client = SimpleNamespace(async_kv_retrieve_meta=retrieve, async_get_data=read)
    monkeypatch.setattr(tq_bridge, "TQ_INITIALIZED", True)
    monkeypatch.setattr(tq_bridge.tq, "get_client", lambda: client)

    def create(
        *, actor_dynamic=True, ref_dynamic=True, lora=False, colocated=False, pp=1, group_size=1, seq_lens=(4,) * 16
    ):
        n = len(seq_lens)
        lengths.update(enumerate(seq_lens))
        actor_engine = dict(
            strategy="cpu",
            forward_only=False,
            sp=2,
            pp=pp,
            divisor=4 if pp == 4 else 1,
            min_rows=pp,
            group_size=group_size,
            max_token_len_per_gpu=None,
        )
        cfg = OmegaConf.create(
            {
                "trainer": {"v1": {"eplb_aware_balance": True}, "critic_warmup": 0},
                "actor_rollout_ref": {
                    "model": {"lora_rank": 1 if lora else 0, "lora": {}},
                    "actor": {
                        "engine": actor_engine,
                        "optim": {},
                        "checkpoint": {},
                        "strategy": "cpu",
                        "use_dynamic_bsz": actor_dynamic,
                        "ppo_max_token_len_per_gpu": 4,
                        "ppo_micro_batch_size_per_gpu": 1,
                        "ppo_mini_batch_size": n // 2,
                        "policy_loss": {},
                        "shuffle": False,
                        "ppo_epochs": 1,
                        "entropy_coeff": 0.0,
                        "calculate_entropy": False,
                        # The launch config is NOT the worker's effective SP or the VPP schedule divisor.
                        "megatron": {
                            "context_parallel_size": 8,
                            "pipeline_model_parallel_size": pp,
                            "virtual_pipeline_model_parallel_size": 2 if pp == 4 else None,
                        },
                    },
                    "ref": {
                        "engine": {
                            **actor_engine,
                            "forward_only": True,
                            "sp": 1,
                            "pp": 1,
                            "divisor": 1,
                            "min_rows": 1,
                            "group_size": 1,
                        },
                        "optim": {},
                        "checkpoint": {},
                        "log_prob_use_dynamic_bsz": ref_dynamic,
                        "log_prob_max_token_len_per_gpu": 4,
                        "log_prob_micro_batch_size_per_gpu": 1,
                    },
                    "rollout": {
                        "name": "cpu",
                        "mode": "async",
                        "load_format": "dummy",
                        "tensor_model_parallel_size": 1,
                        "data_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                        "n": 1,
                        "temperature": 1.0,
                        "log_prob_use_dynamic_bsz": actor_dynamic,
                        "log_prob_max_token_len_per_gpu": 8,
                        "log_prob_micro_batch_size_per_gpu": 1,
                        "checkpoint_engine": {
                            "backend": "cpu",
                            "update_weights_bucket_megabytes": 1,
                            "engine_kwargs": {},
                            "custom_backend_module": None,
                        },
                    },
                },
                "algorithm": {},
            }
        )
        trainer = _Trainer.__new__(_Trainer)
        trainer.config, trainer.global_steps, trainer.local_trigger_step = cfg, 1, 0
        trainer.use_reference_policy, trainer.ref_in_actor, trainer.use_critic = True, lora, False
        trainer.tokenizer = SimpleNamespace(eos_token_id=0)
        actor_role = Role.ActorRollout if lora else Role.ActorRolloutRef if colocated else Role.Actor
        trainer.actor_rollout_wg = _LocalGroup(actor_role, cfg.actor_rollout_ref, monkeypatch)
        if colocated or lora:
            trainer.ref_policy_wg = trainer.actor_rollout_wg
        else:
            trainer.ref_policy_wg = _LocalGroup(Role.RefPolicy, cfg.actor_rollout_ref, monkeypatch)
        batch = KVBatchMeta(
            partition_id="train", keys=list(map(str, range(n))), tags=[{"seq_len": s} for s in seq_lens], extra_info={}
        )
        return trainer, batch

    return create


def _run(entry, batch):
    keys, tags = list(batch.keys), deepcopy(batch.tags)
    with pytest.raises(_WorkersPrepared):
        entry(batch, metrics={})
    assert (batch.keys, batch.tags) == (keys, tags)
    assert _PLAN_FIELDS.isdisjoint(batch.extra_info)


def _check(group, batch, *, name, marked, rows, expected_windows=None):
    method, wire = group.rpc
    assert method == name
    if marked:
        assert wire is not batch
        assert wire.extra_info["prepacked_plan_required"] is True
        assert "prepacked_plan_version" not in wire.extra_info
        start = 0
        for dp, (count, meta) in enumerate(
            zip(
                wire.extra_info[BatchData.DP_CHUNK_SIZES_KEY],
                wire.extra_info[BatchData.DP_RANK_EXTRA_INFO_KEY],
                strict=True,
            )
        ):
            assert meta["prepacked_plan_version"] == (2 if name == "update_actor" else 1)
            actual = [cells for _, cells in group.engines[dp].windows]
            declared = (
                meta["local_prepacked_micro_batch_sizes"]
                if name == "update_actor"
                else [meta["prepacked_micro_batch_sizes"]]
            )
            assert [[len(row) for row in cells] for cells in actual] == declared
            assert [i for cells in actual for row in cells for i in row] == list(
                map(int, wire.keys[start : start + count])
            )
            start += count
        assert start == len(batch)
    else:
        assert wire.keys == batch.keys
        assert _PLAN_FIELDS.isdisjoint(wire.extra_info)
    expected_windows = expected_windows or [list(map(int, batch.keys))]
    engines = group.engines
    for engine in engines:
        assert len(engine.windows) == len(expected_windows)
        for marker, cells in engine.windows:
            assert marker is (True if marked else None)
            assert cells and all(cells)
            if rows is not None:
                assert len(cells) == rows
    for r in range(0, len(engines), 2):
        for i, expected in enumerate(expected_windows):
            cells = [engines[d].windows[i][1] for d in (r, r + 1)]
            assert sorted(key for rank in cells for row in rank for key in row) == sorted(expected)
            if r:
                # All physical PP stages of a logical DP rank receive the same cells in execution order.
                assert cells == [engines[d].windows[i][1] for d in (0, 1)]


@pytest.mark.parametrize(
    "actor_dynamic,ref_dynamic,colocated", [(True, True, False), (False, True, True), (True, False, True)]
)
def test_non_lora_ref_uses_its_registered_mesh_and_phase(cluster, actor_dynamic, ref_dynamic, colocated):
    trainer, batch = cluster(actor_dynamic=actor_dynamic, ref_dynamic=ref_dynamic, colocated=colocated)
    _run(trainer._compute_ref_log_prob, batch)
    _check(trainer.ref_policy_wg, batch, name="compute_ref_log_prob", marked=ref_dynamic, rows=8)
    assert "ref" in trainer.ref_policy_wg._dispatch_info
    assert all(not w.actor.engine.windows for w in trainer.actor_rollout_wg._workers)

    _run(trainer._compute_old_log_prob, batch)
    _check(
        trainer.actor_rollout_wg, batch, name="compute_log_prob", marked=actor_dynamic, rows=2 if actor_dynamic else 8
    )


def test_lora_ref_uses_actor_inference_not_ref_or_actor_training_cap(cluster):
    trainer, batch = cluster(lora=True, ref_dynamic=False)
    _run(trainer._compute_ref_log_prob, batch)
    group = trainer.actor_rollout_wg
    _check(group, batch, name="compute_log_prob", marked=True, rows=2)
    assert all(engine.disable_adapter_calls == 1 for engine in group.engines)
    assert set(group._dispatch_info) == {"actor"}


def _balanced_update(trainer, batch):
    batch = trainer._balance_batch(batch, metrics={})
    # Each legacy DP shard contains half of each optimizer window in order.
    quarter = len(batch) // 4
    ids = list(map(int, batch.keys))
    dp0, dp1 = ids[: 2 * quarter], ids[2 * quarter :]
    windows = [dp0[:quarter] + dp1[:quarter], dp0[quarter:] + dp1[quarter:]]
    return batch, windows


@pytest.mark.parametrize("enabled", [True, False], ids=["scheduled", "legacy"])
def test_pp4_vpp2_divisor4_reaches_every_stage_in_infer_and_update(cluster, enabled):
    # Both phases need >=5 rows before rounding (40 samples at cap 16; 20/window at cap 8).
    # Using VPP=2 gives 6; the real divisor=4 requires 8, even with min_rows=4.
    trainer, batch = cluster(pp=4, seq_lens=(4,) * 40)
    trainer.config.trainer.v1.eplb_aware_balance = enabled
    group = trainer.actor_rollout_wg
    _run(trainer._compute_old_log_prob, batch)
    _check(group, batch, name="compute_log_prob", marked=enabled, rows=8)
    for engine in group.engines:
        engine.windows.clear()
    batch, windows = _balanced_update(trainer, batch)
    _run(trainer._update_actor, batch)
    _check(group, batch, name="update_actor", marked=enabled, rows=8, expected_windows=windows)


@pytest.mark.parametrize("report", ["old_worker", "different_cap", "different_divisor", "different_model"])
def test_one_unusable_forward_report_never_partially_schedules_a_phase(cluster, monkeypatch, report):
    trainer, batch = cluster(pp=4, seq_lens=(4,) * 24)
    group = trainer.actor_rollout_wg
    worker = group._workers[-1]  # Same dp_rank as an earlier worker, but not an MP source.
    info = worker._query_dispatch_info("actor")
    if report == "old_worker":
        # The pre-packing DispatchInfo carried exactly these two attributes.
        replacement = SimpleNamespace(dp_rank=info.dp_rank, is_mp_src=info.is_mp_src)
    else:
        delta = {
            "different_cap": {"max_token_len": 32},
            "different_divisor": {"num_batches_divided_by": 2},
            "different_model": {"model_cost_spec": replace(info.fwd_packing_spec.model_cost_spec, hidden_size=256)},
        }[report]
        replacement = replace(info, fwd_packing_spec=replace(info.fwd_packing_spec, **delta))
    monkeypatch.setattr(worker, "_query_dispatch_info", lambda mesh: replacement)
    _run(trainer._compute_old_log_prob, batch)
    _check(group, batch, name="compute_log_prob", marked=False, rows=4)
    for engine in group.engines:
        engine.windows.clear()
    batch, windows = _balanced_update(trainer, batch)
    _run(trainer._update_actor, batch)
    _check(group, batch, name="update_actor", marked=report != "old_worker", rows=4, expected_windows=windows)


@pytest.mark.parametrize("damage", ["duplicate", "outside_window", "unequal_rows", "over_cap"])
def test_bad_second_window_falls_back_before_any_rank_executes(cluster, monkeypatch, damage):
    trainer, batch = cluster()
    batch, windows = _balanced_update(trainer, batch)
    plan = trainer_base.plan_edp_aware_pack
    calls = []

    def corrupt(*args, **kwargs):
        result = plan(*args, **kwargs)
        calls.append(result)
        if len(calls) == 2:
            left, right = result.cells
            if damage == "duplicate":
                left[0][0] = right[0][0]
            elif damage == "outside_window":
                left[0][0] = len(windows[1])  # In the global batch but not in this window.
            elif damage == "unequal_rows":
                right.append([right[0].pop()])  # Still exact coverage, positive cells, legal token counts.
            else:
                left[0].append(right[0].pop())  # Still exact coverage, but three 4-token samples exceed cap=8.
        return result

    monkeypatch.setattr(trainer_base, "plan_edp_aware_pack", corrupt)
    _run(trainer._update_actor, batch)
    assert len(calls) == 2
    _check(trainer.actor_rollout_wg, batch, name="update_actor", marked=False, rows=2, expected_windows=windows)


def test_stale_worker_update_protocol_falls_back_before_dispatch(cluster, monkeypatch):
    trainer, batch = cluster()
    group = trainer.actor_rollout_wg
    worker = group._workers[-1]
    info = worker._query_dispatch_info("actor")
    old = replace(info.bwd_packing_spec)
    object.__delattr__(old, "update_plan_version")  # snapshot from a v1 worker
    monkeypatch.setattr(worker, "_query_dispatch_info", lambda mesh: replace(info, bwd_packing_spec=old))
    _run(trainer._compute_old_log_prob, batch)
    _check(group, batch, name="compute_log_prob", marked=True, rows=2)
    for engine in group.engines:
        engine.windows.clear()
    batch, windows = _balanced_update(trainer, batch)
    _run(trainer._update_actor, batch)
    _check(group, batch, name="update_actor", marked=False, rows=2, expected_windows=windows)


@pytest.mark.parametrize("source", ["worker_contract", "batch_metadata"])
def test_force_group_size_keeps_original_pairs_at_worker_prepare(cluster, source):
    trainer, batch = cluster(group_size=2 if source == "worker_contract" else 1, seq_lens=(7, 1, 2, 6) * 4)
    if source == "batch_metadata":
        batch.extra_info["force_group_size"] = 2
    _run(trainer._compute_old_log_prob, batch)
    group = trainer.actor_rollout_wg
    # Group-aware scheduling or a uniform legacy fallback is valid; divisible sizes alone are not.
    _check(
        group, batch, name="compute_log_prob", marked="prepacked_plan_required" in group.rpc[1].extra_info, rows=None
    )
    for engine in group.engines:
        for row in engine.windows[0][1]:
            assert len(row) % 2 == 0
            assert all(i % 2 == 0 and j == i + 1 for i, j in zip(row[::2], row[1::2], strict=True))
