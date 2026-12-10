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
"""Route-count storage contract, including an actual Ray / TQ SimpleStorage round trip."""

import asyncio
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.single_controller.base.worker import DispatchInfo
from verl.trainer.ppo.v1 import agent_loop_tq, streaming_dataloader
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.tensor.phase_packing import PhasePackingSpec
from verl.utils.tensor.seqlen_balancing import (
    EPLB_COUNTS_FIELD,
    EPLB_ROUTE_TAG,
    EplbCountConsumer,
    compute_trajectory_expert_counts,
    eplb_route_tag,
)
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict
from verl.workers.engine.veomni.utils.router_replay import VeOmniRouterReplay


def _registered_trainer(updates=None, *, dp=(0, 1), ep=(0, 0), specs=None):
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"eplb_aware_balance": True, "trainer_mode": "sync", "sampler": {}}},
            "algorithm": {},
            "actor_rollout_ref": {
                "actor": {},
                "model": {},
                "rollout": {"enable_rollout_routing_replay": True},
            },
        }
    )
    for k, v in (updates or {}).items():
        OmegaConf.update(config, k, v)
    if specs is None:
        specs = [
            PhasePackingSpec(max_token_len=32, replay_r3=True, num_layers=2, num_experts=4, pp_layer_splits=((0, 1),))
        ] * len(dp)
    infos = [
        DispatchInfo(rank, True, group, fwd_packing_spec=s, bwd_packing_spec=s)
        for rank, group, s in zip(dp, ep, specs, strict=True)
    ]
    return SimpleNamespace(
        config=config,
        actor_rollout_wg=SimpleNamespace(_dispatch_info={"actor": infos}),
        use_critic=False,
        ref_in_actor=False,
        use_reference_policy=False,
        _get_worker_ep_groups=PPOTrainer._get_worker_ep_groups,
        _get_worker_ep_size=PPOTrainer._get_worker_ep_size,
        _get_mini_batch_mode=lambda: "fixed_trajectory",
    )


def _consumer(*args, **kwargs):
    return PPOTrainer._get_eplb_count_consumer(_registered_trainer(*args, **kwargs))


def _worker():
    cls = agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(cls)
    worker.model_config = SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=2, num_experts=4))
    worker.set_eplb_count_consumer(_consumer())
    worker._compute_score = AsyncMock()
    worker._compute_teacher_logprobs = AsyncMock()
    worker._compute_multi_modal_inputs = lambda *args: {}
    worker._compute_position_ids = lambda ids, *args: torch.arange(ids.size(-1)).unsqueeze(0)
    return worker


def _output(expert, layers=2):
    kwargs = {} if expert is None else {"routed_experts": np.full((3, layers, 1), expert, dtype=np.int16)}
    return AgentLoopOutput(
        prompt_ids=[1, 2], response_ids=[3, 4], response_mask=[1, 1], metrics=AgentLoopMetrics(), **kwargs
    )


def _write(worker, outputs, validate=False):
    uid = uuid.uuid4().hex
    asyncio.run(worker._agent_loop_postprocess(outputs, validate, uid=uid, session_id=0, global_steps=1))
    return [agent_loop_tq.tq_schema.trajectory_key(uid, 0, i) for i in range(len(outputs))]


def _fetch(batch, **kwargs):
    trainer = SimpleNamespace(_warn_eplb_balance_once=Mock())
    return PPOTrainer._fetch_eplb_expert_counts(trainer, batch, **kwargs)


def _tag():
    return {EPLB_ROUTE_TAG: eplb_route_tag(2, 4)}


def _batch(*tags):
    return KVBatchMeta(keys=[str(i) for i in range(len(tags))], tags=list(tags), partition_id="test")


@pytest.mark.parametrize(
    "updates,validate",
    [
        ({}, True),
        ({"trainer.v1.eplb_aware_balance": False}, False),
        ({"trainer.v1.eplb_trainer_mode": "micro_step"}, False),
        ({"trainer.v1.eplb_pack_moe_weight": 0}, False),
        ({"trainer.val_only": True}, False),
        ({"actor_rollout_ref.rollout.enable_rollout_routing_replay": False}, False),
        ({"algorithm.rollout_correction.bypass_mode": True, "trainer.critic_warmup": 5}, False),
        (
            {
                "algorithm.rollout_correction.bypass_mode": True,
                "actor_rollout_ref.actor.shuffle": True,
                "actor_rollout_ref.actor.ppo_epochs": 2,
            },
            False,
        ),
    ],
)
def test_no_consumer_does_not_compute_or_publish_counts(monkeypatch, updates, validate):
    worker = _worker()
    worker._eplb_count_consumer = _consumer(updates)
    worker._actor_replay_counts = Mock(side_effect=AssertionError("unexpected histogram"))
    put = AsyncMock()
    monkeypatch.setattr(tq, "async_kv_batch_put", put)
    _write(worker, [_output(1)], validate)
    fields = put.await_args.kwargs["fields"]
    assert EPLB_COUNTS_FIELD not in fields.keys()
    assert EPLB_ROUTE_TAG not in put.await_args.kwargs["tags"][0]
    assert "routed_experts" in fields.keys()  # replay/metrics are not disabled by the counts gate


def test_mixed_outputs_only_tag_compatible_routes(monkeypatch):
    worker = _worker()
    put = AsyncMock()
    monkeypatch.setattr(tq, "async_kv_batch_put", put)
    keys = _write(worker, [_output(2), _output(None), _output(1, layers=1), _output(4)])
    rows = {
        key: (call.kwargs["fields"][i], call.kwargs["tags"][i])
        for call in put.await_args_list
        for i, key in enumerate(call.kwargs["keys"])
    }
    fields, tag = rows[keys[0]]
    assert tag[EPLB_ROUTE_TAG] == eplb_route_tag(2, 4)
    assert fields[EPLB_COUNTS_FIELD].tolist() == [[0, 0, 3, 0], [0, 0, 3, 0]]
    for key in keys[1:]:
        fields, tag = rows[key]
        assert EPLB_COUNTS_FIELD not in fields.keys()
        assert EPLB_ROUTE_TAG not in tag


@pytest.mark.parametrize("registered_shape", [None, (2, 5), (1, 4)])
def test_missing_or_different_live_actor_spec_skips_histogram(monkeypatch, registered_shape):
    worker = _worker()
    worker._eplb_count_consumer = EplbCountConsumer(*registered_shape) if registered_shape else None
    monkeypatch.setattr(agent_loop_tq, "compute_trajectory_expert_counts", Mock(side_effect=AssertionError))
    put = AsyncMock()
    monkeypatch.setattr(tq, "async_kv_batch_put", put)
    _write(worker, [_output(2)])
    assert EPLB_COUNTS_FIELD not in put.await_args.kwargs["fields"].keys()


def test_unrepresentable_replay_expert_space_not_advertised_as_counts():
    worker = _worker()
    worker.model_config.hf_config.num_experts = 65536
    worker.set_eplb_count_consumer(EplbCountConsumer(2, 65536))
    assert worker._actor_replay_counts(_output(1)) is None


@pytest.mark.parametrize(
    "runtime",
    [
        {"ep": (None, None)},
        {"ep": (0, 1)},
        {"dp": (0, 0)},
        {"dp": (0, 1, 1, 2), "ep": (0, 0, 1, 1)},
        {"specs": [None, None]},
        {"specs": [PhasePackingSpec(max_token_len=32, replay_r3=True, num_layers=2, num_experts=4)] * 2},
        {"specs": [PhasePackingSpec(max_token_len=32, replay_r3=False, num_layers=2, num_experts=4)] * 2},
        {"specs": [PhasePackingSpec(max_token_len=None, replay_r3=True, num_layers=2, num_experts=4)] * 2},
        {"specs": [PhasePackingSpec(max_token_len=32, replay_r3=True, num_layers=2, num_experts=4), None]},
    ],
)
def test_unusable_registered_actor_never_enables_writer(runtime):
    assert _consumer(**runtime) is None


@pytest.mark.parametrize("kind", ["builtin", "custom-manager", "legacy-sampler"])
def test_trainer_startup_delivers_only_to_compatible_rollout_writers(monkeypatch, kind):
    worker = _worker()
    worker._eplb_count_consumer = None
    install = AsyncMock(side_effect=worker.set_eplb_count_consumer)

    async def init_workers(manager):
        manager.agent_loop_workers = [SimpleNamespace(set_eplb_count_consumer=SimpleNamespace(remote=install))]

    class CustomManager:
        @classmethod
        def create(cls, *, config, llm_client, teacher_client, reward_loop_worker_handles):
            return cls()

    class LegacySampler(streaming_dataloader.StreamingDataloader):
        def init_agent_loop_manager(self, *, llm_client, teacher_client, reward_loop_worker_handles):
            return super().init_agent_loop_manager(
                llm_client=llm_client,
                teacher_client=teacher_client,
                reward_loop_worker_handles=reward_loop_worker_handles,
            )

    trainer = _registered_trainer()
    if kind == "legacy-sampler":
        trainer.config.trainer.v1.sampler.custom_sampler = {"path": "custom.py", "name": "LegacySampler"}
        monkeypatch.setattr(streaming_dataloader, "load_extern_type", lambda *_: LegacySampler)
    elif kind == "custom-manager":
        trainer.config.actor_rollout_ref.rollout.agent = {"agent_loop_manager_class": "custom.Manager"}
        monkeypatch.setattr(streaming_dataloader, "load_class_from_fqn", lambda *_: CustomManager)
    actor = object.__new__(streaming_dataloader.resolve_streaming_dataloader_cls(trainer.config))
    actor.config, actor.train_dataset_size, actor.steps_per_epoch = trainer.config, 32, 4
    trainer._get_eplb_count_consumer = lambda: PPOTrainer._get_eplb_count_consumer(trainer)
    trainer.get_llm_client = trainer.get_teacher_client = trainer.get_reward_handles = lambda: None
    trainer._setup = trainer.on_init_end = trainer.close_dataloaders = lambda: None
    trainer._apply_train_dataloader_info = Mock()
    monkeypatch.setattr(ray, "get", lambda result: result)
    monkeypatch.setattr(agent_loop_tq.AgentLoopManagerTQ, "_init_agent_loop_workers", init_workers)
    PPOTrainer.init(
        trainer, SimpleNamespace(init_agent_loop_manager=SimpleNamespace(remote=actor.init_agent_loop_manager))
    )
    trainer._apply_train_dataloader_info.assert_called_once_with({"train_dataset_size": 32, "steps_per_epoch": 4})
    if kind == "builtin":
        assert worker._eplb_count_consumer == EplbCountConsumer(2, 4)
        install.assert_awaited_once_with(worker._eplb_count_consumer)
    else:
        install.assert_not_called()


def _topk_output(rows):
    output = _output(None)
    output.routed_experts = np.repeat(np.array(rows, dtype=np.int16)[:, None, :], 2, axis=1)
    return output


@pytest.mark.parametrize("bad_row", [[0, 0], [1, 1], [1, 2, 1]])
def test_veomni_native_fallback_is_not_counted_as_recorded_demand(bad_row):
    k = len(bad_row)
    clean = list(range(k))
    output = _topk_output([clean, bad_row, clean])
    target = output.as_dict()["routed_experts"][:, 0].long()
    native = torch.arange(5, 5 + k).expand_as(target)
    replay = VeOmniRouterReplay()
    replay.begin_replay()
    replay.begin_microbatch(targets=[target])
    actual = replay.on_router_forward(torch.nn.Identity(), torch.zeros(4, 10), native)
    assert torch.equal(actual[[0, 2]], target[[0, 2]])
    assert torch.equal(actual[[1, 3]], native[[1, 3]])  # invalid prefix row and as_dict's terminal filler
    assert _worker()._actor_replay_counts(output) is None


def test_predictor_prefix_not_physical_load():
    worker = _worker()
    rows = [[0, 2], [1, 2], [2, 1]]
    expected = [[1, 2, 3, 0]] * 2
    for raw in [rows, [*rows, [0, 0]]]:
        assert worker._actor_replay_counts(_topk_output(raw)).tolist() == expected
    assert worker._actor_replay_counts(_topk_output(rows[:-1])) is None  # incomplete causal prefix
    assert worker._actor_replay_counts(_topk_output([*rows, [0, 1]])) is None  # terminal semantics differ
    assert worker._actor_replay_counts(_topk_output([[2], [0], [2]])) is None  # zero singleton lacks coverage evidence
    masked = _topk_output(rows)
    masked.response_mask = [0, 0]
    assert worker._actor_replay_counts(masked) is None


def test_count_chunks_bound_conversions(monkeypatch):
    raw = np.arange(30, dtype=np.uint16).reshape(5, 3, 2) % 4
    raw.setflags(write=False)
    expected = torch.tensor([np.bincount(layer.ravel(), minlength=4).tolist() for layer in raw.transpose(1, 0, 2)])
    seen = []
    convert = torch.as_tensor

    def observe(data):
        seen.append(len(data))
        return convert(data)

    monkeypatch.setattr(torch, "as_tensor", observe)
    result = compute_trajectory_expert_counts(raw, 4, chunk_tokens=2)
    assert seen == [2, 2, 1] and torch.equal(expected, result)


def test_full_decoder_axis_keeps_unrouted_placeholder_layers_zero():
    spec = PhasePackingSpec(
        max_token_len=32, replay_r3=True, num_layers=2, num_experts=4, pp_size=2, pp_layer_splits=((), (1,))
    )
    worker = _worker()
    worker.set_eplb_count_consumer(_consumer(specs=[spec, spec]))
    output = _output(3)
    output.routed_experts[:, 0] = -1  # garbage in a non-router layer must not become demand
    counts = worker._actor_replay_counts(output)
    assert counts.tolist() == [[0, 0, 0, 0], [0, 0, 0, 3]]


@pytest.mark.parametrize("dtype", [np.float16, np.bool_])
def test_no_silent_cast_of_route_ids(dtype):
    with pytest.raises(ValueError, match="integer"):
        compute_trajectory_expert_counts(np.ones((2, 2, 1), dtype=dtype), 4, chunk_tokens=1)


@pytest.mark.parametrize(
    "mutation",
    [
        {"version": "rollout_r3_v1"},
        {"role": "ref"},
        {"expert_axis": "physical_rank"},
        {"layer_axis": "moe_ordinal"},
        {"num_layers": True},
        {"num_experts": 3},
    ],
)
def test_incompatible_window_is_rejected_before_io(monkeypatch, mutation):
    tag = _tag()
    tag[EPLB_ROUTE_TAG].update(mutation)
    monkeypatch.setattr(tq, "kv_batch_get", Mock(side_effect=AssertionError("unexpected TQ read")))
    assert _fetch(_batch(_tag(), tag), num_layers=2, num_experts=4) is None
    assert _fetch(_batch(_tag(), {})) is None  # pre-contract data
    assert _fetch(_batch({"is_padding": True})) is None
    assert _fetch(_batch(_tag()), num_layers=3) is None


def test_old_dense_layout_and_no_stale_cross_batch_cache(monkeypatch):
    values = torch.arange(16, dtype=torch.int64).reshape(2, 2, 4)
    read = Mock(side_effect=[{EPLB_COUNTS_FIELD: values}, {EPLB_COUNTS_FIELD: values.flip(0)}])
    monkeypatch.setattr(tq, "kv_batch_get", read)
    trainer = SimpleNamespace(_warn_eplb_balance_once=Mock())
    batch = _batch(_tag(), _tag())
    assert PPOTrainer._fetch_eplb_expert_counts(trainer, batch) is values
    batch.keys.reverse()
    assert torch.equal(PPOTrainer._fetch_eplb_expert_counts(trainer, batch), values.flip(0))
    assert read.call_args.kwargs["keys"] == ["1", "0"]


def test_missing_rows_and_ragged_expert_width_are_not_partial_results(monkeypatch):
    shapes = [(2, 4), (2, 5)]
    bad_width = torch.nested.as_nested_tensor([torch.ones(s, dtype=torch.int32) for s in shapes], layout=torch.strided)
    for bad in [torch.ones(1, 2, 4, dtype=torch.int32), bad_width]:
        monkeypatch.setattr(tq, "kv_batch_get", Mock(return_value={EPLB_COUNTS_FIELD: bad}))
        assert _fetch(_batch(_tag(), _tag())) is None


@pytest.mark.parametrize("error", [ConnectionError("disconnected"), ValueError("decode failure"), KeyError("socket")])
def test_transport_errors_propagate(monkeypatch, error):
    monkeypatch.setattr(tq, "kv_batch_get", Mock(side_effect=error))
    with pytest.raises(type(error), match=error.args[0]):
        _fetch(_batch(_tag()))


@contextmanager
def _isolated_tq():
    with tempfile.TemporaryDirectory(prefix="ec-ray-") as tmp:
        ray.init(
            address="local",
            _temp_dir=tmp,
            _node_ip_address="127.0.0.1",
            include_dashboard=False,
            num_cpus=3,
            num_gpus=0,
            object_store_memory=100 * 1024**2,
        )
        try:
            tq.init(OmegaConf.create({"backend": {"SimpleStorage": {"num_data_storage_units": 2}}}))
            yield
        finally:
            tq.close()
            ray.shutdown()


def _real_tq_writer_reader_reorder_padding_and_missing():
    keys = _write(_worker(), [_output(1), _output(2), _output(3)])
    tags = tq.kv_list("train")["train"]
    keys = [keys[2], keys[0], keys[1]]
    wire = tq.kv_batch_get(keys, "train", [EPLB_COUNTS_FIELD])[EPLB_COUNTS_FIELD]
    assert wire.is_nested
    expected = torch.stack([torch.nn.functional.one_hot(torch.full((2,), e), 4) * 3 for e in [3, 1, 2]]).int()
    meta = KVBatchMeta(keys=keys, tags=[tags[k] for k in keys], partition_id="train")
    result = _fetch(meta, num_layers=2, num_experts=4)
    assert not result.is_nested and torch.equal(result[[2, 0, 1]], expected[[2, 0, 1]])
    padded = KVBatchMeta(
        keys=[keys[0], "no-stored-pad", *keys[1:]],
        tags=[meta.tags[0], {"is_padding": True}, *meta.tags[1:]],
        partition_id="train",
    )
    assert torch.equal(_fetch(padded), torch.stack([expected[0], torch.zeros_like(expected[0]), *expected[1:]]))
    # One duplicate target goes native on VeOmni. Its replay field survives;
    # neither that row nor a mixed window carries trusted planner counts.
    (bad_key,) = _write(_worker(), [_topk_output([[0, 1], [1, 1], [1, 2]])])
    ready = tq.kv_exists([bad_key], "train")[bad_key]
    assert "routed_experts" in ready and EPLB_COUNTS_FIELD not in ready
    bad_tag = tq.kv_list("train")["train"][bad_key]
    assert EPLB_ROUTE_TAG not in bad_tag
    assert _fetch(KVBatchMeta(keys=[keys[0], bad_key], tags=[meta.tags[0], bad_tag], partition_id="train")) is None
    # Keep provenance on every key but remove one field after publication.
    tq.kv_clear(keys=[keys[1]], partition_id="train", fields=[EPLB_COUNTS_FIELD])
    assert _fetch(meta) is None
    legacy = tq.kv_batch_put(
        keys=["legacy"],
        partition_id=uuid.uuid4().hex,
        tags=[{}],
        fields=list_of_dict_to_tensordict([{EPLB_COUNTS_FIELD: expected[0]}]),
    )
    assert _fetch(legacy) is None  # an old dense write without provenance


def _real_tq_bad_rows():
    cases = [
        [torch.ones(2, 4, dtype=torch.int32), torch.ones(3, 4, dtype=torch.int32)],
        [torch.ones(2, 4), torch.full((2, 4), 1.5)],
        [torch.zeros(2, 4, dtype=torch.int64), torch.full((2, 4), -1)],
        [torch.ones(2, 4, dtype=torch.bool)] * 2,
    ]
    for rows in cases:
        meta = tq.kv_batch_put(
            keys=["a", "b"],
            partition_id=uuid.uuid4().hex,
            tags=[_tag(), _tag()],
            fields=list_of_dict_to_tensordict([{EPLB_COUNTS_FIELD: row} for row in rows]),
        )
        assert _fetch(meta, num_experts=4, num_layers=2) is None


def _run_real_tq():
    with _isolated_tq():
        _real_tq_writer_reader_reorder_padding_and_missing()
        _real_tq_bad_rows()


def test_real_tq_trajectory_storage_contract():
    if version("TransferQueue") != "0.1.12":
        pytest.skip("round-trip regression exercises the pinned TransferQueue 0.1.12 wire format")
    if ray.is_initialized():
        # Never attach to or tear down another suite member's Ray/TQ actors.
        subprocess.run([sys.executable, __file__], check=True, timeout=180)
    else:
        _run_real_tq()


if __name__ == "__main__":
    _run_real_tq()
