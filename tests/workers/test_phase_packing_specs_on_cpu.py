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

"""Engine-published contracts, without starting Ray or allocating model weights."""

import pickle
import sys
from contextlib import nullcontext
from dataclasses import FrozenInstanceError, replace
from functools import wraps
from types import FunctionType, SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.single_controller.base import Worker
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.phase_packing import PhasePackingSpec
from verl.workers.engine.base import BaseEngine
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
from verl.workers.engine_workers import TrainingWorker


def _bare_engine(cls, **overrides):
    engine = cls.__new__(cls)
    config = dict(
        use_dynamic_bsz=True,
        infer_max_token_len_per_gpu=9,
        max_token_len_per_gpu=5,
        infer_micro_batch_size_per_gpu=None,
        micro_batch_size_per_gpu=None,
        use_fused_kernels=False,
        forward_only=False,
    )
    engine.engine_config = SimpleNamespace(**(config | overrides))
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=7, hidden_size=128))
    return engine


def test_reset_renames_actor_and_ref_contracts_and_matches_execution(monkeypatch):
    from verl.workers.engine.fsdp import transformer_impl

    for key, value in dict(RANK="0", WORLD_SIZE="1", MASTER_ADDR="localhost", MASTER_PORT="12345").items():
        monkeypatch.setenv(key, value)
    outer = Worker()

    def worker_for_role(sp, infer_cap, dynamic, hidden):
        worker = TrainingWorker.__new__(TrainingWorker)
        Worker.__init__(worker)
        worker._register_dispatch_collect_info(
            "train", dp_rank=0, is_collect=True, node_id="host", ep_rank=0, ep_group_id=3, bwd_sync_group_id=4
        )
        engine = _bare_engine(FSDPTurboEngineWithLMHead, use_dynamic_bsz=dynamic, infer_max_token_len_per_gpu=infer_cap)
        worker.engine, worker.engine_config = engine, engine.engine_config
        worker.model_config = {}
        worker.loss_fn = lambda: None
        engine.ulysses_sequence_parallel_size = 1  # before Turbo initializes its CP state
        engine._parallel_state = SimpleNamespace(get_cp_group_size=lambda: sp, get_cp_group=lambda: None)

        def initialize():
            engine.ulysses_sequence_parallel_size = 1
            engine._process_cp_config()
            engine.module = SimpleNamespace(
                config=SimpleNamespace(
                    text_config=SimpleNamespace(num_hidden_layers=5, num_experts=8, hidden_size=hidden)
                )
            )

        monkeypatch.setattr(engine, "initialize", initialize)
        assert worker._query_dispatch_info("train").fwd_packing_spec is None
        return worker

    actor = worker_for_role(4, 9, True, 384)
    ref = worker_for_role(2, 6, True, 192)
    actor.reset(enable_routing_replay=True)
    ref.engine_config.forward_only = True
    ref.reset()
    outer.set_dispatch_collect("actor", **actor.get_dispatch_collect())
    outer.set_dispatch_collect("ref", **ref.get_dispatch_collect())
    actor_info = outer._query_dispatch_info("actor")
    ref_info = outer._query_dispatch_info("ref")
    fwd, bwd = actor_info.fwd_packing_spec, actor_info.bwd_packing_spec
    assert (fwd.max_token_len, bwd.max_token_len, ref_info.fwd_packing_spec.max_token_len) == (36, 20, 12)
    assert ref_info.bwd_packing_spec.max_token_len is None
    assert (fwd.sp_size, fwd.pp_size, fwd.num_batches_divided_by, fwd.min_num_micro_batch, fwd.force_group_size) == (
        4,
        1,
        1,
        1,
        1,
    )
    assert (fwd.num_experts, fwd.num_layers) == (8, 5)
    assert (fwd.model_cost_spec.hidden_size, ref_info.fwd_packing_spec.model_cost_spec.hidden_size) == (384, 192)
    assert not fwd.replay_r3 and not ref_info.fwd_packing_spec.replay_r3
    assert (actor_info.ep_group_id, actor_info.bwd_sync_group_id, actor_info.node_id) == (3, 4, "host")
    assert outer.query_collect_info("ref").is_collect
    assert pickle.loads(pickle.dumps(actor_info)) == actor_info
    with pytest.raises(FrozenInstanceError):
        fwd.sp_size = 7

    # Reach the real TrainingWorker infer/train defaults and Turbo/FSDP prepare
    # boundary. Stop before GPU kernels; no metadata from a planner is injected.
    engine = actor.engine
    monkeypatch.setattr(engine, "eval_mode", lambda **_: nullcontext())
    monkeypatch.setattr(engine, "train_mode", lambda **_: nullcontext())
    monkeypatch.setattr(engine, "optimizer_zero_grad", lambda: None)
    monkeypatch.setattr(engine, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(engine, "get_data_parallel_size", lambda: 1)
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    class Prepared(Exception):
        pass

    for method, spec in [(actor.infer_batch, fwd), (actor.train_batch, bwd)]:

        def prepare(*, data, spec=spec, **kwargs):
            assert tu.get_non_tensor_data(data, "use_dynamic_bsz", None)
            assert (
                tu.get_non_tensor_data(data, "max_token_len_per_gpu", None) * tu.get_non_tensor_data(data, "sp_size", 1)
                == spec.max_token_len
            )
            raise Prepared

        monkeypatch.setattr(transformer_impl, "prepare_micro_batches", prepare)
        with pytest.raises(Prepared):
            method(TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1]))

    ref.engine_config.use_dynamic_bsz = False
    ref.reset()  # refresh instead of double-registering; preserve topology
    assert ref._query_dispatch_info("train") == replace(
        ref_info, fwd_packing_spec=replace(ref_info.fwd_packing_spec, max_token_len=None)
    )


def test_unknown_engine_does_not_opt_in():
    assert _bare_engine(BaseEngine).get_phase_packing_specs() == (PhasePackingSpec(), PhasePackingSpec())


def test_megatron_runtime_vpp_groups_and_sparse_custom_pp_layout(monkeypatch):
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

    engine = _bare_engine(mg.MegatronEngine, context_parallel_size=2, dynamic_context_parallel=False)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    engine.enable_routing_replay = True
    engine.engine_config.router_replay = SimpleNamespace(mode="R3")
    engine.tf_config = SimpleNamespace(
        pipeline_model_parallel_layout=PipelineParallelLayerLayout("Ett||t|tt|t|tt||tL", 4),
        microbatch_group_size_per_vp_stage=6,
        moe_layer_freq=[0, 1, 1, 0, 1, 1, 0, 0, 1],
        num_layers=9,
        num_moe_experts=16,
        hidden_size=256,
        calculate_per_token_loss=False,
    )
    engine.module = []
    for layer_number in (2, 6):
        router = TopKRouter.__new__(TopKRouter)
        torch.nn.Module.__init__(router)
        router.layer_number, router.router_replay = layer_number, object()
        chunk = torch.nn.Module()
        chunk.decoder = torch.nn.Sequential(router)
        engine.module.append(chunk)

    fwd, bwd = engine.get_phase_packing_specs(enable_routing_replay=True)
    assert (fwd.max_token_len, bwd.max_token_len) == (18, 10)
    assert bwd == replace(fwd, max_token_len=10)
    assert (fwd.sp_size, fwd.pp_size, fwd.vpp_group_size, fwd.num_batches_divided_by) == (2, 4, 6, 1)
    assert fwd.is_valid_num_rows(10) and not fwd.is_valid_num_rows(9)
    assert fwd.pp_layer_splits == ((1, 5), (), (2,), (4, 8))
    assert (fwd.num_experts, fwd.num_layers, fwd.model_cost_spec.num_moe_layers) == (16, 9, 5)
    assert fwd.model_cost_spec.hidden_size == 256  # MCore override, not the HF config's 128
    assert fwd.replay_r3

    class Prepared(Exception):
        pass

    monkeypatch.setattr(mg, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(engine, "get_data_parallel_size", lambda: 1)

    for forward_only, spec in [(True, fwd), (False, bwd)]:

        def prepare(*, data, pp_size, vpp_group_size, num_batches_divided_by, spec=spec, **kwargs):
            assert tu.get_non_tensor_data(data, "sp_size", None) == spec.sp_size
            assert (pp_size, vpp_group_size, num_batches_divided_by) == (spec.pp_size, spec.vpp_group_size, 1)
            raise Prepared

        monkeypatch.setattr(mg, "prepare_micro_batches", prepare)
        with pytest.raises(Prepared):
            engine.forward_backward_batch(
                TensorDict({"loss_mask": torch.ones(1, 2)}, batch_size=[1]),
                loss_function=None,
                forward_only=forward_only,
            )

    assert not engine.get_phase_packing_specs(enable_routing_replay=False)[0].replay_r3
    engine.tf_config.moe_n_hash_layers = 1
    assert not engine.get_phase_packing_specs(enable_routing_replay=True)[0].replay_r3
    engine.tf_config.moe_n_hash_layers = 0
    with monkeypatch.context() as patch:
        patch.setattr(engine.tf_config, "moe_router_fusion", True, raising=False)
        patch.setattr(TopKRouter, "routing", lambda *_: None)
        assert not engine.get_phase_packing_specs(enable_routing_replay=True)[0].replay_r3
        patch.setattr(TopKRouter, "routing", mg.patched_routing)
        assert engine.get_phase_packing_specs(enable_routing_replay=True)[0].replay_r3
    engine.module[0].decoder[0].router_replay = None
    inconsistent = engine.get_phase_packing_specs(enable_routing_replay=True)[0]
    assert not inconsistent.replay_r3 and inconsistent.pp_layer_splits == fwd.pp_layer_splits
    engine.module[0].decoder[0].layer_number = 1  # provider built a different physical layer
    inconsistent = engine.get_phase_packing_specs(enable_routing_replay=True)[0]
    assert not inconsistent.replay_r3 and inconsistent.pp_layer_splits is None
    engine.engine_config.dynamic_context_parallel = True
    assert all(s.max_token_len is None for s in engine.get_phase_packing_specs())
    engine.engine_config.dynamic_context_parallel = False
    engine.tf_config.dynamic_context_parallel = True
    assert all(s.max_token_len is None for s in engine.get_phase_packing_specs())
    engine.tf_config.dynamic_context_parallel = False
    engine.tf_config.pipeline_model_parallel_layout = object()  # only local rank (or no layout API)
    assert engine.get_phase_packing_specs()[0].pp_layer_splits is None
    assert engine.get_phase_packing_specs()[0].is_valid_num_rows(10)
    engine.tf_config.microbatch_group_size_per_vp_stage = 2  # interleaved schedule rejects group_size < PP
    assert all(s.max_token_len is None for s in engine.get_phase_packing_specs())
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    assert engine.get_phase_packing_specs()[0].is_valid_num_rows(1)


def test_megatron_default_group_version_and_backend(monkeypatch):
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    from megatron.core.model_parallel_config import ModelParallelConfig

    engine = _bare_engine(mg.MegatronEngine, dynamic_context_parallel=False, context_parallel_size=1)
    pp, vp = 4, 2
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda: pp)
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: vp)
    cfg = engine.tf_config = ModelParallelConfig(
        pipeline_model_parallel_size=pp, virtual_pipeline_model_parallel_size=vp, pipeline_dtype=torch.float16
    )
    cfg.num_layers = 16
    spec = engine.get_phase_packing_specs()[0]
    assert cfg.microbatch_group_size_per_vp_stage == spec.vpp_group_size == 4
    assert spec.is_valid_num_rows(4) and not spec.is_valid_num_rows(6)

    cfg.microbatch_group_size_per_vp_stage = 6
    with monkeypatch.context() as patch:
        patch.setattr(mg, "__version__", "0.9.0")
        spec = engine.get_phase_packing_specs()[0]
        assert spec.num_batches_divided_by == 4 and spec.is_valid_num_rows(8) and not spec.is_valid_num_rows(10)
    cfg.overlap_p2p_comm, cfg.batch_p2p_comm = True, True
    assert not engine.get_phase_packing_specs()[0].can_pack
    cfg.batch_p2p_comm = False
    assert engine.get_phase_packing_specs()[0].is_valid_num_rows(10)
    pp = cfg.pipeline_model_parallel_size = 2
    cfg.overlap_p2p_comm = False
    with pytest.raises(ValueError, match="overlap"):
        engine._pipeline_row_limits()
    cfg.overlap_p2p_comm = True
    assert engine.get_phase_packing_specs()[0].can_pack

    vp = cfg.virtual_pipeline_model_parallel_size = None
    with pytest.raises(ValueError, match="interleaved"):
        engine._pipeline_row_limits()
    cfg.overlap_p2p_comm = False
    assert engine.get_phase_packing_specs()[0].is_valid_num_rows(1)
    assert mg._configured_vp_size(SimpleNamespace(virtual_pipeline_model_parallel_size=1)) is None
    with pytest.raises(ValueError, match="virtual_pipeline"):
        mg._configured_vp_size(SimpleNamespace(virtual_pipeline_model_parallel_size=False))


@pytest.mark.parametrize("top,override,expected", [(None, 1, None), (2, 1, None), (None, 2, 2)])
def test_vp_override_is_identical_in_mesh_and_final_provider(monkeypatch, top, override, expected):
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    engine = _bare_engine(
        mg.MegatronEngine,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=top,
        override_transformer_config={"virtual_pipeline_model_parallel_size": override},
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        dynamic_context_parallel=False,
        sequence_parallel=False,
        dtype="bfloat16",
    )
    mesh = {}
    monkeypatch.setattr(mg.mpu, "is_initialized", lambda: False)
    monkeypatch.setattr(mg.mpu, "initialize_model_parallel", lambda **k: mesh.update(k))
    engine._init_device_mesh()
    assert mesh["virtual_pipeline_model_parallel_size"] == expected

    # Stop at the Bridge boundary, without loading model weights or any distributed state.
    engine.model_config = SimpleNamespace(
        model_type="language_model",
        hf_config=SimpleNamespace(model_type="gpt"),
        local_path="unused",
        share_embeddings_and_output_weights=True,
        trust_remote_code=False,
    )
    engine._real_nvfp4_enabled = engine.enable_routing_replay = False
    provider = SimpleNamespace()
    auto_bridge = SimpleNamespace(
        from_hf_pretrained=lambda *a, **k: SimpleNamespace(to_megatron_provider=lambda **_: provider)
    )
    monkeypatch.setitem(
        sys.modules, "verl.workers.engine.megatron.models.bridge", SimpleNamespace(AutoBridge=auto_bridge)
    )
    monkeypatch.setattr(mg, "check_mtp_config", lambda *a: None)
    engine._build_tf_config()
    assert provider.virtual_pipeline_model_parallel_size == expected
    assert provider.overlap_p2p_comm == (expected is not None)

    monkeypatch.setattr(mg.mpu, "is_initialized", lambda: True)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: expected)
    engine._init_device_mesh()  # compatible colocated engine
    for existing in [(2, expected), (4, 1)]:
        monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda existing=existing: existing[0])
        monkeypatch.setattr(
            mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda existing=existing: existing[1]
        )
        with pytest.raises(ValueError, match="initialized mesh"):
            engine._init_device_mesh()
    engine.engine_config.override_transformer_config["pipeline_model_parallel_size"] = 2
    with pytest.raises(ValueError, match="pipeline_model_parallel_size disagrees"):
        engine._init_device_mesh()


def test_publish_only_verified_phase_independent_schedule(monkeypatch):
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    from megatron.core.pipeline_parallel import schedules

    engine = _bare_engine(mg.MegatronEngine, dynamic_context_parallel=False, context_parallel_size=1)
    cfg = engine.tf_config = SimpleNamespace(num_layers=8, microbatch_group_size_per_vp_stage=6)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2)
    native = schedules.forward_backward_pipelining_with_interleaving

    def forward_backward_pipelining_with_interleaving_wrapper(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapper

    # Use the same defining module, decorator/code identity, and copied metadata as the verified wrapper.
    namespace = {"__name__": "mindspeed.core.pipeline_parallel.defer_p2p_send_wait", "wraps": wraps}
    factory = FunctionType(forward_backward_pipelining_with_interleaving_wrapper.__code__, namespace)
    namespace[factory.__name__] = factory
    monkeypatch.setattr(mg, "get_forward_backward_func", lambda: factory(native))
    assert all(spec.can_pack and spec.is_valid_num_rows(10) for spec in engine.get_phase_packing_specs())

    # An unverified dispatch wrapper can also copy the native name and set __wrapped__.
    unknown = forward_backward_pipelining_with_interleaving_wrapper(native)
    monkeypatch.setattr(mg, "get_forward_backward_func", lambda: unknown if torch.is_grad_enabled() else native)
    assert all(not spec.can_pack for spec in engine.get_phase_packing_specs())
    with torch.enable_grad():
        legacy = PhasePackingSpec(**engine._pipeline_row_limits())
        assert legacy.num_batches_divided_by == 12 and not legacy.is_valid_num_rows(6) and legacy.is_valid_num_rows(12)
    with torch.no_grad():
        assert PhasePackingSpec(**engine._pipeline_row_limits()).is_valid_num_rows(10)

    def forward_backward_ripipe_pipelining():
        pass

    ripipe = FunctionType(
        forward_backward_ripipe_pipelining.__code__, {"__name__": "mindspeed.core.pipeline_parallel.ripipe_schedules"}
    )
    monkeypatch.setattr(mg, "get_forward_backward_func", lambda: ripipe)
    assert all(not spec.can_pack for spec in engine.get_phase_packing_specs())
    legacy = PhasePackingSpec(**engine._pipeline_row_limits())
    assert legacy.vpp_group_size == 4 and legacy.is_valid_num_rows(8) and not legacy.is_valid_num_rows(6)

    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    assert all(not spec.can_pack for spec in engine.get_phase_packing_specs())
    assert engine._pipeline_row_limits() == {"pp_size": 4}  # let the replacement operate its non-VPP path
    cfg.microbatch_group_size_per_vp_stage = None
    monkeypatch.setattr(
        mg, "get_forward_backward_func", lambda: schedules.forward_backward_pipelining_without_interleaving
    )
    assert all(spec.can_pack and spec.is_valid_num_rows(1) for spec in engine.get_phase_packing_specs())


def test_megatron_uneven_first_last_stages_without_custom_layout():
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    config = SimpleNamespace(
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        pipeline_model_parallel_layout=None,
        num_layers_in_first_pipeline_stage=2,
        num_layers_in_last_pipeline_stage=2,
        account_for_embedding_in_pipeline_split=False,
        account_for_loss_in_pipeline_split=False,
        num_layers=16,
        num_moe_experts=8,
        moe_layer_freq=2,
    )
    assert mg._routed_pp_layer_splits(config, 4, 2) == ((0, 8), (2, 10), (4, 6, 12, 14), ())


@pytest.mark.parametrize("forward_only", [True, False], ids=["infer", "update"])
def test_megatron_tail_reaches_native_schedule(monkeypatch, forward_only):
    """Run the actual 0.18 interleaved entry through its row checks; stop before P2P or model computation."""
    mg = pytest.importorskip("verl.workers.engine.megatron.transformer_impl")
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.pipeline_parallel import schedules

    if not mg.__version__.startswith("0.18."):
        pytest.skip("fixture uses the MCore 0.18 schedule preamble")
    engine = _bare_engine(mg.MegatronEngine, dynamic_context_parallel=False, context_parallel_size=1)
    cfg = engine.tf_config = ModelParallelConfig(
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float16,
        microbatch_group_size_per_vp_stage=6,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
    )
    cfg.num_layers, cfg.hidden_size, cfg.calculate_per_token_loss = 16, 8, False
    cfg.num_microbatches_with_partial_activation_checkpoints = None
    cfg.overlap_moe_expert_parallel_comm = True  # Extra warmup, not a row divisor.
    engine.module = [torch.nn.Identity(), torch.nn.Identity()]
    for chunk in engine.module:
        chunk.config = cfg
    pp = SimpleNamespace(size=lambda: 4, rank=lambda: 0)
    single = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mg.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mg.mpu, "get_pipeline_model_parallel_group", lambda: pp)
    for name in (
        "get_tensor_model_parallel_group",
        "get_context_parallel_group",
        "get_embedding_group",
        "get_position_embedding_group",
        "get_data_parallel_group",
        "get_tensor_and_data_parallel_group",
    ):
        monkeypatch.setattr(mg.mpu, name, lambda **_: single)
    monkeypatch.setattr(engine, "get_data_parallel_size", lambda: 1)
    monkeypatch.setattr(mg, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_, **__: None)
    monkeypatch.setattr(
        schedules, "P2PCommunicator", lambda **_: SimpleNamespace(pp_group=pp, virtual_pipeline_model_parallel_size=2)
    )
    monkeypatch.setattr(schedules, "get_model_type", lambda _: None)
    # MCore allocates a token counter explicitly on cuda before checking the group length.
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **(k | {"device": "cpu"})))
    get_schedule_table = schedules.get_schedule_table

    class Admitted(Exception):
        pass

    def at_table(rows, chunks, group):
        assert (rows, chunks, group) == (10, 2, 6)
        assert get_schedule_table(rows, chunks, group)[-4:] == [(i, 1) for i in range(6, 10)]
        raise Admitted

    monkeypatch.setattr(schedules, "get_schedule_table", at_table)
    for rows, exc_type in [(5, ValueError), (9, RuntimeError)]:
        # Compare rejected counts with the native entry too, without verl's admission gate.
        with pytest.raises(exc_type, match="micro-batch"):
            mg.get_forward_backward_func()(
                forward_step_func=None,
                data_iterator=[iter(()) for _ in engine.module],
                model=engine.module,
                num_microbatches=rows,
                seq_length=1,
                micro_batch_size=1,
                forward_only=forward_only,
            )

    def replacement(**kw):
        assert kw["num_microbatches"] == 12 and kw["forward_only"] == forward_only
        raise Admitted

    for schedule, n, result in [
        (mg.get_forward_backward_func(), 10, Admitted),
        (replacement, 6, ValueError),
        (replacement, 12, Admitted),
    ]:
        monkeypatch.setattr(mg, "get_forward_backward_func", lambda schedule=schedule: schedule)
        ids = torch.ones(n, 1)
        for dynamic in (False, True):
            data = TensorDict({"input_ids": ids, "attention_mask": ids, "loss_mask": ids}, batch_size=[n])
            tu.assign_non_tensor(data, max_token_len_per_gpu=1, micro_batch_size_per_gpu=1, use_dynamic_bsz=dynamic)
            with pytest.raises(result):
                engine.forward_backward_batch(data, loss_function=None, forward_only=forward_only)


def test_veomni_role_state_and_replay():
    module = pytest.importorskip("verl.workers.engine.veomni.transformer_impl")
    engine = _bare_engine(module.VeOmniEngineWithLMHead, ulysses_parallel_size=1)
    engine.ulysses_sequence_parallel_size = 4
    engine._router_replay_mode, engine._router_replay = "R3", object()
    fwd, bwd = engine.get_phase_packing_specs(enable_routing_replay=True)
    assert (fwd.max_token_len, bwd.max_token_len) == (36, 20)
    assert fwd.replay_r3 and not engine.get_phase_packing_specs()[0].replay_r3
    engine._router_replay_mode = "R2"
    assert not engine.get_phase_packing_specs(enable_routing_replay=True)[0].replay_r3


def test_automodel_does_not_multiply_by_tp_or_cp():
    module = pytest.importorskip("verl.workers.engine.automodel.transformer_impl")
    engine = _bare_engine(module.AutomodelEngine, cp_size=4, tp_size=2)
    fwd, bwd = engine.get_phase_packing_specs()
    assert (fwd.sp_size, fwd.max_token_len, bwd.max_token_len) == (1, 9, 5)


def test_titan_tp_multiplier_and_unsupported_pp():
    module = pytest.importorskip("verl.workers.engine.torchtitan.transformer_impl")
    engine = _bare_engine(module.TorchTitanEngine, tensor_parallel_size=2, context_parallel_size=4)
    engine.parallel_dims = SimpleNamespace(pp=1, pp_enabled=False)
    fwd, bwd = engine.get_phase_packing_specs()
    assert (fwd.sp_size, fwd.max_token_len, bwd.max_token_len) == (2, 18, 10)
    engine.parallel_dims = SimpleNamespace(pp=2, pp_enabled=True)
    assert all(s.max_token_len is None and s.pp_size == 2 for s in engine.get_phase_packing_specs())
