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

import os
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.single_controller.base import Worker
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.phase_packing import PhasePackingSpec, update_shard_signature
from verl.workers.engine import prepacked
from verl.workers.engine.utils import prepare_micro_batches
from verl.workers.engine_workers import TrainingWorker

_LENGTHS = ([2, 1, 2, 3, 2], [2, 2, 3, 1, 2, 2, 3])
_CUTS = ([0, 2, 5], [0, 3, 7])
_CELLS = (([1, 1], [1, 2]), ([2, 1], [2, 2]))


def _batch(rank, *, k=2, epochs=2, oversized=False, padded=False, plan_id=42, four_rows=False):
    lens = [list(_LENGTHS[i % 2]) for i in range(k)]
    cuts = [list(_CUTS[i % 2]) for i in range(k)]
    cells = [list(_CELLS[rank][i % 2]) for i in range(k)]
    if four_rows:
        cells[-1] = [1] * 4
    sizes, pads = list(map(len, lens)), [i % 2 for i in range(k)]
    lengths = [n for seq, c in zip(lens, cuts, strict=True) for n in seq[c[rank] : c[rank + 1]]]
    sig = update_shard_signature(plan_id, rank, 2, epochs, sizes, pads, cells, lengths)
    if oversized:
        lengths[-1] = 6
    samples = [torch.full((n,), i + 1) for i, n in enumerate(lengths)]
    if padded:
        ids = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True)
        tensors = {"input_ids": ids, "attention_mask": ids != 0}
    else:
        tensors = {"input_ids": torch.nested.as_nested_tensor(samples, layout=torch.jagged)}
    data = TensorDict(tensors, batch_size=[len(samples)])
    for k, v in {
        "prepacked_plan_required": True,
        "prepacked_plan_version": 2,
        "prepacked_update_id": plan_id,
        "prepacked_update_signature": sig,
        "prepacked_update_lengths": lens,
        "prepacked_update_offsets": cuts,
        "epochs": epochs,
        "global_mini_batch_sizes": sizes,
        "global_mini_batch_padding_counts": pads,
        "local_mini_batch_sizes": [sum(rows) for rows in cells],
        "local_prepacked_micro_batch_sizes": cells,
    }.items():
        tu.assign_non_tensor_data(data, k, v)
    return data


def _run(rank, rdzv):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"file://{rdzv}", timeout=timedelta(seconds=30)
    )
    try:
        worker = TrainingWorker.__new__(TrainingWorker)
        with patch.dict(os.environ, RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="localhost", MASTER_PORT="12345"):
            Worker.__init__(worker)
        worker._register_dispatch_collect_info("train", dp_rank=rank, is_collect=False)
        spec = PhasePackingSpec(max_token_len=6, sp_size=2, num_batches_divided_by=2, min_num_micro_batch=2)
        worker._publish_packing_specs("train", replace(spec, max_token_len=100), spec)
        worker.engine = SimpleNamespace(
            get_data_parallel_size=lambda: 2,
            get_data_parallel_rank=lambda: rank,
            get_data_parallel_group=lambda: dist.group.WORLD,
            train_mode=Mock(side_effect=lambda **_: nullcontext()),
            is_mp_src_rank_with_outputs=lambda: False,
        )
        worker.profiler = Mock()
        worker.engine_config = SimpleNamespace(use_dynamic_bsz=True, forward_only=False, max_token_len_per_gpu=3)
        param = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.SGD([param], lr=1.0)
        seen = []

        def train(window):
            tu.assign_non_tensor(window, max_token_len_per_gpu=3, sp_size=2)
            micro, _ = prepare_micro_batches(window, dp_group=dist.group.WORLD, num_batches_divided_by=2)
            assert len(micro) == 2
            seen.append(
                (
                    tu.get(window, "global_token_num"),
                    tu.get(window, "global_batch_size"),
                    tu.get(window, "update_lr_scheduler"),
                )
            )
            param.grad = torch.tensor(-1.0)
            optimizer.step()

        worker.train_batch = train
        slice_rows = prepacked._slice_rows
        for scenario, message in (
            ("cap", "window 1.*phase cap 6"),
            ("bad_index", "cannot index second window"),
            ("sizes", "local_mini_batch_sizes"),
            ("missing", "local_prepacked_micro_batch_sizes"),
            ("epochs", "signature"),
            ("zero_epochs", "epochs"),
            ("marker", "prepacked_plan_required"),
            ("marker_and_sizes", "prepacked_plan_required"),
            ("version", "replan"),
            ("v1", "replan"),
            ("both_headers_missing", "replan"),
            ("bad_version", "unsupported prepacked_plan_version"),
            ("rows", "disagree"),
            ("divisor", "execution rows in optimizer window 1"),
            ("min_rows", "execution rows in optimizer window 1"),
            ("slip_window", "invalid global layout"),
            ("global_sum", "invalid global layout"),
            ("sp", "sp_size"),
            ("id", "disagree"),
            ("schedule", "disagree"),
            ("bad_id", "positive int64"),
            ("foreign_length", "disagree"),
            ("common_length", "MFU lengths disagree"),
            ("offsets", "DP offsets"),
            ("signature", "signature"),
        ):
            data = _batch(
                rank,
                oversized=scenario == "cap" and rank == 1,
                plan_id=43 if scenario == "id" and rank == 1 else 42,
                four_rows=scenario == "rows" and rank == 1,
            )
            # Report a different (valid) infer spec, and verify only the update contract is read.
            if scenario == "min_rows":
                worker._publish_packing_specs("train", spec, replace(spec, num_batches_divided_by=1))
            elif scenario == "schedule" and rank == 1:
                # Both schedules accept two rows, but they are not the same pipeline schedule.
                worker._publish_packing_specs("train", spec, replace(spec, pp_size=2, vpp_group_size=2))
            else:
                worker._publish_packing_specs("train", replace(spec, max_token_len=100), spec)
            if scenario == "global_sum":
                tu.assign_non_tensor_data(data, "global_mini_batch_sizes", [5, 8])
            if scenario == "common_length" or (scenario == "foreign_length" and rank == 1):
                # Only DP 0 owns this sample. Its direct check catches even a consistently corrupt vector;
                # the common vote catches damage in a foreign entry received on DP 1 alone.
                tu.get(data, "prepacked_update_lengths")[1][0] += 1
            if rank == 1:
                overrides = {
                    "cap": {"max_token_len_per_gpu": 20},  # cannot inflate the published total-token update cap
                    "bad_version": {"prepacked_plan_version": 3},
                    "v1": {"prepacked_plan_version": 1},
                    "signature": {"prepacked_update_signature": 1},
                    "bad_id": {"prepacked_update_id": 1 << 63},
                    "sizes": {"local_mini_batch_sizes": [3.0, 4]},
                    "epochs": {"epochs": 1},
                    "zero_epochs": {"epochs": 0},
                    "offsets": {"prepacked_update_offsets": [[0, 2, 5], [0, 2, 7]]},
                    "divisor": {"local_prepacked_micro_batch_sizes": [[2, 1], [1, 2, 1]]},
                    "min_rows": {"local_prepacked_micro_batch_sizes": [[2, 1], [4]]},
                    "sp": {"sp_size": 4},
                    # The total number of steps agrees (1×4 vs 2×2); the windows still do not.
                    "slip_window": {
                        "epochs": 4,
                        "local_mini_batch_sizes": [7],
                        "global_mini_batch_sizes": [12],
                        "global_mini_batch_padding_counts": [1],
                        "local_prepacked_micro_batch_sizes": [[2, 1, 2, 2]],
                    },
                }
                for k, v in overrides.get(scenario, {}).items():
                    tu.assign_non_tensor_data(data, k, v)
                missing = {
                    "missing": ("local_prepacked_micro_batch_sizes",),
                    "marker": ("prepacked_plan_required",),
                    "marker_and_sizes": ("prepacked_plan_required", "local_prepacked_micro_batch_sizes"),
                    "version": ("prepacked_plan_version",),
                    "both_headers_missing": ("prepacked_plan_version", "prepacked_plan_required"),
                }
                if scenario in missing:
                    data = data.exclude(*missing[scenario])
                if scenario in ("v1", "version"):
                    data = data.exclude(*(key for key in data.keys() if key.startswith("prepacked_update_")))

            def index(data, start, stop, scenario=scenario):
                if scenario == "bad_index" and rank == 1 and start == 3:
                    raise IndexError("cannot index second window")
                return slice_rows(data, start, stop)

            # A failing worker can give its exact local error; all peers learn the failing rank in
            # the same vote. No optimizer step, train/offload transition or profiler advancement.
            failed_rank = 0 if scenario == "common_length" else 1
            expected = message if rank == failed_rank or message == "disagree" else f"rank {failed_rank}"
            try:
                with (
                    patch.object(prepacked, "_slice_rows", index),
                    patch.object(dist, "all_reduce", wraps=dist.all_reduce) as vote,
                    patch.object(dist, "all_gather_object", side_effect=AssertionError),
                    pytest.raises(ValueError, match=expected),
                ):
                    worker.train_mini_batch(data)
            except BaseException as exc:
                exc.add_note(f"scenario={scenario}, rank={rank}")
                raise
            assert vote.call_count == 1 and vote.call_args.args[0].shape == (3,)
            assert param.item() == 0 and not seen
            worker.engine.train_mode.assert_not_called()
            worker.profiler.step.assert_not_called()

        # Two physical model-parallel peers claim the same logical DP shard. Merely agreeing
        # on the execution row counts is insufficient when they disagree on its actual samples.
        info = worker._query_dispatch_info("train")
        with (
            patch.object(worker, "_query_dispatch_info", return_value=replace(info, dp_rank=0)),
            patch.object(worker.engine, "get_data_parallel_size", return_value=1),
            pytest.raises(ValueError, match="rank 1"),
        ):
            worker.train_mini_batch(_batch(rank))
        assert param.item() == 0 and not seen

        # A retry reaches the genuine row splitter and steps a real optimizer after the phase vote.
        # Check both ragged and padded data, including stable token metrics across repeated epochs.
        total_steps = 0
        for padded, k, epochs in ((False, 1, 1), (False, 2, 2), (True, 5, 3)):
            data = _batch(rank, padded=padded, k=k, epochs=epochs)
            slices = []

            def count_windows(data, start, stop, *, spans=None, slices=slices):
                if "prepacked_micro_batch_sizes" not in data.keys():
                    slices.append((start, stop))
                sliced = slice_rows(data, start, stop, spans=spans)
                a, b = data["input_ids"], sliced["input_ids"]
                if a.is_nested:
                    a, b = a.values(), b.values()
                assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
                return sliced

            with (
                patch.object(prepacked, "_slice_rows", count_windows),
                patch.object(prepacked, "_token_lengths", wraps=prepacked._token_lengths) as scan,
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as vote,
                patch.object(dist, "all_gather_object", side_effect=AssertionError),
            ):
                worker.train_mini_batch(data)
            assert scan.call_count == vote.call_count == 1 and vote.call_args.args[0].shape == (3,)
            assert len(slices) == k
            assert seen[total_steps:] == [
                (_LENGTHS[i % 2], (5, 6)[i % 2], e == epochs - 1 and i == k - 1)
                for e in range(epochs)
                for i in range(k)
            ]
            assert tu.get(data, "epochs") == epochs
            total_steps += k * epochs
        assert param.item() == total_steps
    finally:
        dist.destroy_process_group()


def test_two_window_update_admission_gloo(tmp_path):
    mp.spawn(_run, args=(str(tmp_path / "admission"),), nprocs=2)


@pytest.mark.parametrize("rows,legal", [(9, False), (10, True)])
def test_vpp_update_uses_published_partial_tail(rows, legal):
    spec = PhasePackingSpec(max_token_len=3, pp_size=4, vpp_group_size=6)
    worker = SimpleNamespace(
        _query_dispatch_info=lambda _: SimpleNamespace(dp_rank=0, bwd_packing_spec=spec),
        engine=SimpleNamespace(get_data_parallel_rank=lambda: 0, get_data_parallel_size=lambda: 1),
        engine_config=SimpleNamespace(use_dynamic_bsz=True, forward_only=False, max_token_len_per_gpu=3),
    )
    ids = torch.ones(rows, 1, dtype=torch.long)
    data = TensorDict({"input_ids": ids, "attention_mask": ids}, batch_size=[rows])
    cells, lengths = [[1] * rows], [1] * rows
    for key, value in {
        prepacked.REQUIRED: True,
        prepacked.VERSION: 2,
        "prepacked_update_id": 42,
        "prepacked_update_signature": update_shard_signature(42, 0, 1, 1, [rows], [0], cells, lengths),
        "prepacked_update_lengths": [lengths],
        "prepacked_update_offsets": [[0, rows]],
        "global_mini_batch_sizes": [rows],
        "global_mini_batch_padding_counts": [0],
        "local_mini_batch_sizes": [rows],
        "local_prepacked_micro_batch_sizes": cells,
    }.items():
        tu.assign_non_tensor_data(data, key, value)
    if not legal:
        with pytest.raises(ValueError, match="9 execution rows"):
            prepacked.prepare_prepacked_update(worker, data)
        return
    batches, count = prepacked.prepare_prepacked_update(worker, data)
    assert count == 1
    micro, indices = prepare_micro_batches(next(batches), pp_size=4, vpp_group_size=6)
    assert len(micro) == rows and indices == [[i] for i in range(rows)]
