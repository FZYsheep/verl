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

import pickle
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine import prepacked
from verl.workers.engine.utils import prepare_micro_batches

SIZES = "prepacked_micro_batch_sizes"
REQUIRED = "prepacked_plan_required"
VERSION = "prepacked_plan_version"


def _batch(lengths=(2, 4, 1, 3), *, ragged=False, sizes=(2, 2), **metadata):
    rows = [torch.full((length,), i + 1) for i, length in enumerate(lengths)]
    if ragged:
        fields = {"input_ids": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    else:
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        fields = {"input_ids": ids, "attention_mask": ids != 0}
    data = TensorDict(fields, batch_size=[len(rows)])
    for k, v in (
        {SIZES: sizes, REQUIRED: True, VERSION: 1, "max_token_len_per_gpu": 3, "sp_size": 2} | metadata
    ).items():
        tu.assign_non_tensor_data(data, k, v)
    return data


@pytest.mark.parametrize("ragged", [True, False])
def test_actual_lengths_and_stage_cap(ragged):
    data = _batch(ragged=ragged, sizes=(np.int64(2), 2), force_group_size=2)
    before = data["input_ids"].unbind()
    micro, indices = prepare_micro_batches(data, num_batches_divided_by=2, min_num_micro_batch=2)
    assert indices == [[0, 1], [2, 3]]
    for i, after in enumerate(row for mb in micro for row in mb["input_ids"].unbind()):
        torch.testing.assert_close(after, before[i])
    # A controller tag or loss mask must not hide an over-budget row on the execution worker.
    tu.assign_non_tensor_data(data, "global_token_num", [0] * len(data))
    data["loss_mask"] = torch.zeros(len(data), 1)
    tu.assign_non_tensor_data(data, "max_token_len_per_gpu", 2)
    with pytest.raises(ValueError, match="6 actual tokens, exceeding phase cap 4"):
        prepare_micro_batches(data)


@pytest.mark.parametrize(
    "sizes",
    [None, [], (), [0, 4], [-1, 5], [2, 1], [2, 3], [True, 3], [2.0, 2], ["2", 2], "22", b"\x02\x02", {2: 2}],
)
def test_rejects_bad_sizes_without_coercion(sizes):
    with pytest.raises(ValueError, match=SIZES):
        prepare_micro_batches(_batch(sizes=sizes))


@pytest.mark.parametrize(
    "metadata,kwargs,message",
    [
        ({"use_dynamic_bsz": False}, {}, "static batching"),
        ({"max_token_len_per_gpu": None}, {}, "max_token_len_per_gpu"),
        ({"sp_size": False}, {}, "sp_size"),
        ({REQUIRED: 1}, {}, REQUIRED),
        ({SIZES: [1, 3], "force_group_size": 2}, {}, "force_group_size"),
        ({}, {"min_num_micro_batch": 3}, "min_num_micro_batch"),
        ({}, {"num_batches_divided_by": 4}, "num_batches_divided_by=4"),
        ({}, {"num_batches_divided_by": 0}, "num_batches_divided_by"),
    ],
)
def test_local_runtime_constraints(metadata, kwargs, message):
    with pytest.raises(ValueError, match=message):
        prepare_micro_batches(_batch(**metadata), **kwargs)


def test_missing_cap_and_older_standalone_caller():
    data = _batch().exclude("max_token_len_per_gpu")
    with pytest.raises(ValueError, match="max_token_len_per_gpu"):
        prepare_micro_batches(data)
    unmarked = data.exclude(REQUIRED, VERSION)
    assert prepare_micro_batches(unmarked)[1] == [[0, 1], [2, 3]]
    for dynamic in (True, False):
        tu.assign_non_tensor_data(unmarked, "use_dynamic_bsz", dynamic)
        assert prepare_micro_batches(unmarked)[1] == [[0, 1], [2, 3]]
    tu.assign_non_tensor_data(unmarked, "max_token_len_per_gpu", 1)
    with pytest.raises(ValueError, match="exceeding phase cap 2"):
        prepare_micro_batches(unmarked)
    assert prepare_micro_batches(_batch().exclude(VERSION))[1] == [[0, 1], [2, 3]]  # marker-only dispatch


def test_ragged_storage_holes_are_not_tokens():
    data = _batch(lengths=(2, 2, 1), sizes=(2, 1), max_token_len_per_gpu=2)
    data["input_ids"] = torch.nested.nested_tensor_from_jagged(
        torch.arange(16), offsets=torch.tensor([0, 5, 11, 16]), lengths=torch.tensor([2, 2, 1])
    )
    micro, _ = prepare_micro_batches(data)
    assert [row.numel() for mb in micro for row in mb["input_ids"].unbind()] == [2, 2, 1]


@pytest.mark.parametrize("holes", [False, True])
def test_admitted_contiguous_slices_preserve_ragged_axes_and_non_tensors(holes):
    data = _batch(lengths=(2, 2, 1), sizes=(1, 2), ragged=True)
    if holes:
        data["input_ids"] = torch.nested.nested_tensor_from_jagged(
            torch.arange(16), offsets=torch.tensor([0, 5, 11, 16]), lengths=torch.tensor([2, 2, 1])
        )
    data["position_ids"] = tu.nested_tensor_from_tensor_list(
        [torch.stack([row, row + 10]) for row in data["input_ids"].unbind()], ragged_idx=2
    )
    tu.assign_non_tensor_stack(data, "uids", ["a", "b", "c"])
    tu.assign_non_tensor_data(data, "scalar", "unchanged")
    sliced = prepacked._slice_rows(data, 1, 3)
    for key in ("position_ids", "input_ids"):
        for actual, expected in zip(sliced[key].unbind(), data[key].unbind()[1:], strict=True):
            torch.testing.assert_close(actual, expected)
    assert tu.get(sliced, "uids") == ["b", "c"] and tu.get(sliced, "scalar") == "unchanged"


def test_invalid_padded_mask():
    data = _batch()
    data["attention_mask"] = torch.tensor([[1, -1, 0, 0]]).expand(4, -1)
    with pytest.raises(ValueError, match="binary"):
        prepare_micro_batches(data)
    data["attention_mask"] = torch.ones(4, 1)
    with pytest.raises(ValueError, match="same.*shape"):
        prepare_micro_batches(data)


def test_admitted_jagged_response_padding_uses_local_max_not_sum():
    # PPO slices old_log_probs twice (optimizer window -> microbatch) before
    # TensorDict.to_padded_tensor. Checking unbound values alone misses a wider loss horizon.
    lengths = [7, 4, 4, 2]
    data = TensorDict(
        {"old_log_probs": tu.nested_tensor_from_tensor_list([torch.arange(n) for n in lengths])}, batch_size=4
    )
    window = prepacked._slice_rows(data, 1, 4)
    spans = {}
    with patch.object(prepacked, "_jagged_span", wraps=prepacked._jagged_span) as measure:
        row = prepacked._slice_rows(window, 0, 2, spans=spans)
        again = prepacked._slice_rows(window.clone(recurse=False), 0, 2, spans=spans)
        assert measure.call_count == 1
    expected = tu.index_select_tensor_dict(data, [1, 2]).to_padded_tensor()["old_log_probs"]
    actual = row.to_padded_tensor()["old_log_probs"]
    assert actual.shape == (2, 4)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(again.to_padded_tensor()["old_log_probs"], expected)


def test_wire_metadata_and_serialized_window_do_not_grant_admission():
    # Even a serialized *genuine* process-local token cannot skip validation on receipt.
    data = _batch(max_token_len_per_gpu=1)
    proof = (prepacked._LOCAL_ADMISSION, ((0, 2), (2, 4)), {})
    tu.assign_non_tensor_data(data, "_verl_update_admission", proof)
    with pytest.raises(ValueError, match="phase cap 2"):
        prepare_micro_batches(data)
    data._verl_update_admission = proof
    with pytest.raises(ValueError, match="phase cap 2"):
        prepare_micro_batches(pickle.loads(pickle.dumps(data)))
    # Version 2 by itself is not a fast path for standalone train_batch or inference.
    tu.assign_non_tensor_data(data, VERSION, 2)
    with pytest.raises(ValueError, match="unsupported prepacked_plan_version"):
        prepare_micro_batches(pickle.loads(pickle.dumps(data)))


def test_no_admission_on_legacy_dynamic_or_static_path():
    data = _batch().exclude(REQUIRED, VERSION, SIZES)
    with patch("verl.workers.engine.prepacked.prepare_prepacked", side_effect=AssertionError):
        assert prepare_micro_batches(data)[0]
        tu.assign_non_tensor_data(data, SIZES, None)
        assert prepare_micro_batches(data)[0]
        tu.assign_non_tensor_data(data, "use_dynamic_bsz", False)
        tu.assign_non_tensor_data(data, "micro_batch_size_per_gpu", 2)
        micro, indices = prepare_micro_batches(data)
        assert indices is None and [len(mb) for mb in micro] == [2, 2]


def _legacy_subset(rank, dp):
    """Only ranks 0 and 1 call these older APIs, with no phase group, marker, version or published spec."""
    from verl.workers.engine_workers import TrainingWorker

    sizes = [1, 1, 1, 1] if rank == 0 else [2, 2]
    data = _batch(sizes=sizes).exclude(REQUIRED, VERSION, "max_token_len_per_gpu")
    tu.assign_non_tensor_data(data, "use_dynamic_bsz", True)
    # Even inside this DP subgroup an explicit split does not negotiate its number of rows.
    with (
        patch.object(dist, "all_reduce", side_effect=AssertionError),
        patch.object(dist, "all_gather_object", side_effect=AssertionError),
    ):
        assert [len(row) for row in prepare_micro_batches(data, dp_group=dp)[0]] == sizes
        assert [len(row) for row in prepare_micro_batches(data)[0]] == sizes
        data = data.exclude(SIZES)
        for key, value in {
            "local_mini_batch_sizes": [2, 2],
            "global_mini_batch_sizes": [4, 4],
            "global_mini_batch_padding_counts": [0, 1],
            "local_prepacked_micro_batch_sizes": [[2], [1, 1]],
            "epochs": 2,
        }.items():
            tu.assign_non_tensor_data(data, key, value)
        worker = SimpleNamespace(engine=SimpleNamespace(get_data_parallel_size=lambda: 2))
        windows, updates = TrainingWorker._make_mini_batches(worker, data)
        assert updates == 4
        assert [
            (tu.get(w, "global_batch_size"), [len(row) for row in prepare_micro_batches(w, dp_group=dp)[0]])
            for w in windows
        ] == [(4, [2]), (3, [1, 1])] * 2


def _gloo_worker(rank, rdzv):
    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=f"file://{rdzv}", timeout=timeout)
    try:
        groups = [dist.new_group(ranks=ranks, timeout=timeout) for ranks in ([0, 1], [2, 3])]
        dp = groups[rank // 2]
        if rank < 2:
            _legacy_subset(rank, dp)
        dist.barrier()
        # All local plans are valid; each sub-group even agrees internally. The stages do not.
        data = _batch(sizes=(2, 2) if rank < 2 else (1, 1, 1, 1))
        with pytest.raises(ValueError, match="min=2, max=4"):
            prepare_micro_batches(data, dp_group=dp)
        for scenario in (
            "missing",
            "float",
            "over_cap",
            "bad_marker",
            "missing_marker",
            "missing_version",
            "missing_marker_and_sizes",
            "bad_version",
            "static",
            "indexing_error",
        ):
            data = _batch()
            if rank == 1:
                if scenario == "missing":
                    data = data.exclude(SIZES)
                elif scenario == "float":
                    tu.assign_non_tensor_data(data, SIZES, [2.0, 2])
                elif scenario == "over_cap":
                    tu.assign_non_tensor_data(data, "max_token_len_per_gpu", 2)
                elif scenario == "bad_marker":
                    tu.assign_non_tensor_data(data, REQUIRED, False)
                elif scenario == "missing_marker":
                    data = data.exclude(REQUIRED)
                elif scenario == "missing_marker_and_sizes":
                    data = data.exclude(REQUIRED, SIZES)
                elif scenario == "missing_version":
                    data = data.exclude(VERSION)
                elif scenario == "bad_version":
                    tu.assign_non_tensor_data(data, VERSION, True)
                elif scenario == "static":
                    tu.assign_non_tensor_data(data, "use_dynamic_bsz", False)
            expected = VERSION if scenario == "missing_version" else "rank 1"
            if scenario == "indexing_error" and rank == 1:
                with patch.object(tu, "index_select_tensor_dict", side_effect=RuntimeError("indexing failed")):
                    with pytest.raises(ValueError, match=expected):
                        prepare_micro_batches(data, dp_group=dp)
            else:
                with pytest.raises(ValueError, match=expected):
                    prepare_micro_batches(data, dp_group=dp)
        # A phase dispatch can explicitly cover just one subgroup. Ranks 2 and 3 never call prepare.
        if rank < 2:
            data = _batch(sizes=(1.0, 3) if rank == 0 else (2, 2))
            with pytest.raises(ValueError, match="rank 0"):
                prepare_micro_batches(data, dp_group=dp, prepacked_validation_group=dp)
        dist.barrier()
        # Subsequent execution across *all* ranks is still usable, even with ragged local sample counts.
        data = _batch(lengths=(1, 2, 3), sizes=(1, 2)) if rank == 1 else _batch()
        micro, indices = prepare_micro_batches(data, dp_group=dp)
        assert len(indices) == len(micro) == 2
        token = torch.tensor([1])
        for _ in micro:
            dist.all_reduce(token)
        assert token.item() == 16
    finally:
        dist.destroy_process_group()


def test_four_gloo_ranks_reject_across_dp_subgroups(tmp_path):
    mp.spawn(_gloo_worker, args=(str(tmp_path / "gloo"),), nprocs=4)


def _nccl_worker(rank, rdzv):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=f"file://{rdzv}", timeout=timedelta(seconds=30)
    )
    try:
        # Admission must not use the payload device: worker input can still be on host.
        data = _batch(sizes=(2, 2) if rank == 0 else (2, 0))
        with pytest.raises(ValueError, match="rank 1"):
            prepare_micro_batches(data)
        assert len(prepare_micro_batches(_batch())[0]) == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_nccl_accepts_and_rejects_host_input(tmp_path):
    mp.spawn(_nccl_worker, args=(str(tmp_path / "nccl"),), nprocs=2)
