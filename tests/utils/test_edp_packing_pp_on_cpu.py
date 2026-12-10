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

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.edp_aware_packing import ModelCostSpec, plan_edp_aware_pack
from verl.utils.tensor.phase_packing import PhasePackingSpec
from verl.workers.engine.utils import prepare_micro_batches

# 16 transformer layers, PP4 x VPP2 (2 layers per chunk); routed at 0,1,4,6,8,9,12,15.
# Indices below refer to the compact routed axis, not the transformer layer IDs.
INTERLEAVED = ((0, 1, 4, 5), (), (2, 6), (3, 7))
LENGTHS = list(range(9, 0, -1)) * 2
CAP = 10
EP_GROUPS = ((0, 1), (2, 3))


def _counts():
    # Each token goes to one of two physical experts in each routed layer.
    p0 = [[(i + 3 * layer) % (t + 1) for layer in range(8)] for i, t in enumerate(LENGTHS)]
    return [[[a, t - a] for a in row] for t, row in zip(LENGTHS, p0, strict=True)]


def _plan(counts, forward, divisor, pp_size, layout):
    return plan_edp_aware_pack(
        LENGTHS,
        torch.tensor(counts),
        ep_groups=EP_GROUPS,
        static_ep_size=2,
        model_cost_spec=ModelCostSpec(
            hidden_size=8, num_layers=16, num_moe_layers=8, intermediate_size=16, moe_intermediate_size=4
        ),
        max_token_len=CAP,
        is_forward_only=forward,
        num_batches_divided_by=divisor,
        pp_size=pp_size,
        pp_layer_splits=layout,
    )


def _score_from_cells(cells, counts, forward, layout):
    # Evaluate the published objective from the executed cells, without planner cost or reduction helpers.
    # H=attn_dim=8; dense FFN width averaged over 8 dense + 8 routed layers is 8.
    linear = (8 * 3 + 3 * 8 + 6.6 * 8) * (1 if forward else 0.632)
    moe_weight = (1.84 if forward else 1.29) * 3 * 4 / (16 * CAP)
    domain_rows = []
    for group in EP_GROUPS:  # each EP group is its own synchronization domain
        rows = []
        for r in range(len(cells[0])):
            items = [i for d in group for i in cells[d][r]]
            dense = max(sum((linear + LENGTHS[i]) * LENGTHS[i] / CAP**2 for i in cells[d][r]) for d in group)
            peaks = [max(sum(counts[i][layer][p] for i in items) for p in (0, 1)) for layer in range(8)]
            routed = (
                sum(peaks) if layout is None else len(layout) * max(sum(peaks[layer] for layer in s) for s in layout)
            )
            rows.append(dense + moe_weight * routed / CAP)
        domain_rows.append(rows)
    totals = [sum(rows) for rows in domain_rows]
    row_peaks = list(map(max, zip(*domain_rows, strict=True)))
    return (max(totals), sum(totals), max(row_peaks)), row_peaks


@pytest.mark.parametrize("forward", [True, False], ids=["infer", "update"])
@pytest.mark.parametrize("layout", [INTERLEAVED, None], ids=["physical_layout", "unknown_layout"])
def test_pp4_phase_divisor_and_score(forward, layout):
    counts = _counts()
    for divisor, expected_rows in ((None, 3), (2, 4), (4, 4)):
        plan = _plan(counts, forward, divisor, pp_size=4, layout=layout)
        assert plan.num_rows == expected_rows
        assert all(len(rank) == expected_rows for rank in plan.cells)
        assert sorted(i for rank in plan.cells for cell in rank for i in cell) == list(range(len(LENGTHS)))
        assert all(0 < sum(LENGTHS[i] for i in cell) <= CAP for rank in plan.cells for cell in rank)
        score, row_peaks = _score_from_cells(plan.cells, counts, forward, layout)
        assert plan.score == pytest.approx(score)

        # With or without a routed-stage mapping, physical PP chooses the small-big-small row order.
        desc = sorted(row_peaks, reverse=True)
        assert desc[0] > desc[-1]
        assert row_peaks == desc[::2][::-1] + desc[1::2]


def test_single_stage_and_empty_physical_stages():
    # Concentrating all routed layers on one physical stage must retain the full PP factor.
    counts = _counts()
    active = tuple(np.int64(i) for i in range(8))
    for pp_size, layout in ((1, None), (1, (active,)), (4, ((), (), active, ()))):
        plan = _plan(counts, True, 4, pp_size, layout)
        score, _ = _score_from_cells(plan.cells, counts, True, layout)
        assert plan.score == pytest.approx(score)
        if pp_size == 1:  # an execution divisor > 1 does not turn a non-PP model into a pipeline
            for group in EP_GROUPS:
                peaks = [max(sum(LENGTHS[i] for i in plan.cells[d][r]) for d in group) for r in range(plan.num_rows)]
                assert peaks == sorted(peaks, reverse=True)


@pytest.mark.parametrize(
    "layout",
    [
        [[0, 1]],
        [[0], [], [1]],
        [[], [0]],
        [[0, 0], [1]],
        [[0], [0]],
        [[0], [2]],
        [[-1], [1]],
        [[0], [True]],
        [[0], [1.0]],
        [[0], [0.5]],
        [[0], ["1"]],
        [0, [1]],
    ],
)
def test_reject_invalid_routed_axis_partition(layout):
    with pytest.raises(ValueError, match="pp_layer_splits"):
        plan_edp_aware_pack(
            [1, 1], torch.ones((2, 2, 2)), dp_size=1, max_token_len=2, pp_size=2, pp_layer_splits=layout
        )


@pytest.mark.parametrize(
    "group,divisor,accepted",
    [
        (None, 1, set(range(1, 14))),  # PP-only can drain even one row.
        (4, 1, {4, 8, 12}),  # G defaults to PP; no nonzero tail is large enough.
        (6, 1, {6, 10, 11, 12}),
        (6, 2, {6, 10, 12}),  # Explicit divisor intersects, not replaces, the VPP rule.
        (6, 6, {6, 12}),  # A strict older backend.
    ],
)
@pytest.mark.parametrize("rows", range(1, 14))
def test_controller_and_worker_admit_same_exact_rows(group, divisor, accepted, rows):
    limits = dict(pp_size=4, vpp_group_size=group, num_batches_divided_by=divisor)
    spec = PhasePackingSpec(max_token_len=1, **limits)
    assert spec.is_valid_num_rows(rows) == (rows in accepted)
    one = torch.ones(rows, 1, dtype=torch.long)
    data = TensorDict({"input_ids": one, "attention_mask": one}, batch_size=[rows])
    tu.assign_non_tensor(data, max_token_len_per_gpu=1, micro_batch_size_per_gpu=1)
    cells = [[[i] for i in range(rows)]]

    def verify(run):
        if rows in accepted:
            run()
        else:
            with pytest.raises(ValueError):
                run()

    verify(lambda: spec.validate_cells(cells, rows, [1] * rows, dp_size=1))
    verify(lambda: plan_edp_aware_pack([1] * rows, dp_size=1, max_token_len=1, **limits))
    for dynamic in (False, True):
        tu.assign_non_tensor(data, use_dynamic_bsz=dynamic)
        verify(lambda: prepare_micro_batches(data, **limits))
    tu.assign_non_tensor(data, prepacked_micro_batch_sizes=(1,) * rows, prepacked_plan_required=True)
    verify(lambda: prepare_micro_batches(data, **limits))


@pytest.mark.parametrize("n", [9, 10])
def test_capacity_retry_skips_short_tail_without_padding(n):
    # 7 long samples cannot share a cell; the lower bound of 6 fails. R=7..9
    # have a short tail. R=10 works iff every rank can supply ten nonempty cells.
    limits = dict(pp_size=4, vpp_group_size=6)
    lengths = [7] * 7 + [1] * (n - 7)
    ids = torch.ones(n, 10)
    mask = torch.arange(10)[None] < torch.tensor(lengths)[:, None]
    data = TensorDict({"input_ids": ids, "attention_mask": mask}, batch_size=[n])
    tu.assign_non_tensor(data, max_token_len_per_gpu=10)
    for run in (
        lambda: plan_edp_aware_pack(lengths, dp_size=1, max_token_len=10, **limits).num_rows,
        lambda: len(prepare_micro_batches(data, **limits)[0]),
    ):
        if n == 9:
            with pytest.raises(ValueError):
                run()
        else:
            assert run() == 10


@pytest.mark.parametrize("group", [0, -1, 3, 6.0, True])
def test_bad_vpp_group_fails_without_affecting_layer_layout(group):
    spec = PhasePackingSpec(max_token_len=1, pp_size=4, vpp_group_size=group)
    assert not spec.can_pack and not spec.is_valid_num_rows(12)
    with pytest.raises(ValueError, match="PP/VPP"):
        plan_edp_aware_pack([1] * 12, dp_size=1, max_token_len=1, pp_size=4, vpp_group_size=group)
