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

"""Wire contract between a training engine and the controller; no backend imports."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verl.utils.tensor.edp_aware_packing import ModelCostSpec


def update_shard_signature(plan_id, dp_rank, dp_size, epochs, global_sizes, padding_counts, cells, lengths) -> int:
    """Bind the concrete shard and its actual sequence lengths to a single controller dispatch.

    The wire can turn tuples into lists; JSON encodes both identically. Unlike hash(),
    this checksum is stable across worker processes. It is not an authentication token.
    """
    payload = (plan_id, dp_rank, dp_size, epochs, global_sizes, padding_counts, cells, lengths)
    digest = hashlib.blake2b(json.dumps(payload, separators=(",", ":")).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


def _valid_vpp_group(pp_size, vpp_group_size):
    return (
        type(pp_size) is int
        and pp_size > 0
        and (vpp_group_size is None or (type(vpp_group_size) is int and 1 < pp_size <= vpp_group_size))
    )


def valid_row_counts(
    lower: int, upper: int, *, pp_size=1, vpp_group_size=None, num_batches_divided_by=None, min_num_micro_batch=None
) -> Iterator[int]:
    """Enumerate executable non-empty row counts in [lower, upper], smallest first.

    An explicit divisor is strict. Physical PP alone imposes no row restriction.
    MCore interleaves groups of G rows and can drain a final group of at least PP rows.
    """
    if not _valid_vpp_group(pp_size, vpp_group_size):
        raise ValueError(f"invalid PP/VPP row constraints: {pp_size=}, {vpp_group_size=}")
    if num_batches_divided_by is not None and (type(num_batches_divided_by) is not int or num_batches_divided_by < 1):
        raise ValueError(f"invalid {num_batches_divided_by=}")
    if min_num_micro_batch is not None and (type(min_num_micro_batch) is not int or min_num_micro_batch < 0):
        raise ValueError(f"invalid {min_num_micro_batch=}")
    step = num_batches_divided_by or 1
    lower = max(lower, 1, min_num_micro_batch or 0, vpp_group_size or 0)
    for rows in range(-(-lower // step) * step, upper + 1, step):
        if vpp_group_size is None or not 0 < rows % vpp_group_size < pp_size:
            yield rows


def check_num_rows(rows: int, **limits) -> None:
    if type(rows) is not int or next(valid_row_counts(rows, rows, **limits), None) is None:
        detail = ", ".join(f"{k}={v}" for k, v in limits.items() if v is not None)
        raise ValueError(f"{rows!r} micro-batches do not satisfy row constraints: {detail}")


@dataclass(frozen=True)
class PhasePackingSpec:
    """Packing constraints for one registered mesh and one execution phase.

    ``max_token_len`` already includes the worker's packing SP multiplier; ``None``
    leaves partitioning to the engine. ``pp_layer_splits``, when known, indexes
    the *absolute* decoder-layer axis of rollout counts, grouped by physical PP
    rank. It excludes dense layers, includes empty stages, and is never inferred
    from the micro-batch divisor.
    """

    max_token_len: int | None = None
    sp_size: int = 1
    pp_size: int = 1
    num_batches_divided_by: int = 1
    min_num_micro_batch: int = 1
    force_group_size: int = 1
    replay_r3: bool = False
    num_experts: int | None = None
    num_layers: int | None = None
    model_cost_spec: ModelCostSpec | None = None
    pp_layer_splits: tuple[tuple[int, ...], ...] | None = None
    # A missing sync group is not, by itself, evidence that EP shards execute independently.
    known_no_extra_sync: bool = False
    # None means non-interleaved. This is a micro-batch group size, not the number of model chunks.
    vpp_group_size: int | None = None
    # Advertised per worker. Absence from a deserialized old spec must not opt it in.
    update_plan_version: int = 2

    @property
    def can_pack(self) -> bool:
        return _valid_vpp_group(self.pp_size, self.vpp_group_size) and all(
            type(n) is int and n > 0
            for n in (
                self.max_token_len,
                self.sp_size,
                self.num_batches_divided_by,
                self.min_num_micro_batch,
                self.force_group_size,
            )
        )

    def is_valid_num_rows(self, rows: int) -> bool:
        try:
            check_num_rows(
                rows,
                pp_size=self.pp_size,
                vpp_group_size=self.vpp_group_size,
                num_batches_divided_by=self.num_batches_divided_by,
                min_num_micro_batch=self.min_num_micro_batch,
            )
        except ValueError:
            return False
        return True

    def replay_layers(self) -> tuple[int, ...] | None:
        """Absolute routed axes, or None when these counts are not interpretable by this engine."""
        n = self.num_layers
        if (
            not self.replay_r3
            or type(n) is not int
            or n <= 0
            or type(self.num_experts) is not int
            or self.num_experts <= 0
        ):
            return None
        if self.pp_layer_splits is None:
            if self.model_cost_spec is None or self.model_cost_spec.num_moe_layers != n:
                return None
            return tuple(range(n))
        if len(self.pp_layer_splits) != self.pp_size:
            return None
        ids = [i for stage in self.pp_layer_splits for i in stage]
        if not ids or any(type(i) is not int or not 0 <= i < n for i in ids) or len(set(ids)) != len(ids):
            return None
        return tuple(sorted(ids))

    def validate_cells(self, cells, num_rows: int, lengths: list[int], dp_size: int) -> None:
        """Validate final cells before serializing *any* window of a phase, not just planner estimates."""
        if len(cells) != dp_size or not self.is_valid_num_rows(num_rows):
            raise ValueError("invalid number of DP ranks or execution rows")
        seen = set()
        for rows in cells:
            if len(rows) != num_rows:
                raise ValueError("DP ranks have unequal execution row counts")
            for cell in rows:
                if not cell:
                    raise ValueError("empty prepacked cell")
                tokens = 0
                for i in cell:
                    if type(i) is not int or not 0 <= i < len(lengths) or i in seen:
                        raise ValueError(f"duplicate or out-of-window trajectory index {i!r}")
                    seen.add(i)
                    tokens += lengths[i]
                if tokens > self.max_token_len:
                    raise ValueError(f"prepacked cell has {tokens} tokens, cap is {self.max_token_len}")
        if len(seen) != len(lengths):
            raise ValueError("prepacked cells do not cover the optimizer window")
