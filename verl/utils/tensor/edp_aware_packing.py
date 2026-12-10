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

"""Universal dual-granularity (2R micro-batch + 1 mini-batch) sync-domain & EDP-aware packer.

Implements ``EDPAwarePack``, inspired by RoutePack's ``EDPAwarePair`` (arXiv:2608.12146),
generalized across:
- **All model architectures**: pure Dense LLMs, GQA/MHA models, hybrid Dense+MoE models,
  shared-expert MoE models, and pure MoE models via ``ModelCostSpec.from_hf_config``.
- **All parallel backends**: Megatron, FSDP2 (Full-Shard & ZeRO-2), HSDP, VeOmni, TorchTitan,
  and Automodel via the decoupled ``(ep_groups, sync_groups)`` topology abstraction:
  * ``ep_groups`` (``M`` EP groups ``D_0..D_{M-1}``): MoE all-to-all aggregation domains
    (degenerate singletons ``[[0],...,[D-1]]`` for pure Dense / ``EP == 1``).
  * ``sync_groups`` (``C_sync`` micro-batch lockstep domains ``G_0..G_{C_sync-1}``, each a
    subset of EP group indices): connected components of per-micro-batch collectives
    (``ep_group`` union ``fsdp_shard_group`` / per-micro-batch grad sync group).
    - Megatron / ZeRO-2: ``sync_groups = [[0], [1], ..., [M-1]]`` (EDP shards async).
    - FSDP2 / VeOmni Full-Shard: ``sync_groups = [[0, 1, ..., M-1]]`` (full cluster lockstep).
    - HSDP: ``sync_groups = [[0, 1], [2, 3], ...]`` (lockstep within replica, async across).

Exact dual-granularity objective:
    A_{r,c} = max_{d in S_c} F_dense(B_{r,d})
    E_{r,c} = per-row lockstep physical EP peak max_{g in G_c} E_{r,g} (0 for Dense)
    U_c     = sum_{r=0}^{R*-1} (A_{r,c} + lambda * E_{r,c})
    Score   = (max_c U_c,  sum_c U_c,  max_{r,c} (A_{r,c} + lambda * E_{r,c}))
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

from verl.utils.tensor.phase_packing import valid_row_counts
from verl.utils.tensor.seqlen_balancing import aggregate_expert_counts_to_physical_ep, ceildiv

_SCORE_EPS = 1e-9

# Profile-calibrated hardware ratios (from 8xA100 28-point NNLS fits, R^2 = 0.99977, MAPE = 0.78%):
# - Under Full Train + Recompute, causal FlashAttention quadratic scales 4.86x vs linear 3.07x
#   and MoE 3.41x -> linear scales by 3.07/4.86 ≈ 0.632, MoE scales by 3.41/4.86 ≈ 0.702.
# - Effective MoE wall-clock factor relative to pure SwiGLU FLOPs (capturing grouped-GEMM +
#   All-to-All dispatch/combine wait): ~1.84x in Forward-Only, ~1.29x in Full Train.
_TRAIN_LINEAR_SCALE_VS_QUAD = 0.632
_FWD_MOE_HW_FACTOR = 1.84
_TRAIN_MOE_HW_FACTOR = 1.29
_MOE_PER_TOKEN_OVERHEAD_H = 6.6  # Norm + RoPE + Router + Permute + Dispatch/Combine token copy
_DENSE_PER_TOKEN_OVERHEAD_H = 2.0  # Norm + RoPE + residual memory-bound overhead


def _linear_sum_assignment(cost_matrix: torch.Tensor) -> list[int]:
    """Solve exact minimum-cost square assignment ``min sum_r cost_matrix[r, col[r]]`` in O(R^3)."""
    n = int(cost_matrix.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [0]

    cost = cost_matrix.detach().to(device="cpu", dtype=torch.float64).tolist()
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = cost[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = j - 1
    return assignment


@dataclass(frozen=True)
class ModelCostSpec:
    """Architecture-agnostic model cost specification extracted from any HF config.

    Supports pure Dense LLMs, GQA/MHA models, hybrid Dense+MoE models (e.g. DeepSeek-V3
    ``first_k_dense_replace``), shared-expert MoE models, pure MoE models, and hybrid
    linear+full attention models (e.g. Qwen3.5 Gated DeltaNet + Full Attention).
    Optional hardware-calibrated overrides allow substituting NNLS-fitted per-phase
    coefficients without altering architectural metadata.
    """

    hidden_size: int = 4096
    num_layers: int = 1
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    intermediate_size: int | None = None
    moe_intermediate_size: int | None = None
    shared_expert_intermediate_size: int = 0
    num_shared_experts: int = 0
    num_moe_layers: int | None = None
    # Hybrid linear+full attention metadata (e.g. Qwen3.5 Gated DeltaNet 3:1 hybrid)
    num_full_attn_layers: int | None = None
    num_linear_attn_layers: int = 0
    attn_output_gate: bool = False
    linear_num_key_heads: int | None = None
    linear_key_head_dim: int | None = None
    linear_num_value_heads: int | None = None
    linear_value_head_dim: int | None = None
    # Optional hardware-calibrated overrides (e.g. from A100 NNLS fits)
    calibrated_c_lin_fwd: float | None = None
    calibrated_c_lin_train: float | None = None
    calibrated_moe_hw_fwd: float | None = None
    calibrated_moe_hw_train: float | None = None

    def with_calibration(
        self,
        *,
        c_lin_fwd: float | None = None,
        c_lin_train: float | None = None,
        moe_hw_fwd: float | None = None,
        moe_hw_train: float | None = None,
    ) -> ModelCostSpec:
        """Return a copy with optional NNLS-calibrated hardware parameters attached."""
        return replace(
            self,
            calibrated_c_lin_fwd=float(c_lin_fwd) if c_lin_fwd is not None else self.calibrated_c_lin_fwd,
            calibrated_c_lin_train=float(c_lin_train) if c_lin_train is not None else self.calibrated_c_lin_train,
            calibrated_moe_hw_fwd=float(moe_hw_fwd) if moe_hw_fwd is not None else self.calibrated_moe_hw_fwd,
            calibrated_moe_hw_train=float(moe_hw_train) if moe_hw_train is not None else self.calibrated_moe_hw_train,
        )

    @classmethod
    def from_hf_config(cls, hf_cfg) -> ModelCostSpec:
        """Extract model architectural parameters from a HuggingFace config (or VLM ``text_config``)."""
        if hf_cfg is None:
            return cls()
        text_cfg = getattr(hf_cfg, "text_config", None)

        def _get(attr: str, default=None):
            val = getattr(hf_cfg, attr, None)
            if val is None and text_cfg is not None:
                val = getattr(text_cfg, attr, None)
            return default if val is None else val

        def _pos_int(attr: str) -> int | None:
            v = _get(attr)
            return int(v) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None

        hidden = _pos_int("hidden_size") or 4096
        num_layers = _pos_int("num_hidden_layers") or 1
        num_heads = _pos_int("num_attention_heads")
        num_kv_heads = _pos_int("num_key_value_heads") or num_heads
        head_dim = _pos_int("head_dim")
        if head_dim is None and num_heads is not None and hidden % num_heads == 0:
            head_dim = hidden // num_heads

        inter = _pos_int("intermediate_size")
        moe_inter = _pos_int("moe_intermediate_size") or _pos_int("ffn_dim") or inter
        shared_inter = _pos_int("shared_expert_intermediate_size") or 0
        n_shared = _pos_int("n_shared_experts") or (1 if shared_inter > 0 else 0)
        if shared_inter == 0 and n_shared > 0 and moe_inter is not None:
            shared_inter = moe_inter

        # Detect MoE layer count across common HF config conventions
        num_experts = _pos_int("num_experts") or _pos_int("n_routed_experts") or _pos_int("num_local_experts")
        num_moe_layers: int | None = None
        if num_experts is not None and num_experts > 1:
            first_k_dense = _get("first_k_dense_replace", 0)
            first_k_dense = int(first_k_dense) if isinstance(first_k_dense, int) and first_k_dense >= 0 else 0
            decoder_sparse_step = _pos_int("decoder_sparse_step") or 1
            mlp_only_layers = _get("mlp_only_layers", None)
            mlp_only_set = set(mlp_only_layers) if isinstance(mlp_only_layers, list | tuple | set) else set()
            moe_count = 0
            for l_idx in range(num_layers):
                if l_idx < first_k_dense or l_idx in mlp_only_set:
                    continue
                if (l_idx + 1) % decoder_sparse_step == 0:
                    moe_count += 1
            num_moe_layers = moe_count
        else:
            num_moe_layers = 0

        # Detect hybrid linear+full attention architectures (e.g. Qwen3.5 Gated DeltaNet)
        attn_output_gate = bool(_get("attn_output_gate", False))
        linear_num_key_heads = _pos_int("linear_num_key_heads")
        linear_key_head_dim = _pos_int("linear_key_head_dim")
        linear_num_value_heads = _pos_int("linear_num_value_heads")
        linear_value_head_dim = _pos_int("linear_value_head_dim")
        layer_types = _get("layer_types", None)
        num_full_attn_layers: int | None = None
        num_linear_attn_layers = 0
        if isinstance(layer_types, list | tuple) and len(layer_types) == num_layers:
            lin_cnt = sum(1 for lt in layer_types if lt == "linear_attention")
            if lin_cnt > 0:
                num_linear_attn_layers = lin_cnt
                num_full_attn_layers = sum(1 for lt in layer_types if lt == "full_attention")
        elif linear_num_key_heads is not None and linear_num_value_heads is not None:
            full_interval = _pos_int("full_attention_interval")
            if full_interval is not None and full_interval > 1:
                num_full_attn_layers = sum(
                    1 for l_idx in range(num_layers) if (l_idx + 1) % full_interval == 0
                )
                num_linear_attn_layers = max(0, num_layers - num_full_attn_layers)

        return cls(
            hidden_size=hidden,
            num_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=inter,
            moe_intermediate_size=moe_inter,
            shared_expert_intermediate_size=shared_inter,
            num_shared_experts=n_shared,
            num_moe_layers=num_moe_layers,
            num_full_attn_layers=num_full_attn_layers,
            num_linear_attn_layers=num_linear_attn_layers,
            attn_output_gate=attn_output_gate,
            linear_num_key_heads=linear_num_key_heads,
            linear_key_head_dim=linear_key_head_dim,
            linear_num_value_heads=linear_num_value_heads,
            linear_value_head_dim=linear_value_head_dim,
        )

    @property
    def attn_dim(self) -> int:
        if self.num_attention_heads is not None and self.head_dim is not None:
            return self.num_attention_heads * self.head_dim
        return self.hidden_size

    @property
    def kv_ratio(self) -> float:
        if self.num_attention_heads and self.num_key_value_heads:
            return float(self.num_key_value_heads) / float(self.num_attention_heads)
        return 1.0

    @property
    def full_attention_ratio(self) -> float:
        """Fraction of decoder layers with O(t^2) full self-attention (1.0 for pure Transformer)."""
        l_all = max(1, int(self.num_layers))
        if self.num_linear_attn_layers <= 0 or self.num_full_attn_layers is None:
            return 1.0
        return max(1e-3, float(self.num_full_attn_layers) / float(l_all))

    def dense_linear_coeff(self, *, has_moe_layers: bool, is_forward_only: bool) -> float:
        """Return effective linear-vs-quadratic coefficient ``c_lin`` in ``c_lin * t + t^2``.

        Dividing per-layer causal Dense FLOPs by average causal quadratic factor
        ``2 * full_attention_ratio * attn_dim``:
        - Full-attention QKV+O proj: ``H * ((3 if attn_output_gate else 2) + n_kv / n_q)``
        - Linear-attention (GDN) proj + chunk recurrence when ``num_linear_attn_layers > 0``
        - Dense FFN + Shared Experts: ``3 * (H / attn_dim) * avg_dense_ffn_width``
        - Memory-bound per-token overhead: ``6.6 * H`` (MoE layers) or ``2.0 * H`` (pure Dense)
        Under Full Train + Recompute, quadratic FlashAttention scales ``4.86x`` vs linear ``3.07x``,
        so ``c_lin`` is multiplied by ``0.632``.
        """
        if is_forward_only and self.calibrated_c_lin_fwd is not None and self.calibrated_c_lin_fwd > 0.0:
            return float(self.calibrated_c_lin_fwd)
        if not is_forward_only and self.calibrated_c_lin_train is not None and self.calibrated_c_lin_train > 0.0:
            return float(self.calibrated_c_lin_train)

        h = float(max(1, self.hidden_size))
        d_attn = float(max(1, self.attn_dim))
        l_all = max(1, int(self.num_layers))
        if has_moe_layers:
            l_moe = self.num_moe_layers if (self.num_moe_layers is not None and self.num_moe_layers > 0) else l_all
            l_moe = min(l_moe, l_all)
        else:
            l_moe = 0
        l_dense = max(0, l_all - l_moe)

        d_ffn = float(self.intermediate_size) if (self.intermediate_size and self.intermediate_size > 0) else (2.5 * h)
        d_shared = float(max(0, self.shared_expert_intermediate_size) * max(0, self.num_shared_experts))
        avg_dense_ffn = (float(l_dense) * d_ffn + float(l_moe) * d_shared) / float(l_all)

        q_mult = 3.0 if self.attn_output_gate else 2.0
        full_attn_proj = h * (q_mult + self.kv_ratio)
        if self.num_linear_attn_layers > 0 and self.num_full_attn_layers is not None:
            l_lin = min(l_all, max(0, int(self.num_linear_attn_layers)))
            l_full = max(0, l_all - l_lin)
            if (
                self.linear_num_key_heads
                and self.linear_key_head_dim
                and self.linear_num_value_heads
                and self.linear_value_head_dim
            ):
                lin_k = float(self.linear_num_key_heads * self.linear_key_head_dim)
                lin_v = float(self.linear_num_value_heads * self.linear_value_head_dim)
                gdn_proj = (h * (2.0 * lin_k + 3.0 * lin_v)) / d_attn
                gdn_rec = (
                    2.5 * float(self.linear_key_head_dim * self.linear_value_head_dim * self.linear_num_value_heads)
                ) / d_attn
                lin_attn_proj = gdn_proj + gdn_rec
            else:
                lin_attn_proj = full_attn_proj
            attn_proj_term = (float(l_full) * full_attn_proj + float(l_lin) * lin_attn_proj) / float(l_all)
        else:
            attn_proj_term = full_attn_proj

        dense_ffn_term = 3.0 * (h / d_attn) * avg_dense_ffn
        mem_overhead = (_MOE_PER_TOKEN_OVERHEAD_H if l_moe > 0 else _DENSE_PER_TOKEN_OVERHEAD_H) * h
        c_fwd = (attn_proj_term + dense_ffn_term + mem_overhead) / self.full_attention_ratio
        return c_fwd if is_forward_only else (c_fwd * _TRAIN_LINEAR_SCALE_VS_QUAD)

    def moe_lambda(
        self,
        *,
        max_token_len: int,
        cp_size: int = 1,
        moe_weight_scale: float = 1.0,
        logical_ep_ratio: float = 1.0,
        is_forward_only: bool = False,
    ) -> float:
        """Return physically calibrated MoE weight ``lambda_phys`` on the same quadratic scale."""
        h = float(max(1, self.hidden_size))
        d_attn = float(max(1, self.attn_dim))
        d_moe = (
            float(self.moe_intermediate_size)
            if (self.moe_intermediate_size is not None and self.moe_intermediate_size > 0)
            else max(1.0, h * 0.5)
        )
        l_all = float(max(1, int(self.num_layers)))
        cp = float(max(1, int(cp_size)))
        cap = float(max(1, int(max_token_len)))
        if is_forward_only:
            hw_factor = (
                float(self.calibrated_moe_hw_fwd)
                if (self.calibrated_moe_hw_fwd is not None and self.calibrated_moe_hw_fwd >= 0.0)
                else _FWD_MOE_HW_FACTOR
            )
        else:
            hw_factor = (
                float(self.calibrated_moe_hw_train)
                if (self.calibrated_moe_hw_train is not None and self.calibrated_moe_hw_train >= 0.0)
                else _TRAIN_MOE_HW_FACTOR
            )
        return (
            float(moe_weight_scale)
            * hw_factor
            * (3.0 * h * d_moe * cp)
            / (d_attn * self.full_attention_ratio * l_all * cap)
            * float(logical_ep_ratio)
        )


def resolve_sync_groups_from_ids(
    ep_groups: Sequence[Sequence[int]],
    dp_sync_ids: Sequence[int | Sequence[int] | set[int] | None],
) -> list[list[int]]:
    """Build micro-batch ``sync_groups`` via Union-Find over ``ep_groups`` and per-DP sync group IDs.

    Args:
        ep_groups: ``M`` disjoint EP groups partitioning ``range(dp_size)``.
        dp_sync_ids: Length-``dp_size`` sequence where ``dp_sync_ids[d]`` is a canonical sync group ID,
            a collection of IDs across non-DP ranks (e.g., SP/CP/TP workers of DP rank ``d``), or ``None``
            if no cross-DP sync occurs per micro-batch.

    Returns:
        Sorted list of equal-or-arbitrary-sized ``sync_groups``, where each inner list contains
        the sorted EP group indices ``g in [0, M)`` that execute in micro-batch lockstep.
    """
    num_ep_groups = len(ep_groups)
    if num_ep_groups <= 1:
        return [[0]] if num_ep_groups == 1 else []

    parent = list(range(num_ep_groups))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    sync_id_to_first_ep: dict[int, int] = {}
    for g_idx, group in enumerate(ep_groups):
        for d in group:
            raw_sids = dp_sync_ids[d]
            if raw_sids is None:
                continue
            sids = (raw_sids,) if isinstance(raw_sids, int) else raw_sids
            for sid in sids:
                if sid is None:
                    continue
                prev_g = sync_id_to_first_ep.get(sid)
                if prev_g is None:
                    sync_id_to_first_ep[sid] = g_idx
                else:
                    union(prev_g, g_idx)

    comps: dict[int, list[int]] = {}
    for g_idx in range(num_ep_groups):
        comps.setdefault(find(g_idx), []).append(g_idx)
    return [sorted(c) for _, c in sorted(comps.items())]


@dataclass
class EDPAwarePackPlan:
    """Result of planning a single synchronization window across ``D`` DP ranks and ``R*`` rows."""

    # cells[dp_rank][row] -> list of sample indices relative to the planned window [0, N)
    cells: list[list[list[int]]]
    num_rows: int
    dp_size: int
    ep_groups: list[list[int]]
    sync_groups: list[list[int]]
    score: tuple[float, float, float]
    dense_base_score: tuple[float, float, float]
    dense_straggler: float
    ep_straggler: float
    plan_ms: float
    cross_node_tokens_before: float = 0.0
    cross_node_tokens_after: float = 0.0

    @property
    def dp_partitions(self) -> list[list[int]]:
        """Flattened per-DP-rank sample indices laid out in exact execution-row order."""
        return [[idx for row in self.cells[d] for idx in row] for d in range(self.dp_size)]

    @property
    def dp_chunk_sizes(self) -> list[int]:
        """Total sample count assigned to each DP rank (may vary across DP ranks)."""
        return [sum(len(row) for row in self.cells[d]) for d in range(self.dp_size)]

    @property
    def micro_batch_sizes_per_dp(self) -> list[list[int]]:
        """``micro_batch_sizes_per_dp[d][r]`` is the sample count in DP rank ``d``'s row ``r``."""
        return [[len(row) for row in self.cells[d]] for d in range(self.dp_size)]


def _score_less(a: tuple[float, float, float], b: tuple[float, float, float], eps: float = _SCORE_EPS) -> bool:
    """Strict lexicographic comparison ``a < b`` with numerical tolerance."""
    if a[0] < b[0] - eps:
        return True
    if a[0] > b[0] + eps:
        return False
    if a[1] < b[1] - eps:
        return True
    if a[1] > b[1] + eps:
        return False
    return a[2] < b[2] - eps


def project_expert_counts_to_physical(
    expert_counts: torch.Tensor,
    *,
    ep_size: int | None = None,
    expert_placement: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Project logical counts ``[N, L, E]`` onto physical EP ranks ``[N, L, P]``."""
    counts = expert_counts.detach().to(device="cpu", dtype=torch.float32)
    if counts.ndim != 3:
        raise ValueError(f"Expected expert_counts with shape [N, L, E], got {tuple(counts.shape)}")
    n, num_layers, num_experts = counts.shape

    if expert_placement is not None:
        placement = expert_placement.detach().to(device="cpu")
        if placement.ndim == 2:
            if tuple(placement.shape) != (num_layers, num_experts):
                raise ValueError(
                    f"Expected 2D expert_placement with shape [{num_layers}, {num_experts}], "
                    f"got {tuple(placement.shape)}"
                )
            p_idx = placement.long()
            num_phys = int(ep_size) if (ep_size is not None and ep_size > 1) else int(p_idx.max().item()) + 1
            if int(p_idx.min().item()) < 0 or int(p_idx.max().item()) >= num_phys:
                raise ValueError(
                    f"expert_placement values out of range [0, {num_phys}): "
                    f"min={int(p_idx.min().item())}, max={int(p_idx.max().item())}"
                )
            out = torch.zeros((n, num_layers, num_phys), dtype=torch.float32)
            out.scatter_add_(2, p_idx.unsqueeze(0).expand(n, -1, -1), counts)
            return out, True
        if placement.ndim == 3:
            if placement.shape[0] != num_layers or placement.shape[1] != num_experts:
                raise ValueError(
                    f"Expected 3D expert_placement with shape [{num_layers}, {num_experts}, P], "
                    f"got {tuple(placement.shape)}"
                )
            out = torch.einsum("nle,lep->nlp", counts, placement.to(dtype=torch.float32))
            return out, True
        raise ValueError(f"expert_placement must be 2D [L, E] or 3D [L, E, P], got {tuple(placement.shape)}")

    if ep_size is not None and ep_size > 1 and num_experts > ep_size and num_experts % ep_size == 0:
        return aggregate_expert_counts_to_physical_ep(counts, ep_size), True

    return counts, False


def estimate_moe_dense_weight(
    *,
    max_token_len: int,
    hidden_size: int | None = None,
    moe_intermediate_size: int | None = None,
    num_layers: int | None = None,
    cp_size: int = 1,
    moe_weight_scale: float = 1.0,
    logical_ep_ratio: float = 1.0,
    is_forward_only: bool = False,
    model_cost_spec: ModelCostSpec | None = None,
) -> float:
    """Compute physically calibrated MoE-to-Dense weight ``lambda_phys`` on a per-GPU FLOPs basis."""
    if model_cost_spec is not None:
        return model_cost_spec.moe_lambda(
            max_token_len=max_token_len,
            cp_size=cp_size,
            moe_weight_scale=moe_weight_scale,
            logical_ep_ratio=logical_ep_ratio,
            is_forward_only=is_forward_only,
        )
    spec = ModelCostSpec(
        hidden_size=int(hidden_size) if (hidden_size is not None and hidden_size > 0) else 4096,
        num_layers=int(num_layers) if (num_layers is not None and num_layers > 0) else 1,
        moe_intermediate_size=moe_intermediate_size,
    )
    # Without explicit head_dim/num_heads, attn_dim defaults to hidden_size (standard 1:1 ratio);
    # scale by 0.5 to keep parity with Qwen3/GQA default when only hidden_size is given.
    return 0.5 * spec.moe_lambda(
        max_token_len=max_token_len,
        cp_size=cp_size,
        moe_weight_scale=moe_weight_scale,
        logical_ep_ratio=logical_ep_ratio,
        is_forward_only=is_forward_only,
    )


def _compute_normalized_dense_costs(
    seqlens: Sequence[int],
    max_token_len: int,
    hidden_size: int | None = None,
    linear_flops_factor: float | None = None,
    is_forward_only: bool = False,
    model_cost_spec: ModelCostSpec | None = None,
    has_moe_layers: bool = True,
) -> list[float]:
    """Compute dimensionless per-sample dense costs ``(c_lin / C) * (t/C) + (t/C)^2``."""
    cap = float(max(1, max_token_len))
    if linear_flops_factor is not None:
        h = float(hidden_size) if (hidden_size is not None and hidden_size > 0) else 4096.0
        lin_coeff = (float(linear_flops_factor) * h) / (2.0 * cap)
    elif model_cost_spec is not None:
        lin_coeff = (
            model_cost_spec.dense_linear_coeff(has_moe_layers=has_moe_layers, is_forward_only=is_forward_only) / cap
        )
    else:
        spec = ModelCostSpec(
            hidden_size=int(hidden_size) if (hidden_size is not None and hidden_size > 0) else 4096,
        )
        lin_coeff = spec.dense_linear_coeff(has_moe_layers=has_moe_layers, is_forward_only=is_forward_only) / cap
    return [lin_coeff * (float(t) / cap) + (float(t) / cap) ** 2 for t in seqlens]


def _make_pp_stage_slices(
    num_layers: int,
    pp_size: int = 1,
    vpp_size: int | None = None,
    pp_layer_splits: Sequence[Sequence[int]] | None = None,
) -> list[list[int]] | None:
    """Validate routed-axis indices per physical stage, or construct an explicitly requested uniform layout."""
    if pp_layer_splits is not None:
        if pp_size < 1 or len(pp_layer_splits) != pp_size:
            raise ValueError(f"pp_layer_splits must contain one entry for each of {pp_size} physical stages")
        try:
            splits = [list(stage) for stage in pp_layer_splits]
        except TypeError as exc:
            raise ValueError("Each pp_layer_splits entry must be a sequence of routed layer indices") from exc
        layers = [layer for stage in splits for layer in stage]
        if any(isinstance(layer, bool) or not isinstance(layer, int | np.integer) for layer in layers):
            raise ValueError("pp_layer_splits must contain integer routed layer indices")
        if sorted(layers) != list(range(num_layers)):
            raise ValueError(f"pp_layer_splits must cover range({num_layers}) exactly once")
        # An empty stage has zero routed work, but still counts towards the physical PP factor.
        return splits if pp_size > 1 else None
    pp = int(pp_size)
    if pp <= 1 or num_layers < pp:
        return None
    vpp = int(vpp_size) if (vpp_size is not None and vpp_size > 1) else 1
    total_chunks = pp * vpp
    if total_chunks > num_layers:
        total_chunks = pp
        vpp = 1
    stage_layers: list[list[int]] = [[] for _ in range(pp)]
    base = num_layers // total_chunks
    rem = num_layers % total_chunks
    cursor = 0
    for chunk_idx in range(total_chunks):
        sz = base + (1 if chunk_idx < rem else 0)
        stage_idx = chunk_idx % pp
        stage_layers[stage_idx].extend(range(cursor, cursor + sz))
        cursor += sz
    return stage_layers


def _reduce_layer_peaks(
    layer_peaks: torch.Tensor,
    stage_slices: list[list[int]] | None,
    inv_cap: float,
) -> torch.Tensor:
    """Reduce per-layer physical peaks ``[..., L]`` to scalar row MoE cost ``[...]``."""
    if layer_peaks.shape[-1] == 0:
        return torch.zeros(layer_peaks.shape[:-1], dtype=torch.float64)
    if stage_slices is None:
        return layer_peaks.sum(dim=-1).to(dtype=torch.float64) * inv_cap
    stage_sums = torch.stack([layer_peaks[..., sl].sum(dim=-1) for sl in stage_slices], dim=0)
    return stage_sums.amax(dim=0).to(dtype=torch.float64) * (float(len(stage_slices)) * inv_cap)


def _compute_sync_domain_moe_cost(
    ep_row_w: torch.Tensor,
    stage_slices: list[list[int]] | None,
    inv_cap: float,
) -> float:
    """Compute per-row lockstep MoE cost ``E_{r,c} = max_{g in G_c} E_{r,g}`` for EP loads ``[M_c, L, P]``."""
    if ep_row_w.shape[1] == 0 or ep_row_w.shape[2] == 0:
        return 0.0
    if ep_row_w.shape[0] == 1:
        return float(_reduce_layer_peaks(ep_row_w[0].amax(dim=-1), stage_slices, inv_cap).item())
    per_ep = _reduce_layer_peaks(ep_row_w.amax(dim=-1), stage_slices, inv_cap)  # [M_c]
    return float(per_ep.max().item())


def _pack_fixed_cells_moe_aware(
    seqlens: Sequence[int],
    dense_costs: Sequence[float],
    phys_counts: torch.Tensor,
    num_cells: int,
    max_token_len: int,
    lam: float,
    stage_slices: list[list[int]] | None = None,
) -> list[list[int]] | None:
    """MoE-aware Anti-Collision fixed-cell packer: minimizes dense cost + intra-cell physical peak delta."""
    n = len(seqlens)
    if num_cells <= 0 or num_cells > n or phys_counts.shape[1] == 0:
        return None
    order = sorted(range(n), key=lambda i: (-seqlens[i], -dense_costs[i], i))
    if seqlens[order[0]] > max_token_len:
        return None

    inv_cap = 1.0 / float(max(1, max_token_len))
    cells: list[list[int]] = [[order[k]] for k in range(num_cells)]
    cell_tok = [int(seqlens[order[k]]) for k in range(num_cells)]
    cell_cost = np.array([float(dense_costs[order[k]]) for k in range(num_cells)], dtype=np.float64)
    cell_w = phys_counts[order[:num_cells]].clone()  # [K, L, P]
    cell_e = _reduce_layer_peaks(cell_w.amax(dim=-1), stage_slices, inv_cap).numpy()

    for item in order[num_cells:]:
        t_i = int(seqlens[item])
        c_i = float(dense_costs[item])
        feas = [k for k in range(num_cells) if cell_tok[k] + t_i <= max_token_len]
        if not feas:
            return None
        feas_idx = torch.tensor(feas, dtype=torch.long)
        q_i = phys_counts[item]
        cand_w = cell_w[feas_idx] + q_i.unsqueeze(0)
        cand_e = _reduce_layer_peaks(cand_w.amax(dim=-1), stage_slices, inv_cap).numpy()
        delta_e = cand_e - cell_e[feas]
        bin_scores = cell_cost[feas] + lam * delta_e
        best_pos = int(np.argmin(bin_scores))
        best_k = feas[best_pos]
        cells[best_k].append(item)
        cell_tok[best_k] += t_i
        cell_cost[best_k] += c_i
        cell_w[best_k] = cand_w[best_pos]
        cell_e[best_k] = float(cand_e[best_pos])
    return cells


def _pack_fixed_cells_bfd(
    seqlens: Sequence[int],
    dense_costs: Sequence[float],
    num_cells: int,
    max_token_len: int,
) -> list[list[int]] | None:
    """Best-Fit Decreasing (tightest slack) fixed-cell packer for minimal feasible ``R*`` discovery."""
    n = len(seqlens)
    if num_cells <= 0 or num_cells > n:
        return None
    order = sorted(range(n), key=lambda i: (-seqlens[i], -dense_costs[i], i))
    if seqlens[order[0]] > max_token_len:
        return None

    cells: list[list[int]] = [[order[k]] for k in range(num_cells)]
    cell_tok = [int(seqlens[order[k]]) for k in range(num_cells)]

    for item in order[num_cells:]:
        t_i = int(seqlens[item])
        best_k = -1
        best_slack = max_token_len + 1
        for k in range(num_cells):
            slack = max_token_len - (cell_tok[k] + t_i)
            if 0 <= slack < best_slack:
                best_slack = slack
                best_k = k
        if best_k < 0:
            return None
        cells[best_k].append(item)
        cell_tok[best_k] += t_i
    return cells


def _pack_fixed_cells_ffd(
    seqlens: Sequence[int],
    dense_costs: Sequence[float],
    num_cells: int,
    max_token_len: int,
) -> list[list[int]] | None:
    """First-Fit Decreasing fixed-cell packer as a secondary compact ``R*`` probe."""
    n = len(seqlens)
    if num_cells <= 0 or num_cells > n:
        return None
    order = sorted(range(n), key=lambda i: (-seqlens[i], -dense_costs[i], i))
    if seqlens[order[0]] > max_token_len:
        return None

    cells: list[list[int]] = [[order[k]] for k in range(num_cells)]
    cell_tok = [int(seqlens[order[k]]) for k in range(num_cells)]

    for item in order[num_cells:]:
        t_i = int(seqlens[item])
        placed = False
        for k in range(num_cells):
            if cell_tok[k] + t_i <= max_token_len:
                cells[k].append(item)
                cell_tok[k] += t_i
                placed = True
                break
        if not placed:
            return None
    return cells


def _pack_fixed_cells_lpt(
    seqlens: Sequence[int],
    dense_costs: Sequence[float],
    num_cells: int,
    max_token_len: int,
) -> list[list[int]] | None:
    """Deterministically pack ``N`` items into ``num_cells`` non-empty token-capped cells."""
    n = len(seqlens)
    if num_cells <= 0 or num_cells > n:
        return None
    order = sorted(range(n), key=lambda i: (-seqlens[i], -dense_costs[i], i))
    if seqlens[order[0]] > max_token_len:
        return None

    cells: list[list[int]] = [[order[k]] for k in range(num_cells)]
    cell_tok = [int(seqlens[order[k]]) for k in range(num_cells)]
    cell_cost = [float(dense_costs[order[k]]) for k in range(num_cells)]

    for item in order[num_cells:]:
        t_i = int(seqlens[item])
        c_i = float(dense_costs[item])
        best_k = -1
        best_key: tuple[float, int, int] | None = None
        for k in range(num_cells):
            if cell_tok[k] + t_i <= max_token_len:
                key = (cell_cost[k], cell_tok[k], k)
                if best_key is None or key < best_key:
                    best_key = key
                    best_k = k
        if best_k < 0:
            return None
        cells[best_k].append(item)
        cell_tok[best_k] += t_i
        cell_cost[best_k] += c_i
    return cells


def _pack_fixed_cells_randomized(
    seqlens: Sequence[int],
    dense_costs: Sequence[float],
    num_cells: int,
    max_token_len: int,
    rng: np.random.Generator,
    window_width: int = 4,
) -> list[list[int]] | None:
    """RoutePack-style ``WindowShuffle`` + ``RandomizedBestFit`` feasible cell generator."""
    n = len(seqlens)
    if num_cells <= 0 or num_cells > n:
        return None
    remaining = sorted(range(n), key=lambda i: (-seqlens[i], -dense_costs[i], i))
    if seqlens[remaining[0]] > max_token_len:
        return None

    order: list[int] = []
    w = max(1, int(window_width))
    while remaining:
        pick = int(rng.integers(0, min(w, len(remaining))))
        order.append(remaining.pop(pick))

    cells: list[list[int]] = [[order[k]] for k in range(num_cells)]
    cell_tok = [int(seqlens[order[k]]) for k in range(num_cells)]
    cell_cost = [float(dense_costs[order[k]]) for k in range(num_cells)]

    for item in order[num_cells:]:
        t_i = int(seqlens[item])
        c_i = float(dense_costs[item])
        feasible = [k for k in range(num_cells) if cell_tok[k] + t_i <= max_token_len]
        if not feasible:
            return None
        feasible.sort(key=lambda k: (cell_cost[k], -cell_tok[k], len(cells[k]), k))
        top_k = min(w, len(feasible))
        if top_k == 1:
            chosen = feasible[0]
        else:
            weights = np.array([1.0 / (idx + 1) for idx in range(top_k)], dtype=np.float64)
            weights /= weights.sum()
            chosen = feasible[int(rng.choice(top_k, p=weights))]
        cells[chosen].append(item)
        cell_tok[chosen] += t_i
        cell_cost[chosen] += c_i
    return cells


def _build_sync_tier_aligned_grid(
    flat_cells: list[list[int]],
    dense_costs: Sequence[float],
    phys_counts: torch.Tensor,
    num_rows: int,
    ep_groups: Sequence[Sequence[int]],
    sync_groups: Sequence[Sequence[int]],
    *,
    max_token_len: int,
    lam: float,
    stage_slices: list[list[int]] | None = None,
) -> list[list[list[int]]]:
    """Build homogeneous dense-tier rows sized to each Sync Domain ``|S_c|`` and LPT-balance across domains.

    - Under Megatron/ZeRO-2 (``|G_c| == 1``): ``|S_c| == G``, producing shard-independent dense tiers.
    - Under FSDP2/VeOmni Full-Shard (``C_sync == 1``): ``|S_c| == D``, keeping all DP ranks aligned on
      the exact same dense tier per row while complementarily pairing cells across the ``M`` EP groups
      within each row.
    - Under HSDP (``1 < C_sync < M``): aligns dense tiers inside each HSDP replica and balances
      independent replicas via LPT.
    """
    num_sync = len(sync_groups)
    g_size = len(ep_groups[0])
    sync_sizes = {len(sg) for sg in sync_groups}
    dp_size = sum(len(g) for g in ep_groups)
    if len(sync_sizes) != 1:
        return _build_dense_baseline_grid(flat_cells, dense_costs, num_rows, ep_groups)

    eps_per_sync = len(sync_groups[0])
    dps_per_sync = eps_per_sync * g_size
    has_moe = phys_counts.shape[1] > 0 and phys_counts.shape[2] > 0 and lam > 0.0
    inv_cap = 1.0 / float(max(1, max_token_len))

    cell_a = [sum(dense_costs[i] for i in c) for c in flat_cells]
    cell_q = (
        torch.stack([phys_counts[c].sum(dim=0) for c in flat_cells], dim=0)
        if has_moe
        else torch.zeros((len(flat_cells), 0, 0), dtype=torch.float32)
    )
    ranked = sorted(range(len(flat_cells)), key=lambda k: (-cell_a[k], k))

    # Build S = R* * num_sync homogeneous sync-domain rows, each partitioned into eps_per_sync EP groups of g_size.
    num_sync_rows = num_rows * num_sync
    # sync_rows[s_idx] = list of eps_per_sync lists, each of length g_size (cell indices)
    sync_rows: list[list[list[int]]] = []
    pos = 0

    def _pair_into_ep_buckets(cell_idxs: list[int], num_buckets: int) -> list[list[int]]:
        """Distribute ``num_buckets * g_size`` iso-dense cells across ``num_buckets`` EP groups."""
        if not has_moe or num_buckets <= 1 or g_size <= 1:
            return [cell_idxs[b * g_size : (b + 1) * g_size] for b in range(num_buckets)]
        sub_e = _reduce_layer_peaks(cell_q[cell_idxs].amax(dim=-1), stage_slices, inv_cap).tolist()
        sub_order = [cell_idxs[i] for i in sorted(range(len(cell_idxs)), key=lambda i: (-sub_e[i], i))]
        buckets: list[list[int]] = [[sub_order[b]] for b in range(num_buckets)]
        b_w = torch.stack([cell_q[sub_order[b]] for b in range(num_buckets)], dim=0)  # [B, L, P]
        b_e = _reduce_layer_peaks(b_w.amax(dim=-1), stage_slices, inv_cap)
        b_fill = [1] * num_buckets
        for k in sub_order[num_buckets:]:
            open_b = [b for b in range(num_buckets) if b_fill[b] < g_size]
            open_idx = torch.tensor(open_b, dtype=torch.long)
            cand_w = b_w[open_idx] + cell_q[k].unsqueeze(0)
            cand_e = _reduce_layer_peaks(cand_w.amax(dim=-1), stage_slices, inv_cap)
            delta_e = cand_e - b_e[open_idx]
            # Favor lowering current max bucket peak as well as minimal delta_e
            key = cand_e + 0.1 * delta_e
            best_pos = int(torch.argmin(key).item())
            best_b = open_b[best_pos]
            buckets[best_b].append(k)
            b_w[best_b] = cand_w[best_pos]
            b_e[best_b] = cand_e[best_pos]
            b_fill[best_b] += 1
        return buckets

    while pos < len(ranked):
        a0 = cell_a[ranked[pos]]
        end = pos + 1
        while end < len(ranked) and abs(cell_a[ranked[end]] - a0) <= 1e-6:
            end += 1
        plateau_len = end - pos
        full_sync_rows = plateau_len // dps_per_sync
        if full_sync_rows >= 1:
            sub_cells = ranked[pos : pos + full_sync_rows * dps_per_sync]
            all_buckets = _pair_into_ep_buckets(sub_cells, full_sync_rows * eps_per_sync)
            for sr in range(full_sync_rows):
                sync_rows.append(all_buckets[sr * eps_per_sync : (sr + 1) * eps_per_sync])
            pos += full_sync_rows * dps_per_sync
        else:
            chunk_cells = ranked[pos : pos + dps_per_sync]
            if len(chunk_cells) == dps_per_sync:
                sync_rows.append(_pair_into_ep_buckets(chunk_cells, eps_per_sync))
                pos += dps_per_sync
            else:
                break

    assert len(sync_rows) == num_sync_rows

    # Score each completed sync-domain row and LPT-assign to the num_sync domains
    row_costs: list[tuple[float, int]] = []
    for s_idx, ep_buckets in enumerate(sync_rows):
        a_s = max(cell_a[k] for b in ep_buckets for k in b)
        if has_moe:
            w_ep = torch.stack([cell_q[b].sum(dim=0) for b in ep_buckets], dim=0)  # [M_c, L, P]
            e_s = _compute_sync_domain_moe_cost(w_ep, stage_slices, inv_cap)
        else:
            e_s = 0.0
        row_costs.append((a_s + lam * e_s, s_idx))
    row_costs.sort(key=lambda x: (-x[0], x[1]))

    sync_u = [0.0] * num_sync
    sync_assigned: list[list[int]] = [[] for _ in range(num_sync)]
    for j_s, s_idx in row_costs:
        best_c = min((c for c in range(num_sync) if len(sync_assigned[c]) < num_rows), key=lambda c: (sync_u[c], c))
        sync_assigned[best_c].append(s_idx)
        sync_u[best_c] += j_s

    grid: list[list[list[int]]] = [[[] for _ in range(num_rows)] for _ in range(dp_size)]
    for c in range(num_sync):
        for r, s_idx in enumerate(sync_assigned[c]):
            ep_buckets = sync_rows[s_idx]
            for loc_g, g in enumerate(sync_groups[c]):
                for loc_d, k in enumerate(ep_buckets[loc_g]):
                    dp_rank = ep_groups[g][loc_d]
                    grid[dp_rank][r] = list(flat_cells[k])
    return grid


def _build_dense_baseline_grid(
    flat_cells: list[list[int]],
    dense_costs: Sequence[float],
    num_rows: int,
    ep_groups: Sequence[Sequence[int]],
) -> list[list[list[int]]]:
    """Place ``R* * D`` cells into ``(dp_rank, row)`` by pure dense alignment across rows/shards."""
    dp_size = sum(len(g) for g in ep_groups)
    num_shards = len(ep_groups)
    g_size = len(ep_groups[0])
    cell_a = [sum(dense_costs[i] for i in c) for c in flat_cells]
    ranked = sorted(range(len(flat_cells)), key=lambda k: (-cell_a[k], k))

    grid: list[list[list[int]]] = [[[] for _ in range(num_rows)] for _ in range(dp_size)]
    row_buckets = [ranked[r * dp_size : (r + 1) * dp_size] for r in range(num_rows)]
    for r in range(num_rows):
        bucket = row_buckets[r]
        shard_order = list(range(num_shards)) if (r % 2 == 0) else list(range(num_shards - 1, -1, -1))
        pos = 0
        for s_idx in range(g_size):
            for g in shard_order:
                d = ep_groups[g][s_idx]
                grid[d][r] = list(flat_cells[bucket[pos]])
                pos += 1
    return grid


def _edp_aware_pair_cells(
    flat_cells: list[list[int]],
    dense_costs: Sequence[float],
    phys_counts: torch.Tensor,
    num_rows: int,
    ep_groups: Sequence[Sequence[int]],
    sync_groups: Sequence[Sequence[int]],
    *,
    max_token_len: int,
    lam: float,
    order_mode: str = "dense",
    anchor_first: bool = True,
    stage_slices: list[list[int]] | None = None,
) -> list[list[list[int]]]:
    """Assign ``K = R* * D`` completed cells onto ``(row r, EP group g, DP slot d)`` via sync-aware EDPAwarePair."""
    num_cells = len(flat_cells)
    num_shards = len(ep_groups)
    num_sync = len(sync_groups)
    g_size = len(ep_groups[0])
    dp_size = num_shards * g_size
    num_layers, num_phys = int(phys_counts.shape[1]), int(phys_counts.shape[2])
    has_moe = num_layers > 0 and num_phys > 0 and lam > 0.0
    inv_cap = 1.0 / float(max(1, max_token_len))

    ep_to_sync = [0] * num_shards
    for c_idx, sg in enumerate(sync_groups):
        for g in sg:
            ep_to_sync[g] = c_idx

    cell_a = [sum(dense_costs[i] for i in c) for c in flat_cells]
    cell_q = (
        torch.stack([phys_counts[c].sum(dim=0) for c in flat_cells], dim=0)
        if has_moe
        else torch.zeros((num_cells, 0, 0), dtype=torch.float32)
    )
    cell_e = _reduce_layer_peaks(cell_q.amax(dim=-1), stage_slices, inv_cap).tolist() if has_moe else [0.0] * num_cells

    if order_mode == "moe_peak":
        cell_order = sorted(range(num_cells), key=lambda k: (-cell_e[k], -cell_a[k], k))
    elif order_mode == "dense":
        cell_order = sorted(range(num_cells), key=lambda k: (-cell_a[k], -cell_e[k], k))
    else:
        cell_order = sorted(range(num_cells), key=lambda k: (-(cell_a[k] + lam * cell_e[k]), -cell_a[k], k))

    num_slots = num_rows * num_shards
    slot_fill = [0] * num_slots
    slot_w = torch.zeros((num_rows, num_shards, num_layers, num_phys), dtype=torch.float32)
    sync_a = torch.zeros((num_rows, num_sync), dtype=torch.float64)
    sync_e = torch.zeros((num_rows, num_sync), dtype=torch.float64)
    sync_u = torch.zeros(num_sync, dtype=torch.float64)
    # Exact monotonic cache for O(1) vectorized evaluation across arbitrary sync_groups:
    # since cell_q >= 0, adding a cell to (r, g) monotonically raises E_{r,g} while leaving
    # all other g' in sync_groups[c] unchanged, so max(new_E_{r,g}, old_E_{r,c}) is exact.
    sync_worst_peak = torch.zeros((num_rows, num_sync), dtype=torch.float32)

    grid: list[list[list[int]]] = [[[] for _ in range(num_rows)] for _ in range(dp_size)]

    def _place(k_idx: int, r: int, g: int) -> None:
        slot_idx = r * num_shards + g
        local_slot = slot_fill[slot_idx]
        dp_rank = ep_groups[g][local_slot]
        grid[dp_rank][r] = list(flat_cells[k_idx])
        slot_fill[slot_idx] = local_slot + 1

        c = ep_to_sync[g]
        old_a = float(sync_a[r, c].item())
        old_e = float(sync_e[r, c].item())
        new_a = max(old_a, cell_a[k_idx])
        if has_moe:
            slot_w[r, g] = slot_w[r, g] + cell_q[k_idx]
            g_peaks = slot_w[r, g].amax(dim=-1)
            g_max = float(g_peaks.amax().item())
            if g_max > float(sync_worst_peak[r, c].item()):
                sync_worst_peak[r, c] = g_max
            g_e = float(_reduce_layer_peaks(g_peaks, stage_slices, inv_cap).item())
            new_e = max(old_e, g_e)
        else:
            new_e = 0.0
        sync_a[r, c] = new_a
        sync_e[r, c] = new_e
        sync_u[c] += (new_a - old_a) + lam * (new_e - old_e)

    remaining_cells = list(cell_order)
    if anchor_first and g_size > 1:
        anchored: set[int] = set()
        shard_total_q = torch.zeros((num_shards, num_layers * num_phys), dtype=torch.float32)
        for r in range(num_rows):
            tier_anchors = [cell_order[r * dp_size + idx_g] for idx_g in range(num_shards)]
            if num_shards == 1 or not has_moe:
                for g_idx, k_anchor in enumerate(tier_anchors):
                    _place(k_anchor, r, g_idx)
                    anchored.add(k_anchor)
            else:
                flat_anchors = cell_q[tier_anchors].reshape(num_shards, -1)
                cost_mat = (shard_total_q @ flat_anchors.T).to(dtype=torch.float64)
                perm_m = _linear_sum_assignment(cost_mat)
                for g_idx in range(num_shards):
                    k_anchor = tier_anchors[perm_m[g_idx]]
                    _place(k_anchor, r, g_idx)
                    shard_total_q[g_idx] += flat_anchors[perm_m[g_idx]]
                    anchored.add(k_anchor)
        remaining_cells = [k for k in cell_order if k not in anchored]

    ep_to_sync_t = torch.tensor(ep_to_sync, dtype=torch.long)

    for k in remaining_cells:
        open_slots = [s for s in range(num_slots) if slot_fill[s] < g_size]
        a_k = cell_a[k]
        cur_max_u = float(sync_u.max().item())

        rs = [s // num_shards for s in open_slots]
        gs = [s % num_shards for s in open_slots]
        r_idx = torch.tensor(rs, dtype=torch.long)
        g_idx = torch.tensor(gs, dtype=torch.long)
        c_idx = ep_to_sync_t[g_idx]

        old_a = sync_a[r_idx, c_idx]
        old_e = sync_e[r_idx, c_idx]
        delta_a = torch.clamp_min(a_k - old_a, 0.0)
        if has_moe:
            cand_w = slot_w[r_idx, g_idx] + cell_q[k].unsqueeze(0)
            cand_peaks = cand_w.amax(dim=-1)  # [S, L]
            cand_ep_e = _reduce_layer_peaks(cand_peaks, stage_slices, inv_cap)
            cand_e = torch.maximum(old_e, cand_ep_e)
            delta_e = cand_e - old_e
            worst_peak = (
                torch.maximum(sync_worst_peak[r_idx, c_idx], cand_peaks.amax(dim=-1)).to(dtype=torch.float64) * inv_cap
            )
        else:
            delta_e = torch.zeros_like(delta_a)
            worst_peak = torch.zeros_like(delta_a)

        delta_j = delta_a + lam * delta_e
        new_u = sync_u[c_idx] + delta_j
        new_max_u = torch.clamp_min(new_u, cur_max_u)
        key = new_max_u + 1e-3 * delta_j + 1e-6 * worst_peak
        best_pos = int(torch.argmin(key).item())
        _place(k, rs[best_pos], gs[best_pos])

    return grid


class _GridState:
    """Mutable exact state of a ``(dp_rank, row)`` schedule supporting decoupled ``(ep_groups, sync_groups)``."""

    def __init__(
        self,
        cells: list[list[list[int]]],
        seqlens: Sequence[int],
        dense_costs: Sequence[float],
        phys_counts: torch.Tensor,
        ep_groups: Sequence[Sequence[int]],
        sync_groups: Sequence[Sequence[int]],
        max_token_len: int,
        lam: float,
        stage_slices: list[list[int]] | None = None,
    ) -> None:
        self.seqlens = seqlens
        self.dense_costs = dense_costs
        self.phys_counts = phys_counts  # [N, L, P] (L=0, P=0 for Dense-only)
        self.ep_groups = [list(g) for g in ep_groups]
        self.sync_groups = [list(sg) for sg in sync_groups]
        self.num_shards = len(self.ep_groups)
        self.num_sync = len(self.sync_groups)
        self.g_size = len(self.ep_groups[0])
        self.dp_size = self.num_shards * self.g_size
        self.num_rows = len(cells[0])
        self.max_token_len = max_token_len
        self.inv_cap = 1.0 / float(max(1, max_token_len))
        self.lam = lam
        self.stage_slices = stage_slices
        self.num_layers = int(phys_counts.shape[1])
        self.num_phys = int(phys_counts.shape[2])
        self.has_moe = self.num_layers > 0 and self.num_phys > 0 and lam > 0.0

        self.dp_to_ep = [0] * self.dp_size
        for g, group in enumerate(self.ep_groups):
            for d in group:
                self.dp_to_ep[d] = g

        self.ep_to_sync = [0] * self.num_shards
        self.sync_dps: list[list[int]] = []
        for c, sg in enumerate(self.sync_groups):
            dps_c: list[int] = []
            for g in sg:
                self.ep_to_sync[g] = c
                dps_c.extend(self.ep_groups[g])
            self.sync_dps.append(dps_c)
        self.dp_to_sync = [self.ep_to_sync[self.dp_to_ep[d]] for d in range(self.dp_size)]

        self.cells: list[list[list[int]]] = [
            [list(cells[d][r]) for r in range(self.num_rows)] for d in range(self.dp_size)
        ]
        self.cell_tok = np.zeros((self.dp_size, self.num_rows), dtype=np.int64)
        self.cell_a = np.zeros((self.dp_size, self.num_rows), dtype=np.float64)
        self.cell_q = torch.zeros((self.dp_size, self.num_rows, self.num_layers, self.num_phys), dtype=torch.float32)

        for d in range(self.dp_size):
            for r in range(self.num_rows):
                items = self.cells[d][r]
                self.cell_tok[d, r] = sum(seqlens[i] for i in items)
                self.cell_a[d, r] = sum(dense_costs[i] for i in items)
                if items and self.has_moe:
                    self.cell_q[d, r] = phys_counts[items].sum(dim=0)

        self.row_w = torch.zeros((self.num_rows, self.num_shards, self.num_layers, self.num_phys), dtype=torch.float32)
        self.sync_a = np.zeros((self.num_rows, self.num_sync), dtype=np.float64)
        self.sync_e = np.zeros((self.num_rows, self.num_sync), dtype=np.float64)
        self.sync_j = np.zeros((self.num_rows, self.num_sync), dtype=np.float64)
        self.sync_u = np.zeros(self.num_sync, dtype=np.float64)

        for r in range(self.num_rows):
            for g, group in enumerate(self.ep_groups):
                if self.has_moe:
                    self.row_w[r, g] = self.cell_q[group, r].sum(dim=0)
            for c in range(self.num_sync):
                self._recompute_sync_row_from_row_w(r, c)
        for c in range(self.num_sync):
            self.sync_u[c] = float(self.sync_j[:, c].sum())

    def _recompute_sync_row_from_row_w(self, r: int, c: int) -> None:
        a_rc = float(self.cell_a[self.sync_dps[c], r].max())
        if self.has_moe:
            e_rc = _compute_sync_domain_moe_cost(self.row_w[r, self.sync_groups[c]], self.stage_slices, self.inv_cap)
        else:
            e_rc = 0.0
        self.sync_a[r, c] = a_rc
        self.sync_e[r, c] = e_rc
        self.sync_j[r, c] = a_rc + self.lam * e_rc

    def _recompute_ep_and_sync_row(self, r: int, g: int) -> None:
        if self.has_moe:
            self.row_w[r, g] = self.cell_q[self.ep_groups[g], r].sum(dim=0)
        self._recompute_sync_row_from_row_w(r, self.ep_to_sync[g])

    def score(self) -> tuple[float, float, float]:
        return (
            float(self.sync_u.max()),
            float(self.sync_u.sum()),
            float(self.sync_j.max()),
        )

    def _eval_one_row_score(self, r: int, c: int, new_j: float) -> tuple[float, float, float]:
        old_j = self.sync_j[r, c]
        dj = new_j - old_j
        u_vals = self.sync_u.copy()
        u_vals[c] += dj
        s0 = float(u_vals.max())
        s1 = float(u_vals.sum())
        cur_max_j = float(self.sync_j.max())
        if new_j >= cur_max_j:
            s2 = new_j
        elif old_j < cur_max_j - 1e-12:
            s2 = cur_max_j
        else:
            tmp = self.sync_j.copy()
            tmp[r, c] = new_j
            s2 = float(tmp.max())
        return (s0, s1, s2)

    def _eval_two_row_score(
        self, r1: int, c1: int, new_j1: float, r2: int, c2: int, new_j2: float
    ) -> tuple[float, float, float]:
        if r1 == r2 and c1 == c2:
            return self._eval_one_row_score(r1, c1, new_j1)
        old_j1 = self.sync_j[r1, c1]
        old_j2 = self.sync_j[r2, c2]
        u_vals = self.sync_u.copy()
        u_vals[c1] += new_j1 - old_j1
        u_vals[c2] += new_j2 - old_j2
        s0 = float(u_vals.max())
        s1 = float(u_vals.sum())
        cur_max_j = float(self.sync_j.max())
        cand_max_pair = new_j1 if new_j1 >= new_j2 else new_j2
        if cand_max_pair >= cur_max_j:
            s2 = cand_max_pair
        elif old_j1 < cur_max_j - 1e-12 and old_j2 < cur_max_j - 1e-12:
            s2 = cur_max_j
        else:
            tmp = self.sync_j.copy()
            tmp[r1, c1] = new_j1
            tmp[r2, c2] = new_j2
            s2 = float(tmp.max())
        return (s0, s1, s2)

    def _new_sync_row_dense_max(self, r: int, c: int, changed_d: int, new_a_d: float) -> float:
        best = new_a_d
        for d in self.sync_dps[c]:
            if d != changed_d and self.cell_a[d, r] > best:
                best = float(self.cell_a[d, r])
        return best

    def _eval_sync_e_with_replaced_ep(self, r: int, c: int, g: int, new_w_g: torch.Tensor) -> float:
        if not self.has_moe:
            return 0.0
        sg = self.sync_groups[c]
        new_g_e = float(_reduce_layer_peaks(new_w_g.amax(dim=-1), self.stage_slices, self.inv_cap).item())
        if len(sg) == 1:
            return new_g_e
        other_gs = [og for og in sg if og != g]
        other_e = float(
            _reduce_layer_peaks(self.row_w[r, other_gs].amax(dim=-1), self.stage_slices, self.inv_cap).max().item()
        )
        return max(new_g_e, other_e)

    def intra_sync_hungarian_polish(self, max_bcd_passes: int = 3) -> bool:
        """Exact ``R* x R*`` Hungarian BCD polish for every DP rank inside its sync domain ``c``."""
        if self.num_rows <= 1:
            return False
        any_improved = False
        r_count = self.num_rows
        for c, sg in enumerate(self.sync_groups):
            sync_dp_list = self.sync_dps[c]
            if len(sync_dp_list) <= 1:
                continue
            cur_u = self.sync_u[c]
            for _ in range(max_bcd_passes):
                pass_improved = False
                for g in sg:
                    other_gs = [og for og in sg if og != g]
                    for d in self.ep_groups[g]:
                        other_ds = [od for od in sync_dp_list if od != d]
                        other_a = self.cell_a[other_ds, :].max(axis=0)  # [R]
                        d_a = self.cell_a[d, :]  # [R]
                        cost = torch.from_numpy(np.maximum(other_a[:, None], d_a[None, :])).to(dtype=torch.float64)

                        if self.has_moe:
                            other_w_g = self.row_w[:, g] - self.cell_q[d, :]  # [R, L, P]
                            d_q = self.cell_q[d, :]  # [R, L, P]
                            e_cost = torch.empty((r_count, r_count), dtype=torch.float64)
                            if not other_gs:
                                chunk = 32
                                for r0 in range(0, r_count, chunk):
                                    r1 = min(r_count, r0 + chunk)
                                    comb = other_w_g[r0:r1, None, :, :] + d_q[None, :, :, :]
                                    e_cost[r0:r1] = _reduce_layer_peaks(
                                        comb.amax(dim=-1), self.stage_slices, self.inv_cap
                                    )
                            else:
                                other_ep_e = torch.stack(
                                    [
                                        _reduce_layer_peaks(
                                            self.row_w[:, og].amax(dim=-1), self.stage_slices, self.inv_cap
                                        )
                                        for og in other_gs
                                    ],
                                    dim=0,
                                ).amax(dim=0)  # [R]
                                chunk = 32
                                for r0 in range(0, r_count, chunk):
                                    r1 = min(r_count, r0 + chunk)
                                    comb = other_w_g[r0:r1, None, :, :] + d_q[None, :, :, :]
                                    g_e = _reduce_layer_peaks(comb.amax(dim=-1), self.stage_slices, self.inv_cap)
                                    e_cost[r0:r1] = torch.maximum(g_e, other_ep_e[r0:r1, None])
                            cost = cost + self.lam * e_cost

                        perm = _linear_sum_assignment(cost)
                        if perm == list(range(r_count)):
                            continue
                        new_u = float(sum(cost[r, perm[r]].item() for r in range(r_count)))
                        if new_u < cur_u - _SCORE_EPS:
                            self.cells[d] = [self.cells[d][m] for m in perm]
                            self.cell_tok[d] = self.cell_tok[d, perm]
                            self.cell_a[d] = self.cell_a[d, perm]
                            if self.has_moe:
                                self.cell_q[d] = self.cell_q[d, perm]
                            for r in range(r_count):
                                self._recompute_ep_and_sync_row(r, g)
                            self.sync_u[c] = float(self.sync_j[:, c].sum())
                            cur_u = self.sync_u[c]
                            pass_improved = True
                            any_improved = True
                if not pass_improved:
                    break
        return any_improved

    def intra_row_cross_ep_cell_swap_pass(self) -> bool:
        """Swap cells between different EP groups ``g1 != g2`` in the SAME ``(row r, sync_domain c)``.

        Zero-Dense-penalty P3 operator for FSDP2/VeOmni/HSDP: permuting cells among DP ranks in the
        same synchronized row leaves ``sync_a[r, c]`` 100% invariant while directly equalizing MoE
        peaks across the lockstep EP groups ``g in G_c``.
        """
        if not self.has_moe:
            return False
        any_improved = False
        for c, sg in enumerate(self.sync_groups):
            if len(sg) <= 1:
                continue
            for r in range(self.num_rows):
                for _ in range(len(sg) * 2):
                    cur_e = float(self.sync_e[r, c])
                    # Identify the busiest and lightest EP group in this row
                    ep_es = [
                        float(
                            _reduce_layer_peaks(self.row_w[r, g].amax(dim=-1), self.stage_slices, self.inv_cap).item()
                        )
                        for g in sg
                    ]
                    g_hi = sg[int(np.argmax(ep_es))]
                    g_lo = sg[int(np.argmin(ep_es))]
                    if g_hi == g_lo:
                        break
                    best_e = cur_e
                    best_pair: tuple[int, int] | None = None
                    other_gs = [og for og in sg if og != g_hi and og != g_lo]
                    other_row_e = (
                        float(
                            _reduce_layer_peaks(self.row_w[r, other_gs].amax(dim=-1), self.stage_slices, self.inv_cap)
                            .max()
                            .item()
                        )
                        if other_gs
                        else 0.0
                    )

                    w_hi_base = self.row_w[r, g_hi]
                    w_lo_base = self.row_w[r, g_lo]
                    for d1 in self.ep_groups[g_hi]:
                        q1 = self.cell_q[d1, r]
                        for d2 in self.ep_groups[g_lo]:
                            q2 = self.cell_q[d2, r]
                            nw_hi = w_hi_base - q1 + q2
                            nw_lo = w_lo_base - q2 + q1
                            e_hi = float(
                                _reduce_layer_peaks(nw_hi.amax(dim=-1), self.stage_slices, self.inv_cap).item()
                            )
                            e_lo = float(
                                _reduce_layer_peaks(nw_lo.amax(dim=-1), self.stage_slices, self.inv_cap).item()
                            )
                            cand_e = max(e_hi, e_lo, other_row_e)
                            if cand_e < best_e - _SCORE_EPS:
                                best_e = cand_e
                                best_pair = (d1, d2)

                    if best_pair is None:
                        break
                    d1, d2 = best_pair
                    self.cells[d1][r], self.cells[d2][r] = self.cells[d2][r], self.cells[d1][r]
                    self.cell_tok[d1, r], self.cell_tok[d2, r] = self.cell_tok[d2, r], self.cell_tok[d1, r]
                    self.cell_a[d1, r], self.cell_a[d2, r] = self.cell_a[d2, r], self.cell_a[d1, r]
                    q_tmp = self.cell_q[d1, r].clone()
                    self.cell_q[d1, r] = self.cell_q[d2, r]
                    self.cell_q[d2, r] = q_tmp
                    self.row_w[r, g_hi] = self.cell_q[self.ep_groups[g_hi], r].sum(dim=0)
                    self.row_w[r, g_lo] = self.cell_q[self.ep_groups[g_lo], r].sum(dim=0)
                    self._recompute_sync_row_from_row_w(r, c)
                    self.sync_u[c] = float(self.sync_j[:, c].sum())
                    any_improved = True
        return any_improved

    def cross_sync_domain_row_swap_pass(self) -> bool:
        """Swap entire matched sync-domain rows between bottleneck domain ``c_max`` and lighter domains."""
        if self.num_sync <= 1:
            return False
        if len({len(dps) for dps in self.sync_dps}) != 1:
            return False
        any_improved = False
        for _ in range(self.num_rows * self.num_sync):
            c_max = int(np.argmax(self.sync_u))
            cur_max_u = float(self.sync_u[c_max])
            best_max_u = cur_max_u
            best_swap: tuple[int, int, int] | None = None

            for r1 in range(self.num_rows):
                j1 = float(self.sync_j[r1, c_max])
                for c2 in range(self.num_sync):
                    if c2 == c_max:
                        continue
                    for r2 in range(self.num_rows):
                        j2 = float(self.sync_j[r2, c2])
                        if j1 <= j2 + _SCORE_EPS:
                            continue
                        new_u1 = float(self.sync_u[c_max]) - j1 + j2
                        new_u2 = float(self.sync_u[c2]) - j2 + j1
                        cand_pair_max = max(new_u1, new_u2)
                        if cand_pair_max < best_max_u - _SCORE_EPS:
                            other_max = max(
                                (float(self.sync_u[c]) for c in range(self.num_sync) if c != c_max and c != c2),
                                default=0.0,
                            )
                            cand_global_max = max(cand_pair_max, other_max)
                            if cand_global_max < best_max_u - _SCORE_EPS:
                                best_max_u = cand_global_max
                                best_swap = (r1, c2, r2)

            if best_swap is None:
                break
            r1, c2, r2 = best_swap
            for g1, g2 in zip(self.sync_groups[c_max], self.sync_groups[c2], strict=True):
                for d1, d2 in zip(self.ep_groups[g1], self.ep_groups[g2], strict=True):
                    self.cells[d1][r1], self.cells[d2][r2] = self.cells[d2][r2], self.cells[d1][r1]
                    self.cell_tok[d1, r1], self.cell_tok[d2, r2] = self.cell_tok[d2, r2], self.cell_tok[d1, r1]
                    self.cell_a[d1, r1], self.cell_a[d2, r2] = self.cell_a[d2, r2], self.cell_a[d1, r1]
                    if self.has_moe:
                        q_tmp = self.cell_q[d1, r1].clone()
                        self.cell_q[d1, r1] = self.cell_q[d2, r2]
                        self.cell_q[d2, r2] = q_tmp
                if self.has_moe:
                    w_tmp = self.row_w[r1, g1].clone()
                    self.row_w[r1, g1] = self.row_w[r2, g2]
                    self.row_w[r2, g2] = w_tmp
            self.sync_a[r1, c_max], self.sync_a[r2, c2] = self.sync_a[r2, c2], self.sync_a[r1, c_max]
            self.sync_e[r1, c_max], self.sync_e[r2, c2] = self.sync_e[r2, c2], self.sync_e[r1, c_max]
            self.sync_j[r1, c_max], self.sync_j[r2, c2] = self.sync_j[r2, c2], self.sync_j[r1, c_max]
            self.sync_u[c_max] = float(self.sync_j[:, c_max].sum())
            self.sync_u[c2] = float(self.sync_j[:, c2].sum())
            any_improved = True
        return any_improved

    def cross_shard_cell_swap_pass(self, max_swaps: int = 6) -> bool:
        """Swap complete cells between bottleneck sync domain ``c_max`` and lighter sync domains."""
        if self.num_sync <= 1:
            return False
        any_improved = False
        for _ in range(min(max_swaps, self.num_rows)):
            cur_score = self.score()
            c_max = int(np.argmax(self.sync_u))
            heavy_rows = np.argsort(-self.sync_j[:, c_max])[: min(6, self.num_rows)].tolist()
            other_syncs = sorted([c for c in range(self.num_sync) if c != c_max], key=lambda c: self.sync_u[c])

            best_move: tuple[int, int, int, int] | None = None
            best_score = cur_score

            target_cells: list[tuple[int, int, int, int]] = []  # (r2, c2, g2, d2)
            for c2 in other_syncs[: min(4, len(other_syncs))]:
                light_rows = np.argsort(self.sync_j[:, c2])[: min(6, self.num_rows)].tolist()
                for r2 in light_rows:
                    for g2 in self.sync_groups[c2]:
                        for d2 in self.ep_groups[g2]:
                            target_cells.append((r2, c2, g2, d2))
            if not target_cells:
                break

            for r1 in heavy_rows:
                for g1 in self.sync_groups[c_max]:
                    for d1 in self.ep_groups[g1]:
                        a1 = float(self.cell_a[d1, r1])
                        other_a1 = self._new_sync_row_dense_max(r1, c_max, d1, 0.0)
                        q1 = self.cell_q[d1, r1]
                        w1_minus = self.row_w[r1, g1] - q1 if self.has_moe else None

                        for r2, c2, g2, d2 in target_cells:
                            a2 = float(self.cell_a[d2, r2])
                            other_a2 = self._new_sync_row_dense_max(r2, c2, d2, 0.0)
                            new_a1 = max(other_a1, a2)
                            new_a2 = max(other_a2, a1)
                            if self.has_moe and w1_minus is not None:
                                q2 = self.cell_q[d2, r2]
                                new_e1 = self._eval_sync_e_with_replaced_ep(r1, c_max, g1, w1_minus + q2)
                                new_e2 = self._eval_sync_e_with_replaced_ep(r2, c2, g2, self.row_w[r2, g2] - q2 + q1)
                            else:
                                new_e1 = 0.0
                                new_e2 = 0.0
                            cand_score = self._eval_two_row_score(
                                r1, c_max, new_a1 + self.lam * new_e1, r2, c2, new_a2 + self.lam * new_e2
                            )
                            if _score_less(cand_score, best_score):
                                best_score = cand_score
                                best_move = (r1, d1, r2, d2)

            if best_move is None:
                break
            r1, d1, r2, d2 = best_move
            g1, g2 = self.dp_to_ep[d1], self.dp_to_ep[d2]
            c1, c2 = self.ep_to_sync[g1], self.ep_to_sync[g2]
            self.cells[d1][r1], self.cells[d2][r2] = self.cells[d2][r2], self.cells[d1][r1]
            self.cell_tok[d1, r1], self.cell_tok[d2, r2] = self.cell_tok[d2, r2], self.cell_tok[d1, r1]
            self.cell_a[d1, r1], self.cell_a[d2, r2] = self.cell_a[d2, r2], self.cell_a[d1, r1]
            if self.has_moe:
                q_tmp = self.cell_q[d1, r1].clone()
                self.cell_q[d1, r1] = self.cell_q[d2, r2]
                self.cell_q[d2, r2] = q_tmp
            self._recompute_ep_and_sync_row(r1, g1)
            self._recompute_ep_and_sync_row(r2, g2)
            self.sync_u[c1] = float(self.sync_j[:, c1].sum())
            self.sync_u[c2] = float(self.sync_j[:, c2].sum())
            any_improved = True
        return any_improved

    def intra_row_dense_rebalance_pass(self) -> bool:
        """Move/swap trajectories within the SAME ``(row r, ep_group g)`` to shrink ``sync_a[r, c]``.

        Leaves ``row_w[r, g]`` and ``sync_e[r, c]`` 100% invariant (zero MoE penalty!).
        """
        any_improved = False
        for c, sg in enumerate(self.sync_groups):
            sync_dp_list = self.sync_dps[c]
            if len(sync_dp_list) <= 1:
                continue
            for r in range(self.num_rows):
                while True:
                    d_max = max(sync_dp_list, key=lambda d: self.cell_a[d, r])
                    g_of_max = self.dp_to_ep[d_max]
                    # Only move/swap inside the same EP group (when MoE is active) so row_w[r, g] is invariant;
                    # for pure Dense (no MoE), any DP rank in sync_dp_list is eligible!
                    partners = self.ep_groups[g_of_max] if self.has_moe else sync_dp_list
                    if len(partners) <= 1:
                        break
                    d_min = min(partners, key=lambda d: self.cell_a[d, r])
                    if d_max == d_min:
                        break
                    cur_a = float(self.sync_a[r, c])
                    best_a = cur_a
                    best_action: tuple[str, int, int] | None = None

                    if len(self.cells[d_max][r]) > 1:
                        for pos_i, item_i in enumerate(self.cells[d_max][r]):
                            if self.cell_tok[d_min, r] + self.seqlens[item_i] <= self.max_token_len:
                                new_a_max = self.cell_a[d_max, r] - self.dense_costs[item_i]
                                new_a_min = self.cell_a[d_min, r] + self.dense_costs[item_i]
                                cand_peak = max(new_a_max, new_a_min)
                                for od in sync_dp_list:
                                    if od != d_max and od != d_min and self.cell_a[od, r] > cand_peak:
                                        cand_peak = float(self.cell_a[od, r])
                                if cand_peak < best_a - _SCORE_EPS:
                                    best_a = cand_peak
                                    best_action = ("reloc", pos_i, -1)

                    for pos_i, item_i in enumerate(self.cells[d_max][r]):
                        ti, ai = self.seqlens[item_i], self.dense_costs[item_i]
                        for pos_j, item_j in enumerate(self.cells[d_min][r]):
                            tj, aj = self.seqlens[item_j], self.dense_costs[item_j]
                            if ai <= aj:
                                continue
                            if (
                                self.cell_tok[d_max, r] - ti + tj <= self.max_token_len
                                and self.cell_tok[d_min, r] - tj + ti <= self.max_token_len
                            ):
                                new_a_max = self.cell_a[d_max, r] - ai + aj
                                new_a_min = self.cell_a[d_min, r] - aj + ai
                                cand_peak = max(new_a_max, new_a_min)
                                for od in sync_dp_list:
                                    if od != d_max and od != d_min and self.cell_a[od, r] > cand_peak:
                                        cand_peak = float(self.cell_a[od, r])
                                if cand_peak < best_a - _SCORE_EPS:
                                    best_a = cand_peak
                                    best_action = ("swap", pos_i, pos_j)

                    if best_action is None:
                        break
                    kind, pos_i, pos_j = best_action
                    if kind == "reloc":
                        item_i = self.cells[d_max][r].pop(pos_i)
                        self.cells[d_min][r].append(item_i)
                        self.cell_tok[d_max, r] -= self.seqlens[item_i]
                        self.cell_tok[d_min, r] += self.seqlens[item_i]
                        self.cell_a[d_max, r] -= self.dense_costs[item_i]
                        self.cell_a[d_min, r] += self.dense_costs[item_i]
                        if self.has_moe:
                            self.cell_q[d_max, r] -= self.phys_counts[item_i]
                            self.cell_q[d_min, r] += self.phys_counts[item_i]
                    else:
                        item_i = self.cells[d_max][r][pos_i]
                        item_j = self.cells[d_min][r][pos_j]
                        self.cells[d_max][r][pos_i] = item_j
                        self.cells[d_min][r][pos_j] = item_i
                        dt = self.seqlens[item_j] - self.seqlens[item_i]
                        da = self.dense_costs[item_j] - self.dense_costs[item_i]
                        self.cell_tok[d_max, r] += dt
                        self.cell_tok[d_min, r] -= dt
                        self.cell_a[d_max, r] += da
                        self.cell_a[d_min, r] -= da
                        if self.has_moe:
                            dq = self.phys_counts[item_j] - self.phys_counts[item_i]
                            self.cell_q[d_max, r] += dq
                            self.cell_q[d_min, r] -= dq
                    self.sync_a[r, c] = best_a
                    self.sync_j[r, c] = best_a + self.lam * self.sync_e[r, c]
                    self.sync_u[c] = float(self.sync_j[:, c].sum())
                    any_improved = True
        return any_improved

    def trajectory_refine_pass(self, max_moves: int = 8) -> bool:
        """Bottleneck-guided trajectory relocate & swap across rows, EP groups, and sync domains."""
        any_improved = False
        for _ in range(max_moves):
            cur_score = self.score()
            c_max = int(np.argmax(self.sync_u))
            heavy_rows = np.argsort(-self.sync_j[:, c_max])[: min(3, self.num_rows)].tolist()

            culprits: list[tuple[float, int, int, int, int]] = []  # (pressure, r1, d1, pos_i, item_i)
            for r1 in heavy_rows:
                d_dense_peak = max(self.sync_dps[c_max], key=lambda d: self.cell_a[d, r1])
                layer_idx = torch.arange(self.num_layers, dtype=torch.long) if self.has_moe else None
                for g1 in self.sync_groups[c_max]:
                    peak_p = self.row_w[r1, g1].argmax(dim=-1) if self.has_moe else None
                    for d1 in self.ep_groups[g1]:
                        for pos_i, item_i in enumerate(self.cells[d1][r1]):
                            moe_contrib = (
                                float(self.phys_counts[item_i][layer_idx, peak_p].sum().item())
                                * self.inv_cap
                                * self.lam
                                if (self.has_moe and layer_idx is not None and peak_p is not None)
                                else 0.0
                            )
                            dense_contrib = self.dense_costs[item_i] if d1 == d_dense_peak else 0.0
                            culprits.append((moe_contrib + dense_contrib, r1, d1, pos_i, item_i))
            culprits.sort(key=lambda x: -x[0])
            culprits = culprits[:6]

            row_pairs = [
                (float(self.sync_u[c]), float(self.sync_j[r, c]), r, c)
                for c in range(self.num_sync)
                for r in range(self.num_rows)
            ]
            row_pairs.sort()
            target_cells: list[tuple[int, int, int, int]] = []  # (r2, c2, g2, d2)
            for _, _, r2, c2 in row_pairs[: min(8, len(row_pairs))]:
                for g2 in self.sync_groups[c2]:
                    ds_sorted = sorted(self.ep_groups[g2], key=lambda d: self.cell_a[d, r2])[: min(2, self.g_size)]
                    for d2 in ds_sorted:
                        target_cells.append((r2, c2, g2, d2))

            best_score = cur_score
            best_move: tuple | None = None

            for _, r1, d1, pos_i, item_i in culprits:
                g1 = self.dp_to_ep[d1]
                ti = int(self.seqlens[item_i])
                ai = float(self.dense_costs[item_i])
                qi = self.phys_counts[item_i]
                w1_minus_i = self.row_w[r1, g1] - qi if self.has_moe else None
                a1_minus_i = self._new_sync_row_dense_max(r1, c_max, d1, float(self.cell_a[d1, r1]) - ai)

                # --- 1) Relocate item_i: (r1, d1) -> (r2, d2) ---
                if len(self.cells[d1][r1]) > 1:
                    for r2, c2, g2, d2 in target_cells:
                        if (r2 == r1 and g2 == g1) or self.cell_tok[d2, r2] + ti > self.max_token_len:
                            continue
                        if r2 == r1 and c2 == c_max:
                            # Same sync row, different EP group: evaluate single sync row
                            a_same = max(a1_minus_i, float(self.cell_a[d2, r2]) + ai)
                            if self.has_moe and w1_minus_i is not None:
                                sg = self.sync_groups[c_max]
                                ep_w = self.row_w[r1, sg].clone()
                                ep_w[sg.index(g1)] = w1_minus_i
                                ep_w[sg.index(g2)] = self.row_w[r2, g2] + qi
                                e_same = _compute_sync_domain_moe_cost(ep_w, self.stage_slices, self.inv_cap)
                            else:
                                e_same = 0.0
                            cand_score = self._eval_one_row_score(r1, c_max, a_same + self.lam * e_same)
                        else:
                            e1_new = (
                                self._eval_sync_e_with_replaced_ep(r1, c_max, g1, w1_minus_i)
                                if (self.has_moe and w1_minus_i is not None)
                                else 0.0
                            )
                            a2_new = max(float(self.sync_a[r2, c2]), float(self.cell_a[d2, r2]) + ai)
                            e2_new = (
                                self._eval_sync_e_with_replaced_ep(r2, c2, g2, self.row_w[r2, g2] + qi)
                                if self.has_moe
                                else 0.0
                            )
                            cand_score = self._eval_two_row_score(
                                r1, c_max, a1_minus_i + self.lam * e1_new, r2, c2, a2_new + self.lam * e2_new
                            )
                        if _score_less(cand_score, best_score):
                            best_score = cand_score
                            best_move = ("reloc", r1, d1, pos_i, item_i, r2, d2)

                # --- 2) Swap item_i in (r1, d1) <-> item_j in (r2, d2) ---
                swap_meta: list[tuple[int, int, int, int, int, int]] = []  # (r2, c2, g2, d2, pos_j, item_j)
                for r2, c2, g2, d2 in target_cells:
                    if r2 == r1 and g2 == g1:
                        continue
                    for pos_j, item_j in enumerate(self.cells[d2][r2]):
                        tj = int(self.seqlens[item_j])
                        if (
                            self.cell_tok[d1, r1] - ti + tj <= self.max_token_len
                            and self.cell_tok[d2, r2] - tj + ti <= self.max_token_len
                        ):
                            swap_meta.append((r2, c2, g2, d2, pos_j, item_j))
                if len(swap_meta) > 48:
                    swap_meta.sort(key=lambda m: abs(int(self.seqlens[m[5]]) - ti))
                    swap_meta = swap_meta[:48]

                for r2, c2, g2, d2, pos_j, item_j in swap_meta:
                    aj = float(self.dense_costs[item_j])
                    qj = self.phys_counts[item_j]
                    if r2 == r1 and c2 == c_max:
                        new_a_d1 = float(self.cell_a[d1, r1]) - ai + aj
                        new_a_d2 = float(self.cell_a[d2, r2]) - aj + ai
                        a_same = max(new_a_d1, new_a_d2)
                        for od in self.sync_dps[c_max]:
                            if od != d1 and od != d2 and self.cell_a[od, r1] > a_same:
                                a_same = float(self.cell_a[od, r1])
                        if self.has_moe and w1_minus_i is not None:
                            sg = self.sync_groups[c_max]
                            ep_w = self.row_w[r1, sg].clone()
                            ep_w[sg.index(g1)] = w1_minus_i + qj
                            ep_w[sg.index(g2)] = self.row_w[r2, g2] - qj + qi
                            e_same = _compute_sync_domain_moe_cost(ep_w, self.stage_slices, self.inv_cap)
                        else:
                            e_same = 0.0
                        cand_score = self._eval_one_row_score(r1, c_max, a_same + self.lam * e_same)
                    else:
                        a1_new = self._new_sync_row_dense_max(r1, c_max, d1, float(self.cell_a[d1, r1]) - ai + aj)
                        a2_new = self._new_sync_row_dense_max(r2, c2, d2, float(self.cell_a[d2, r2]) - aj + ai)
                        if self.has_moe and w1_minus_i is not None:
                            e1_new = self._eval_sync_e_with_replaced_ep(r1, c_max, g1, w1_minus_i + qj)
                            e2_new = self._eval_sync_e_with_replaced_ep(r2, c2, g2, self.row_w[r2, g2] - qj + qi)
                        else:
                            e1_new = 0.0
                            e2_new = 0.0
                        cand_score = self._eval_two_row_score(
                            r1, c_max, a1_new + self.lam * e1_new, r2, c2, a2_new + self.lam * e2_new
                        )
                    if _score_less(cand_score, best_score):
                        best_score = cand_score
                        best_move = ("swap", r1, d1, pos_i, item_i, r2, d2, pos_j, item_j)

            if best_move is None:
                break

            if best_move[0] == "reloc":
                _, r1, d1, pos_i, item_i, r2, d2 = best_move
                g1, g2 = self.dp_to_ep[d1], self.dp_to_ep[d2]
                c1, c2 = self.ep_to_sync[g1], self.ep_to_sync[g2]
                self.cells[d1][r1].pop(pos_i)
                self.cells[d2][r2].append(item_i)
                ti, ai = int(self.seqlens[item_i]), float(self.dense_costs[item_i])
                self.cell_tok[d1, r1] -= ti
                self.cell_tok[d2, r2] += ti
                self.cell_a[d1, r1] -= ai
                self.cell_a[d2, r2] += ai
                if self.has_moe:
                    qi = self.phys_counts[item_i]
                    self.cell_q[d1, r1] -= qi
                    self.cell_q[d2, r2] += qi
            else:
                _, r1, d1, pos_i, item_i, r2, d2, pos_j, item_j = best_move
                g1, g2 = self.dp_to_ep[d1], self.dp_to_ep[d2]
                c1, c2 = self.ep_to_sync[g1], self.ep_to_sync[g2]
                self.cells[d1][r1][pos_i] = item_j
                self.cells[d2][r2][pos_j] = item_i
                dt = int(self.seqlens[item_j]) - int(self.seqlens[item_i])
                da = float(self.dense_costs[item_j]) - float(self.dense_costs[item_i])
                self.cell_tok[d1, r1] += dt
                self.cell_tok[d2, r2] -= dt
                self.cell_a[d1, r1] += da
                self.cell_a[d2, r2] -= da
                if self.has_moe:
                    dq = self.phys_counts[item_j] - self.phys_counts[item_i]
                    self.cell_q[d1, r1] += dq
                    self.cell_q[d2, r2] -= dq

            self._recompute_ep_and_sync_row(r1, g1)
            self._recompute_ep_and_sync_row(r2, g2)
            self.sync_u[c1] = float(self.sync_j[:, c1].sum())
            self.sync_u[c2] = float(self.sync_j[:, c2].sum())
            any_improved = True

        return any_improved

    def optimize_intra_row_node_locality(
        self,
        dp_local_ep_ranks: Sequence[Sequence[int]],
    ) -> tuple[float, float]:
        """Assign the ``G`` cells within each ``(row r, ep_group g)`` to DP slots minimizing inter-node tokens."""
        if not self.has_moe or self.g_size <= 1 or len(dp_local_ep_ranks) != self.dp_size:
            return 0.0, 0.0

        remote_masks = torch.ones((self.dp_size, self.num_phys), dtype=torch.float64)
        for d, local_ps in enumerate(dp_local_ep_ranks):
            for p in local_ps:
                if 0 <= int(p) < self.num_phys:
                    remote_masks[d, int(p)] = 0.0

        has_locality_diff = False
        for group in self.ep_groups:
            first_mask = remote_masks[group[0]]
            if any(not torch.equal(remote_masks[d], first_mask) for d in group[1:]):
                has_locality_diff = True
                break
        if not has_locality_diff:
            return 0.0, 0.0

        total_before = 0.0
        total_after = 0.0
        for group in self.ep_groups:
            grp_remote = remote_masks[group]  # [G, P]
            for r in range(self.num_rows):
                cell_p_totals = self.cell_q[group, r].sum(dim=1).to(dtype=torch.float64)  # [G, P]
                cost_mat = cell_p_totals @ grp_remote.T  # [G, G]
                before_row = float(cost_mat.diagonal().sum().item())
                perm = _linear_sum_assignment(cost_mat)
                after_row = float(sum(cost_mat[k, perm[k]].item() for k in range(self.g_size)))
                total_before += before_row
                total_after += min(before_row, after_row)

                if after_row < before_row - _SCORE_EPS:
                    old_cells = [self.cells[d][r] for d in group]
                    old_tok = [int(self.cell_tok[d, r]) for d in group]
                    old_a = [float(self.cell_a[d, r]) for d in group]
                    old_q = [self.cell_q[d, r].clone() for d in group]
                    for src_k, dst_j in enumerate(perm):
                        dst_d = group[dst_j]
                        self.cells[dst_d][r] = old_cells[src_k]
                        self.cell_tok[dst_d, r] = old_tok[src_k]
                        self.cell_a[dst_d, r] = old_a[src_k]
                        self.cell_q[dst_d, r] = old_q[src_k]
        return total_before, total_after

    def balance_cumulative_dp_slots(self) -> None:
        """Permute cells among DP ranks within each ``(row r, ep_group g)`` to equalize cumulative DP load.

        Strictly preserves ``sync_a[r, c]``, ``row_w[r, g]``, ``sync_e[r, c]``, and ``Score``.
        """
        if self.g_size <= 1:
            return
        for group in self.ep_groups:
            cum_a = [0.0] * self.g_size
            for r in range(self.num_rows):
                old_cells = [self.cells[d][r] for d in group]
                old_tok = [int(self.cell_tok[d, r]) for d in group]
                old_a = [float(self.cell_a[d, r]) for d in group]
                old_q = [self.cell_q[d, r].clone() for d in group] if self.has_moe else None
                cell_desc = sorted(range(self.g_size), key=lambda k: (-old_a[k], k))
                dp_asc = sorted(range(self.g_size), key=lambda j: (cum_a[j], j))
                for src_k, dst_j in zip(cell_desc, dp_asc, strict=True):
                    dst_d = group[dst_j]
                    self.cells[dst_d][r] = old_cells[src_k]
                    self.cell_tok[dst_d, r] = old_tok[src_k]
                    self.cell_a[dst_d, r] = old_a[src_k]
                    if self.has_moe and old_q is not None:
                        self.cell_q[dst_d, r] = old_q[src_k]
                    cum_a[dst_j] += old_a[src_k]

    def reorder_rows(self, mode: str = "largest_first") -> None:
        """Order execution rows synchronously per Sync Domain (``largest_first``) or globally (``small_big_small``)."""
        if self.num_rows <= 1 or mode == "none":
            return
        if mode == "largest_first":
            # Sort rows synchronously per Sync Domain c so lockstep EP groups stay perfectly row-aligned!
            for c, sg in enumerate(self.sync_groups):
                dps_c = self.sync_dps[c]
                row_keys = [
                    (
                        -int(self.cell_tok[dps_c, r].max()),
                        -float(self.sync_a[r, c]),
                        -float(self.sync_j[r, c]),
                        r,
                    )
                    for r in range(self.num_rows)
                ]
                row_order = [k[3] for k in sorted(row_keys)]
                for d in dps_c:
                    self.cells[d] = [self.cells[d][r] for r in row_order]
                    self.cell_tok[d] = self.cell_tok[d, row_order]
                    self.cell_a[d] = self.cell_a[d, row_order]
                    if self.has_moe:
                        self.cell_q[d] = self.cell_q[d, row_order]
                if self.has_moe:
                    for g in sg:
                        self.row_w[:, g] = self.row_w[row_order, g]
                self.sync_a[:, c] = self.sync_a[row_order, c]
                self.sync_e[:, c] = self.sync_e[row_order, c]
                self.sync_j[:, c] = self.sync_j[row_order, c]
            return

        if self.num_rows <= 2:
            return
        row_peaks = self.sync_j.max(axis=1).tolist()
        desc = sorted(range(self.num_rows), key=lambda r: (-row_peaks[r], r))
        row_order = desc[::2][::-1] + desc[1::2]
        for d in range(self.dp_size):
            self.cells[d] = [self.cells[d][r] for r in row_order]
        self.cell_tok = self.cell_tok[:, row_order]
        self.cell_a = self.cell_a[:, row_order]
        if self.has_moe:
            self.cell_q = self.cell_q[:, row_order]
            self.row_w = self.row_w[row_order]
        self.sync_a = self.sync_a[row_order]
        self.sync_e = self.sync_e[row_order]
        self.sync_j = self.sync_j[row_order]

    def summary_stragglers(self) -> tuple[float, float]:
        """Return ``(dense_straggler, ep_straggler)`` summary ratios."""
        mean_sync_a = sum(float(self.cell_a[dps, :].sum()) / float(len(dps)) for dps in self.sync_dps)
        dense_strag = float(self.sync_a.sum()) / mean_sync_a if mean_sync_a > 0.0 else 1.0

        if not self.has_moe:
            return dense_strag, 1.0

        row_sums = self.row_w.sum(dim=-1)  # [R, M, L]
        row_max = self.row_w.amax(dim=-1)  # [R, M, L]
        active = row_sums > 0.0
        if bool(active.any().item()):
            mean_p = (row_sums[active] / float(self.num_phys)).clamp_min(1e-6)
            ep_strag = float((row_max[active] / mean_p).mean().item())
        else:
            ep_strag = 1.0
        return dense_strag, ep_strag


def plan_edp_aware_pack(
    seqlen_list: Sequence[int] | torch.Tensor,
    expert_counts: torch.Tensor | None = None,
    ep_groups: Sequence[Sequence[int]] | None = None,
    *,
    dp_size: int | None = None,
    sync_groups: Sequence[Sequence[int]] | None = None,
    max_token_len: int,
    hidden_size: int | None = None,
    moe_intermediate_size: int | None = None,
    num_layers: int | None = None,
    model_cost_spec: ModelCostSpec | None = None,
    cp_size: int = 1,
    pp_size: int = 1,
    vpp_group_size: int | None = None,
    pp_layer_splits: Sequence[Sequence[int]] | None = None,
    static_ep_size: int | None = None,
    expert_placement: torch.Tensor | None = None,
    num_batches_divided_by: int | None = None,
    min_num_micro_batch: int | None = None,
    moe_weight_scale: float = 1.0,
    is_forward_only: bool = False,
    dp_local_ep_ranks: Sequence[Sequence[int]] | None = None,
    ep_ranks_per_node: int | None = None,
    num_seeds: int = 2,
    max_refine_passes: int = 2,
    balance_row_order: bool = True,
    row_order_mode: str = "auto",
    seed: int = 42,
) -> EDPAwarePackPlan:
    """Plan a dual-granularity (2R micro-batch + 1 mini-batch) schedule across Dense or MoE models.

    Unifies Megatron, FSDP2 (Full-Shard & ZeRO-2), HSDP, and VeOmni via ``(ep_groups, sync_groups)``.
    When ``expert_counts is None`` (pure Dense model or no routing replay), performs global compact
    ``R*`` row packing, sync-domain Dense alignment, cross-sync-domain whole-row balancing, and
    allocator-friendly row ordering.

    ``num_batches_divided_by`` is a strict row divisor, independent of ``vpp_group_size``,
    MCore's optional interleaved schedule group. ``pp_size`` selects the default row order.
    For stage-aware MoE scoring, ``pp_layer_splits`` must
    enumerate the indices on the counts' routed-layer axis for each physical stage, including
    empty stages. Without a layout the score sums layer peaks without guessing stage ownership.
    """
    t0 = time.perf_counter()

    if ep_groups is None:
        if dp_size is None or dp_size <= 0:
            raise ValueError("Either ep_groups or positive dp_size must be provided")
        resolved_ep_groups = [[d] for d in range(int(dp_size))]
    else:
        if not ep_groups:
            raise ValueError("ep_groups must be non-empty")
        group_sizes = {len(g) for g in ep_groups}
        if len(group_sizes) != 1 or 0 in group_sizes:
            raise ValueError(f"All EP groups must be non-empty and equal-sized, got {ep_groups}")
        all_dp = [d for g in ep_groups for d in g]
        inferred_dp = len(all_dp)
        if sorted(all_dp) != list(range(inferred_dp)):
            raise ValueError(f"ep_groups must partition range({inferred_dp}) without overlap, got {ep_groups}")
        resolved_ep_groups = [list(g) for g in ep_groups]

    dp_size = sum(len(g) for g in resolved_ep_groups)
    num_ep_groups = len(resolved_ep_groups)

    if sync_groups is None:
        resolved_sync_groups = [[g] for g in range(num_ep_groups)]
    else:
        if not sync_groups:
            raise ValueError("sync_groups must be non-empty when provided")
        flat_sg = [g for sg in sync_groups for g in sg]
        if sorted(flat_sg) != list(range(num_ep_groups)):
            raise ValueError(f"sync_groups must partition range({num_ep_groups}) without overlap, got {sync_groups}")
        resolved_sync_groups = [list(sg) for sg in sync_groups]

    seqlens = [int(x) for x in (seqlen_list.tolist() if isinstance(seqlen_list, torch.Tensor) else seqlen_list)]
    n = len(seqlens)
    if n < dp_size:
        raise ValueError(f"Window size {n} must be >= dp_size {dp_size}")
    if max_token_len <= 0:
        raise ValueError(f"max_token_len must be positive, got {max_token_len}")
    if max(seqlens) > max_token_len:
        raise ValueError(f"max(seqlens)={max(seqlens)} exceeds max_token_len={max_token_len}")

    has_moe = expert_counts is not None and expert_counts.numel() > 0 and float(moe_weight_scale) > 0.0
    stage_slices = None
    if expert_counts is not None and (has_moe or pp_layer_splits is not None):
        if expert_counts.ndim != 3 or int(expert_counts.shape[0]) != n:
            raise ValueError(f"Expected expert_counts with shape [{n}, L, E], got {tuple(expert_counts.shape)}")
        if pp_layer_splits is not None:
            stage_slices = _make_pp_stage_slices(
                expert_counts.shape[1], pp_size=pp_size, pp_layer_splits=pp_layer_splits
            )
    if has_moe:
        assert expert_counts is not None
        orig_num_experts = int(expert_counts.shape[2])
        phys_counts, is_physical = project_expert_counts_to_physical(
            expert_counts,
            ep_size=static_ep_size,
            expert_placement=expert_placement,
        )
        num_moe_layers = int(phys_counts.shape[1])
        total_layers = (
            int(num_layers)
            if (num_layers is not None and num_layers > 0)
            else (model_cost_spec.num_layers if model_cost_spec is not None else num_moe_layers)
        )
        logical_ratio = 1.0
        if not is_physical and static_ep_size is not None and static_ep_size > 1 and orig_num_experts > static_ep_size:
            logical_ratio = float(orig_num_experts) / float(static_ep_size)
        lam = estimate_moe_dense_weight(
            max_token_len=max_token_len,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_layers=total_layers,
            cp_size=cp_size,
            moe_weight_scale=moe_weight_scale,
            logical_ep_ratio=logical_ratio,
            is_forward_only=is_forward_only,
            model_cost_spec=model_cost_spec,
        )
    else:
        phys_counts = torch.zeros((n, 0, 0), dtype=torch.float32)
        is_physical = False
        lam = 0.0

    model_has_moe = (
        has_moe
        if (model_cost_spec is None or model_cost_spec.num_moe_layers is None)
        else (model_cost_spec.num_moe_layers > 0)
    )
    dense_costs = _compute_normalized_dense_costs(
        seqlens,
        max_token_len=max_token_len,
        hidden_size=hidden_size,
        is_forward_only=is_forward_only,
        model_cost_spec=model_cost_spec,
        has_moe_layers=model_has_moe,
    )

    # --- Step 1: Find minimal capacity-feasible synchronized row count R* (LPT -> BFD -> FFD) ---
    max_feasible_r = n // dp_size
    base_flat_cells: list[list[int]] | None = None
    bfd_flat_cells: list[list[int]] | None = None
    for r_cur in valid_row_counts(
        ceildiv(sum(seqlens), dp_size * max_token_len),
        max_feasible_r,
        pp_size=pp_size,
        vpp_group_size=vpp_group_size,
        num_batches_divided_by=num_batches_divided_by,
        min_num_micro_batch=min_num_micro_batch,
    ):
        k_cells = r_cur * dp_size
        lpt_try = _pack_fixed_cells_lpt(seqlens, dense_costs, k_cells, max_token_len)
        bfd_try = _pack_fixed_cells_bfd(seqlens, dense_costs, k_cells, max_token_len)
        if lpt_try is not None:
            base_flat_cells = lpt_try
            bfd_flat_cells = bfd_try
            break
        if bfd_try is not None:
            base_flat_cells = bfd_try
            break
        ffd_try = _pack_fixed_cells_ffd(seqlens, dense_costs, k_cells, max_token_len)
        if ffd_try is not None:
            base_flat_cells = ffd_try
            break
    else:
        raise ValueError(
            f"Failed to pack {n} samples into non-empty cells under max_token_len={max_token_len} "
            f"for {dp_size=} ({max_feasible_r=}, {pp_size=}, {vpp_group_size=}, "
            f"{min_num_micro_batch=}, {num_batches_divided_by=})."
        )
    num_rows = r_cur
    num_cells = num_rows * dp_size

    # --- Step 2: Dense baseline + Sync-Tier Aligned + EDPAwarePair across diverse fixed-row seeds ---
    dense_base_grid = _build_dense_baseline_grid(base_flat_cells, dense_costs, num_rows, resolved_ep_groups)
    best_state = _GridState(
        dense_base_grid,
        seqlens,
        dense_costs,
        phys_counts,
        resolved_ep_groups,
        resolved_sync_groups,
        max_token_len,
        lam,
        stage_slices=stage_slices,
    )
    dense_base_score = best_state.score()
    best_score = dense_base_score

    def _consider_grid(cand_grid: list[list[list[int]]]) -> None:
        nonlocal best_state, best_score
        cand_state = _GridState(
            cand_grid,
            seqlens,
            dense_costs,
            phys_counts,
            resolved_ep_groups,
            resolved_sync_groups,
            max_token_len,
            lam,
            stage_slices=stage_slices,
        )
        cand_score = cand_state.score()
        if _score_less(cand_score, best_score):
            best_state = cand_state
            best_score = cand_score

    _consider_grid(
        _build_sync_tier_aligned_grid(
            base_flat_cells,
            dense_costs,
            phys_counts,
            num_rows,
            resolved_ep_groups,
            resolved_sync_groups,
            max_token_len=max_token_len,
            lam=lam,
            stage_slices=stage_slices,
        )
    )
    if has_moe:
        for mode, anchor in (("dense", True), ("joint", True), ("dense", False)):
            _consider_grid(
                _edp_aware_pair_cells(
                    base_flat_cells,
                    dense_costs,
                    phys_counts,
                    num_rows,
                    resolved_ep_groups,
                    resolved_sync_groups,
                    max_token_len=max_token_len,
                    lam=lam,
                    order_mode=mode,
                    anchor_first=anchor,
                    stage_slices=stage_slices,
                )
            )

    extra_det_sets: list[list[list[int]]] = []
    if bfd_flat_cells is not None and bfd_flat_cells != base_flat_cells:
        extra_det_sets.append(bfd_flat_cells)
    if has_moe and n > num_cells:
        moe_aware_cells = _pack_fixed_cells_moe_aware(
            seqlens, dense_costs, phys_counts, num_cells, max_token_len, lam, stage_slices=stage_slices
        )
        if moe_aware_cells is not None and moe_aware_cells != base_flat_cells:
            extra_det_sets.append(moe_aware_cells)

    for cell_set in extra_det_sets:
        _consider_grid(
            _build_sync_tier_aligned_grid(
                cell_set,
                dense_costs,
                phys_counts,
                num_rows,
                resolved_ep_groups,
                resolved_sync_groups,
                max_token_len=max_token_len,
                lam=lam,
                stage_slices=stage_slices,
            )
        )
        if has_moe:
            _consider_grid(
                _edp_aware_pair_cells(
                    cell_set,
                    dense_costs,
                    phys_counts,
                    num_rows,
                    resolved_ep_groups,
                    resolved_sync_groups,
                    max_token_len=max_token_len,
                    lam=lam,
                    order_mode="dense",
                    anchor_first=True,
                    stage_slices=stage_slices,
                )
            )

    rng = np.random.default_rng(seed)
    extra_seeds = max(0, int(num_seeds) - 1)
    for s_idx in range(extra_seeds):
        rand_cells = _pack_fixed_cells_randomized(
            seqlens,
            dense_costs,
            num_cells,
            max_token_len,
            rng,
            window_width=4 if s_idx % 2 == 0 else 8,
        )
        if rand_cells is None:
            continue
        _consider_grid(
            _build_sync_tier_aligned_grid(
                rand_cells,
                dense_costs,
                phys_counts,
                num_rows,
                resolved_ep_groups,
                resolved_sync_groups,
                max_token_len=max_token_len,
                lam=lam,
                stage_slices=stage_slices,
            )
        )
        if has_moe:
            _consider_grid(
                _edp_aware_pair_cells(
                    rand_cells,
                    dense_costs,
                    phys_counts,
                    num_rows,
                    resolved_ep_groups,
                    resolved_sync_groups,
                    max_token_len=max_token_len,
                    lam=lam,
                    order_mode="dense" if s_idx % 2 == 0 else "joint",
                    anchor_first=True,
                    stage_slices=stage_slices,
                )
            )

    # --- Step 3: Targeted dual-granularity refinement ---
    for _ in range(max(0, int(max_refine_passes))):
        improved = False
        if best_state.cross_sync_domain_row_swap_pass():
            improved = True
        if best_state.intra_row_cross_ep_cell_swap_pass():
            improved = True
        if best_state.cross_shard_cell_swap_pass():
            improved = True
        if best_state.intra_sync_hungarian_polish():
            improved = True
        if best_state.trajectory_refine_pass(max_moves=8):
            improved = True
        if best_state.intra_row_dense_rebalance_pass():
            improved = True
        if not improved:
            break

    best_state.cross_sync_domain_row_swap_pass()
    best_state.intra_row_cross_ep_cell_swap_pass()
    best_state.intra_row_dense_rebalance_pass()

    # --- Step 3.5 (P1): Zero-regression multi-node EP locality GxG Hungarian DP slot matching ---
    cross_before = 0.0
    cross_after = 0.0
    if has_moe and is_physical:
        resolved_local_ep: Sequence[Sequence[int]] | None = dp_local_ep_ranks
        if (
            resolved_local_ep is None
            and ep_ranks_per_node is not None
            and ep_ranks_per_node > 0
            and best_state.num_phys > ep_ranks_per_node
            and best_state.num_phys % ep_ranks_per_node == 0
        ):
            num_nodes_per_ep = best_state.num_phys // ep_ranks_per_node
            auto_local: list[list[int]] = [[] for _ in range(dp_size)]
            for group in resolved_ep_groups:
                g_len = len(group)
                for loc_idx, d in enumerate(group):
                    node_idx = (loc_idx * num_nodes_per_ep) // g_len
                    p0 = node_idx * ep_ranks_per_node
                    auto_local[d] = list(range(p0, p0 + ep_ranks_per_node))
            resolved_local_ep = auto_local
        if resolved_local_ep is not None:
            cross_before, cross_after = best_state.optimize_intra_row_node_locality(resolved_local_ep)
    if cross_before == 0.0:
        best_state.balance_cumulative_dp_slots()

    # --- Step 4: Row ordering (per-sync-domain largest_first for PP=1; global small_big_small for PP>1) ---
    if balance_row_order:
        effective_row_mode = row_order_mode
        if effective_row_mode == "auto":
            effective_row_mode = "small_big_small" if int(pp_size) > 1 else "largest_first"
        best_state.reorder_rows(mode=effective_row_mode)

    final_score = best_state.score()
    dense_strag, ep_strag = best_state.summary_stragglers()
    plan_ms = (time.perf_counter() - t0) * 1000.0

    return EDPAwarePackPlan(
        cells=best_state.cells,
        num_rows=num_rows,
        dp_size=dp_size,
        ep_groups=resolved_ep_groups,
        sync_groups=resolved_sync_groups,
        score=final_score,
        dense_base_score=dense_base_score,
        dense_straggler=dense_strag,
        ep_straggler=ep_strag,
        plan_ms=plan_ms,
        cross_node_tokens_before=cross_before,
        cross_node_tokens_after=cross_after,
    )


def plan_lightweight_pack(
    seqlen_list: Sequence[int] | torch.Tensor,
    ep_groups: Sequence[Sequence[int]] | None = None,
    *,
    dp_size: int | None = None,
    sync_groups: Sequence[Sequence[int]] | None = None,
    max_token_len: int,
    hidden_size: int | None = None,
    model_cost_spec: ModelCostSpec | None = None,
    pp_size: int = 1,
    vpp_group_size: int | None = None,
    num_batches_divided_by: int | None = None,
    min_num_micro_batch: int | None = None,
    is_forward_only: bool = False,
    balance_row_order: bool = True,
    row_order_mode: str = "auto",
) -> EDPAwarePackPlan:
    """Fast length-only row compaction + sync-domain Dense alignment without routing counts.

    Computes the minimal capacity-feasible synchronized row count ``R*`` (LPT/BFD/FFD), aligns
    rows across synchronization domains, runs a single fast intra-row Dense rebalance and
    cumulative DP slot balance, and orders rows for allocator/pipeline friendliness. Skips all
    expert-count projections, multi-seed searches, and MoE refinement passes (< 5 ms CPU).
    """
    t0 = time.perf_counter()

    if ep_groups is None:
        if dp_size is None or dp_size <= 0:
            raise ValueError("Either ep_groups or positive dp_size must be provided")
        resolved_ep_groups = [[d] for d in range(int(dp_size))]
    else:
        if not ep_groups:
            raise ValueError("ep_groups must be non-empty")
        group_sizes = {len(g) for g in ep_groups}
        if len(group_sizes) != 1 or 0 in group_sizes:
            raise ValueError(f"All EP groups must be non-empty and equal-sized, got {ep_groups}")
        all_dp = [d for g in ep_groups for d in g]
        inferred_dp = len(all_dp)
        if sorted(all_dp) != list(range(inferred_dp)):
            raise ValueError(f"ep_groups must partition range({inferred_dp}) without overlap, got {ep_groups}")
        resolved_ep_groups = [list(g) for g in ep_groups]

    dp_size = sum(len(g) for g in resolved_ep_groups)
    num_ep_groups = len(resolved_ep_groups)

    if sync_groups is None:
        resolved_sync_groups = [[g] for g in range(num_ep_groups)]
    else:
        if not sync_groups:
            raise ValueError("sync_groups must be non-empty when provided")
        flat_sg = [g for sg in sync_groups for g in sg]
        if sorted(flat_sg) != list(range(num_ep_groups)):
            raise ValueError(f"sync_groups must partition range({num_ep_groups}) without overlap, got {sync_groups}")
        resolved_sync_groups = [list(sg) for sg in sync_groups]

    seqlens = [int(x) for x in (seqlen_list.tolist() if isinstance(seqlen_list, torch.Tensor) else seqlen_list)]
    n = len(seqlens)
    if n < dp_size:
        raise ValueError(f"Window size {n} must be >= dp_size {dp_size}")
    if max_token_len <= 0:
        raise ValueError(f"max_token_len must be positive, got {max_token_len}")
    if max(seqlens) > max_token_len:
        raise ValueError(f"max(seqlens)={max(seqlens)} exceeds max_token_len={max_token_len}")

    model_has_moe = bool(
        model_cost_spec is not None
        and model_cost_spec.num_moe_layers is not None
        and model_cost_spec.num_moe_layers > 0
    )
    dense_costs = _compute_normalized_dense_costs(
        seqlens,
        max_token_len=max_token_len,
        hidden_size=hidden_size,
        is_forward_only=is_forward_only,
        model_cost_spec=model_cost_spec,
        has_moe_layers=model_has_moe,
    )
    empty_counts = torch.zeros((n, 0, 0), dtype=torch.float32)

    # Step 1: Minimal capacity-feasible synchronized row count R*
    max_feasible_r = n // dp_size
    base_flat_cells: list[list[int]] | None = None
    bfd_flat_cells: list[list[int]] | None = None
    for r_cur in valid_row_counts(
        ceildiv(sum(seqlens), dp_size * max_token_len),
        max_feasible_r,
        pp_size=pp_size,
        vpp_group_size=vpp_group_size,
        num_batches_divided_by=num_batches_divided_by,
        min_num_micro_batch=min_num_micro_batch,
    ):
        k_cells = r_cur * dp_size
        lpt_try = _pack_fixed_cells_lpt(seqlens, dense_costs, k_cells, max_token_len)
        bfd_try = _pack_fixed_cells_bfd(seqlens, dense_costs, k_cells, max_token_len)
        if lpt_try is not None:
            base_flat_cells = lpt_try
            bfd_flat_cells = bfd_try
            break
        if bfd_try is not None:
            base_flat_cells = bfd_try
            break
        ffd_try = _pack_fixed_cells_ffd(seqlens, dense_costs, k_cells, max_token_len)
        if ffd_try is not None:
            base_flat_cells = ffd_try
            break
    else:
        raise ValueError(
            f"Failed to pack {n} samples into non-empty cells under max_token_len={max_token_len} "
            f"for {dp_size=} ({max_feasible_r=}, {pp_size=}, {vpp_group_size=}, "
            f"{min_num_micro_batch=}, {num_batches_divided_by=})."
        )
    num_rows = r_cur

    # Step 2: Dense baseline vs sync-tier aligned grid on deterministic LPT (+ optional BFD)
    dense_base_grid = _build_dense_baseline_grid(base_flat_cells, dense_costs, num_rows, resolved_ep_groups)
    best_state = _GridState(
        dense_base_grid,
        seqlens,
        dense_costs,
        empty_counts,
        resolved_ep_groups,
        resolved_sync_groups,
        max_token_len,
        0.0,
    )
    dense_base_score = best_state.score()
    best_score = dense_base_score

    for cell_set in (base_flat_cells, bfd_flat_cells):
        if cell_set is None:
            continue
        cand_grid = _build_sync_tier_aligned_grid(
            cell_set,
            dense_costs,
            empty_counts,
            num_rows,
            resolved_ep_groups,
            resolved_sync_groups,
            max_token_len=max_token_len,
            lam=0.0,
        )
        cand_state = _GridState(
            cand_grid,
            seqlens,
            dense_costs,
            empty_counts,
            resolved_ep_groups,
            resolved_sync_groups,
            max_token_len,
            0.0,
        )
        cand_score = cand_state.score()
        if _score_less(cand_score, best_score):
            best_state = cand_state
            best_score = cand_score

    # Step 3: Lightweight O(R*D) dense rebalance & cumulative slot balance + row ordering
    best_state.intra_row_dense_rebalance_pass()
    best_state.balance_cumulative_dp_slots()

    if balance_row_order:
        effective_row_mode = row_order_mode
        if effective_row_mode == "auto":
            effective_row_mode = "small_big_small" if int(pp_size) > 1 else "largest_first"
        best_state.reorder_rows(mode=effective_row_mode)

    final_score = best_state.score()
    dense_strag, ep_strag = best_state.summary_stragglers()
    plan_ms = (time.perf_counter() - t0) * 1000.0

    return EDPAwarePackPlan(
        cells=best_state.cells,
        num_rows=num_rows,
        dp_size=dp_size,
        ep_groups=resolved_ep_groups,
        sync_groups=resolved_sync_groups,
        score=final_score,
        dense_base_score=dense_base_score,
        dense_straggler=dense_strag,
        ep_straggler=ep_strag,
        plan_ms=plan_ms,
    )


def log_edp_aware_pack_metrics(plan: EDPAwarePackPlan, prefix: str = "edp_pack") -> dict[str, float]:
    """Return scalar logging metrics summarizing an ``EDPAwarePackPlan``."""
    base_primary = max(plan.dense_base_score[0], 1e-12)
    reduction_pct = (1.0 - plan.score[0] / base_primary) * 100.0
    out = {
        f"{prefix}/num_rows": float(plan.num_rows),
        f"{prefix}/num_sync_groups": float(len(plan.sync_groups)),
        f"{prefix}/max_edp_cost": float(plan.score[0]),
        f"{prefix}/sum_edp_cost": float(plan.score[1]),
        f"{prefix}/worst_row_cost": float(plan.score[2]),
        f"{prefix}/primary_reduction_pct": float(reduction_pct),
        f"{prefix}/dense_straggler": float(plan.dense_straggler),
        f"{prefix}/ep_straggler": float(plan.ep_straggler),
        f"{prefix}/plan_ms": float(plan.plan_ms),
    }
    if plan.cross_node_tokens_before > 0.0:
        out[f"{prefix}/cross_node_reduction_pct"] = (
            1.0 - plan.cross_node_tokens_after / plan.cross_node_tokens_before
        ) * 100.0
    return out
