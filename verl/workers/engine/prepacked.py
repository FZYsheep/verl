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

"""Worker-side admission for controller-planned, consecutive micro-batches."""

import hashlib
import json
from collections.abc import Sequence
from functools import partial
from itertools import accumulate, pairwise
from math import lcm
from numbers import Integral

import torch
import torch.distributed as dist
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.phase_packing import PhasePackingSpec, check_num_rows, update_shard_signature

SIZES = "prepacked_micro_batch_sizes"
REQUIRED = "prepacked_plan_required"
VERSION = "prepacked_plan_version"
_LOCAL_ADMISSION = object()


def _wire_version(data, *, update=False):
    """-1: unmarked, 0: marker-only, 1: coordinated split, 2: signed whole-update plan."""
    keys = data.keys()
    if REQUIRED not in keys and VERSION not in keys:
        return -1
    if tu.get_non_tensor_data(data, REQUIRED, None) is not True:
        raise ValueError(f"{REQUIRED} must be True")
    if VERSION not in keys:
        return 0
    version = tu.get_non_tensor_data(data, VERSION, None)
    if type(version) is not int or version not in ((1, 2) if update else (1,)):
        raise ValueError(f"unsupported {VERSION}={version!r}")
    return version


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _token_lengths(data):
    """Count actual input tokens, not controller tags, loss-mask tokens or padded width."""
    ids = data["input_ids"]
    if ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")
    if ids.is_nested:
        if ids.layout == torch.jagged:
            lengths = ids.lengths()  # A non-contiguous jagged tensor may have storage holes.
            return (ids.offsets().diff() if lengths is None else lengths).tolist()
        return [row.numel() for row in ids.unbind()]
    mask = data["attention_mask"]
    if mask.is_nested or mask.shape != ids.shape:
        raise ValueError("padded attention_mask must have the same [batch, sequence] shape as input_ids")
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all().item():
        raise ValueError("padded attention_mask must be binary")
    return mask.sum(dim=1, dtype=torch.int64).tolist()


def _sequence(raw, name):
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray) or not raw:
        raise ValueError(f"{name} must be a non-empty sequence")
    return raw


def _row_sizes(raw, length, group_size):
    sizes = tuple(_integer(size, SIZES) for size in _sequence(raw, SIZES))
    if sum(sizes) != length:
        raise ValueError(f"{SIZES} must cover all {length} local samples, got {sizes}")
    if any(size % group_size for size in sizes):
        raise ValueError(f"{SIZES} splits an atomic force_group_size={group_size} group: {sizes}")
    return sizes


def _check_budget(bounds, lengths, cap, window=None):
    for i, (start, end) in enumerate(bounds):
        tokens = sum(lengths[start:end])
        if tokens > cap:
            where = "" if window is None else f"optimizer window {window}: "
            raise ValueError(f"{where}prepacked row {i} has {tokens} actual tokens, exceeding phase cap {cap}")


def _jagged_span(offsets, start, stop):
    sliced = offsets[start : stop + 1]
    lo, hi = sliced[0].item(), sliced[-1].item()
    # Without a cached maximum, to_padded_tensor may use the packed length
    # as its width. Two 4-token responses must pad to 4, not 8.
    max_len = hi - lo if stop - start == 1 else sliced.diff().max().item()
    return lo, hi, sliced - lo, max_len


def _slice_rows(data, start, stop, *, spans=None):
    """Slice consecutive samples without unbinding/copying the full jagged batch for each row."""
    # A window's immutable offsets/cuts recur across epochs, often across fields too.
    # Cache only their geometry; model inputs and per-call normalization metadata stay live.
    if spans is None:
        spans = {}
    parts = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor) and value.is_nested:
            if value.layout != torch.jagged or value.lengths() is not None:
                # The engine expects packed values even when the input storage has holes.
                return tu.index_select_tensor_dict(data, list(range(start, stop)))
            offsets = value.offsets()
            span_key = (offsets, start, stop)
            if span_key not in spans:
                spans[span_key] = _jagged_span(offsets, start, stop)
            lo, hi, rebased, max_len = spans[span_key]
            axis = value._ragged_idx
            values = value.values().narrow(axis - 1, lo, hi - lo)
            parts[key] = torch.nested.nested_tensor_from_jagged(
                values.contiguous(), rebased, jagged_dim=axis, max_seqlen=max_len
            )
        else:
            parts[key] = value[start:stop] if value.shape else value
    return TensorDict(parts, batch_size=[stop - start])


def _vote_max(values, group=None):
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return values
    # Never choose the collective or its device based on the (possibly damaged) payload.
    devices = [pair.split(":")[0] for pair in dist.get_backend_config(group).split(",")]
    vote = torch.tensor(values, dtype=torch.int64, device="cpu" if "cpu" in devices else devices[0])
    dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=group)
    return vote.tolist()


def _prepare_local(data, marked, divisor, min_rows, *, pp_size=1, vpp_group_size=None):
    group_size = 1
    if marked:
        group_size = _integer(tu.get_non_tensor_data(data, "force_group_size", 1), "force_group_size")
        if tu.get_non_tensor_data(data, "use_dynamic_bsz", True) is not True:
            raise ValueError("prepacked plans require use_dynamic_bsz=True; static batching has its own splitter")
    sizes = _row_sizes(tu.get_non_tensor_data(data, SIZES, None), len(data), group_size)
    check_num_rows(
        len(sizes),
        pp_size=pp_size,
        vpp_group_size=vpp_group_size,
        num_batches_divided_by=_integer(divisor, "num_batches_divided_by") if divisor is not None else None,
        min_num_micro_batch=_integer(min_rows, "min_num_micro_batch", 0) if marked and min_rows is not None else None,
    )

    # Explicit sizes predate phase admission. With no budget they are just a local slicing
    # instruction, even inside a distributed process or when use_dynamic_bsz is specified.
    bounds = list(pairwise(accumulate(sizes, initial=0)))
    per_gpu = tu.get_non_tensor_data(data, "max_token_len_per_gpu", None)
    if marked or per_gpu is not None:
        per_gpu = _integer(per_gpu, "max_token_len_per_gpu")
        sp_size = _integer(tu.get_non_tensor_data(data, "sp_size", 1), "sp_size")
        cap = per_gpu * sp_size  # The worker injected this phase's per-GPU cap; apply CP/SP exactly once.
        lengths = _token_lengths(data)
        if len(lengths) != len(data) or any(length < 0 for length in lengths):
            raise ValueError("input_ids lengths do not match the local batch")
        _check_budget(bounds, lengths, cap)

    indices = [list(range(start, end)) for start, end in bounds]
    return [tu.index_select_tensor_dict(data, part) for part in indices], indices


def prepare_prepacked(data, *, group, divisor, min_rows, pp_size=1, vpp_group_size=None):
    """Finish all fallible local work before any rank is allowed into the model's collectives."""
    # Only a locally admitted optimizer window owns this attribute. A TensorDict wire key
    # cannot create it; even pickling the entire object loses the identity of the sentinel.
    admission = vars(data).get("_verl_update_admission")
    if type(admission) is tuple and len(admission) == 3 and admission[0] is _LOCAL_ADMISSION:
        _, bounds, spans = admission
        return [_slice_rows(data, a, b, spans=spans) for a, b in bounds], [list(range(a, b)) for a, b in bounds]

    error = None
    result = None
    version = -1
    keys = data.keys()
    coordinated = group is not None or REQUIRED in keys or VERSION in keys
    try:
        if coordinated:
            version = _wire_version(data)
        result = _prepare_local(data, version >= 0, divisor, min_rows, pp_size=pp_size, vpp_group_size=vpp_group_size)
    except Exception as exc:
        # Also rendezvous on missing/malformed tensors and indexing failures, not only ValueError.
        error = exc

    if coordinated and dist.is_initialized() and dist.get_world_size(group) > 1:
        rows = len(result[0]) if result is not None else 0
        max_rows, neg_min_rows, bad_rank, max_version, neg_min_version = _vote_max(
            [rows, -rows, dist.get_rank() if error is not None else -1, version, -version],
            group,
        )
        if bad_rank >= 0:
            detail = f": {error}" if dist.get_rank() == bad_rank else ""
            raise ValueError(f"Invalid prepacked plan on worker rank {bad_rank}{detail}") from error
        if max_version != -neg_min_version:
            raise ValueError(f"Inconsistent {VERSION} across the prepacked phase")
        if max_rows != -neg_min_rows:
            raise ValueError(f"Prepacked row counts disagree across the phase: min={-neg_min_rows}, max={max_rows}")
    if error is not None:
        raise ValueError(f"Invalid prepacked plan: {error}") from error
    return result


def is_marked_update(data):
    keys = data.keys()
    return any(
        key in keys
        for key in (
            REQUIRED,
            VERSION,
            "prepacked_update_id",
            "prepacked_update_signature",
            "prepacked_update_lengths",
            "prepacked_update_offsets",
        )
    )


def _prepare_update_local(worker, data):
    """Validate all windows against the actual shard and materialize them before the single vote."""
    get = partial(tu.get_non_tensor_data, data, default=None)
    if _wire_version(data, update=True) != 2:
        raise ValueError(f"marked updates require {VERSION}=2; replan with the current controller")
    info = worker._query_dispatch_info("train")
    spec = info.bwd_packing_spec
    if not isinstance(spec, PhasePackingSpec) or not spec.can_pack:
        raise ValueError("this worker did not publish a packable update contract")
    dp_size = _integer(worker.engine.get_data_parallel_size(), "dp_size")
    dp_rank = _integer(info.dp_rank, "dp_rank", minimum=0)
    if dp_rank >= dp_size or dp_rank != worker.engine.get_data_parallel_rank():
        raise ValueError("registered DP shard does not match the engine rank")
    config = worker.engine_config
    if config.forward_only or not config.use_dynamic_bsz or get("use_dynamic_bsz", default=True) is not True:
        raise ValueError("prepacked update requires a dynamic training engine")
    sp_size = _integer(get("sp_size", default=spec.sp_size), "sp_size")
    if sp_size != spec.sp_size:
        raise ValueError(f"sp_size={sp_size} disagrees with published update sp_size={spec.sp_size}")
    per_gpu = _integer(get("max_token_len_per_gpu", default=config.max_token_len_per_gpu), "max_token_len_per_gpu")
    cap = min(spec.max_token_len, per_gpu * sp_size)  # published cap already includes SP
    group_size = lcm(spec.force_group_size, _integer(get("force_group_size", default=1), "force_group_size"))

    def integers(name, minimum=1):
        return tuple(_integer(v, name, minimum) for v in _sequence(get(name), name))

    global_sizes = integers("global_mini_batch_sizes")
    pads = integers("global_mini_batch_padding_counts", minimum=0)
    local_sizes = integers("local_mini_batch_sizes")
    raw_cells = _sequence(get("local_prepacked_micro_batch_sizes"), "local_prepacked_micro_batch_sizes")
    global_lengths = _sequence(get("prepacked_update_lengths"), "prepacked_update_lengths")
    offsets = _sequence(get("prepacked_update_offsets"), "prepacked_update_offsets")
    plan_id = _integer(get("prepacked_update_id"), "prepacked_update_id")
    if plan_id >= 1 << 63:
        raise ValueError("prepacked_update_id must fit in a positive int64")
    epochs = _integer(get("epochs", default=1), "epochs")
    if get("mini_batch_size") is not None or get(tu.PADDING_MASK_KEY) is not None:
        raise ValueError("prepacked update conflicts with worker-owned mini-batching")
    clean = data.exclude(
        "prepacked_update_id",
        "prepacked_update_signature",
        "prepacked_update_lengths",
        "prepacked_update_offsets",
        "global_mini_batch_sizes",
        "global_mini_batch_padding_counts",
        "local_mini_batch_sizes",
        "local_prepacked_micro_batch_sizes",
        tu.PADDING_MASK_KEY,
        "epochs",
        "seed",
        "dataloader_kwargs",
        "disable_auto_offload",
    )
    actual = _token_lengths(data)
    if len(actual) != sum(local_sizes) or len(actual) != len(data):
        raise ValueError("local_mini_batch_sizes must cover all actual input lengths")
    # Compare complete public metadata even on recipients of a damaged *foreign* DP slice.
    # Stream one window at a time: no second traversal or whole-phase serialization buffer.
    common = hashlib.blake2b(digest_size=8)

    def observe(*fields):
        common.update(json.dumps(fields, separators=(",", ":")).encode())

    observe(
        plan_id,
        dp_size,
        epochs,
        cap,
        sp_size,
        group_size,
        spec.pp_size,
        spec.vpp_group_size,
        spec.num_batches_divided_by,
        spec.min_num_micro_batch,
    )
    windows, cells = [], []
    start = 0
    for i, (n, pad, size, raw, tokens, cuts) in enumerate(
        zip(global_sizes, pads, local_sizes, raw_cells, global_lengths, offsets, strict=True)
    ):
        _sequence(tokens, "window lengths")
        _sequence(cuts, "window DP offsets")
        if pad > n or len(tokens) != n or len(cuts) != dp_size + 1 or cuts[0] != 0 or cuts[-1] != n:
            raise ValueError(f"invalid global layout for optimizer window {i}")
        lo = _integer(cuts[dp_rank], "DP start", 0)
        hi = _integer(cuts[dp_rank + 1], "DP stop")
        if hi - lo != size or hi > n:
            raise ValueError(f"DP offsets disagree with local_mini_batch_sizes in optimizer window {i}")
        rows = _row_sizes(raw, size, group_size)
        if not spec.is_valid_num_rows(len(rows)):
            raise ValueError(
                f"{len(rows)} execution rows in optimizer window {i} violate the published PP/VPP or batch limits"
            )
        cells.append(rows)
        # Count against the engine cap with actual lengths, not signed tag lengths.
        bounds = list(pairwise(accumulate(rows, initial=start)))
        _check_budget(bounds, actual, cap, window=i)
        for j in range(size):
            if _integer(tokens[lo + j], "trajectory length", 0) != actual[start + j]:
                raise ValueError(f"global MFU lengths disagree with actual input in optimizer window {i}")
        observe(n, pad, len(rows), cuts, tokens)
        window = _slice_rows(clean, start, start + size)
        tu.assign_non_tensor_data(window, "global_batch_size", max(1, n - pad))
        tu.assign_non_tensor_data(window, "global_token_num", tokens)
        tu.assign_non_tensor_data(window, SIZES, list(rows))
        windows.append((window, tuple((a - start, b - start) for a, b in bounds)))
        start += size
    expected = _integer(get("prepacked_update_signature"), "prepacked_update_signature", minimum=0)
    if update_shard_signature(plan_id, dp_rank, dp_size, epochs, global_sizes, pads, cells, actual) != expected:
        raise ValueError("prepacked_update_signature does not match this worker's actual shard")

    return windows, epochs, int.from_bytes(common.digest(), "big") >> 1


def prepare_prepacked_update(worker, data):
    """One fixed-size WORLD vote, independent of epochs, windows, shard sizes and PP replicas."""
    error, signature = None, 0
    try:
        windows, epochs, signature = _prepare_update_local(worker, data)
    except Exception as exc:
        error = exc
    rank = dist.get_rank() if dist.is_initialized() else 0
    bad_rank, high, neg_low = _vote_max([rank if error is not None else -1, signature, -signature])
    if bad_rank >= 0:
        detail = f": {error}" if bad_rank == rank else ""
        raise ValueError(f"Invalid prepacked update on worker rank {bad_rank}{detail}") from error
    if high != -neg_low:
        raise ValueError("Prepacked update ranks disagree on the common plan or execution row counts")

    def batches():
        spans = [{} for _ in windows]
        for _ in range(epochs):
            for (window, bounds), cache in zip(windows, spans, strict=True):
                # Engines add per-call normalization metadata. Keep it private without copying tensors.
                data = window.clone(recurse=False)
                data._verl_update_admission = (_LOCAL_ADMISSION, bounds, cache)
                yield data

    return batches(), len(windows) * epochs
