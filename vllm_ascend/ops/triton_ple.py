# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend-friendly Qwen PLE short convolution."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

PLE_BLOCK_C = 512
PLE_NUM_WARPS = 8


@triton.jit
def _store_ple_conv_output(
    acc,
    residual_ptr,
    outer_residual_ptr,
    output_t,
    c_offs,
    c_mask,
    out_ok,
    C: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    # F.conv1d materializes its output dtype before SiLU and residual additions.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    tl.store(
        residual_ptr + output_t * C + c_offs,
        ple_output,
        mask=c_mask,
    )


# Dilated short convolution
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    # Mixed batches map logical rows back to the original token order.
    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    # Locate the request containing this token.
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= t
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    r = tl.minimum(lo - 1, num_reqs - 1)
    q_start = tl.load(qsl_ptr + r)
    j = (t - q_start).to(tl.int32)
    total_real = tl.load(qsl_ptr + num_reqs)
    in_range = t < total_real

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    has_init = tl.load(has_init_ptr + r, mask=state_ok, other=0) != 0
    read_state = state_ok & has_init
    out_ok = in_range & state_ok

    # state[sid, w, c] may be a strided view into a shared pool.
    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.full([BLOCK_C], 0, state_ptr.dtype.element_ty)
        if from_state:
            state_tap = tl.load(
                base_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & read_state,
                other=0.0,
            )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL)


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_decode_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
    sid = tl.load(state_idx_ptr + t * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + t, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    read_state = state_ok & has_init
    base_state = state_ptr + sid_safe * state_bs

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = DILATION * k
        if h < STATE_LEN:
            tap = tl.load(
                base_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & read_state,
                other=0.0,
            ).to(tl.float32)
        else:
            tap = tl.load(
                x_ptr + output_t * C + c_offs,
                mask=c_mask & state_ok,
                other=0.0,
            ).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, state_ok, C, FUSE_RESIDUAL)

    # Decode has one program per request and channel block, so state writeback
    # can share the convolution launch.
    decode_input = tl.load(
        x_ptr + output_t * C + c_offs,
        mask=c_mask & state_ok,
        other=0.0,
    )
    for i in tl.static_range(0, STATE_LEN):
        if i < STATE_LEN - 1:
            next_state = tl.load(
                base_state + (i + 1) * state_ws + c_offs * state_cs,
                mask=c_mask & state_ok & has_init,
                other=0.0,
            )
        else:
            next_state = decode_input
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            next_state,
            mask=c_mask & state_ok,
        )


# Write back separately so every token reads the old state.
@triton.jit(do_not_specialize=["has_token_map", "num_tokens", "num_inputs"])
def _ple_conv_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    num_tokens,
    num_inputs,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    if qlen <= 0:
        return

    has_init = tl.load(has_init_ptr + r) != 0
    src_ok = state_ok & has_init

    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, STATE_LEN):
        m = qlen + i
        from_state = m <= STATE_LEN - 1
        state_value = tl.load(
            base_state + m * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        raw_t = q_start + m - STATE_LEN
        raw_ok = (~from_state) & (raw_t >= 0) & (raw_t < num_tokens)
        safe_raw_t = tl.where(raw_ok, raw_t, 0)
        mapped_t = tl.load(
            token_idx_ptr + safe_raw_t,
            mask=has_token_map & raw_ok,
            other=safe_raw_t,
        ).to(tl.int64)
        input_t = tl.where(has_token_map, mapped_t, safe_raw_t.to(tl.int64))
        in_ok = raw_ok & (input_t >= 0) & (input_t < num_inputs)
        safe_in_t = tl.where(in_ok, input_t, 0)
        input_value = tl.load(
            x_ptr + safe_in_t * C + c_offs,
            mask=c_mask & in_ok,
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask,
        )


# Speculative (MTP) short convolution. Unlike decode, each request may span
# multiple speculative tokens, so we (1) binary-search query_start_loc to map a
# token back to its request, (2) roll the state window back to the last accepted
# token via slot_off, and (3) write state back in a separate kernel so every
# token reads the old state (avoids races between programs of the same request).
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_spec_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    # Locate the request containing this token via binary search over qsl.
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= t
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    r = tl.minimum(lo - 1, num_reqs - 1)
    q_start = tl.load(qsl_ptr + r)
    j = (t - q_start).to(tl.int32)
    total_real = tl.load(qsl_ptr + num_reqs)
    in_range = t < total_real

    # Roll back draft state to the last accepted token.
    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    read_state = state_ok
    out_ok = in_range

    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            base_state + (h + slot_off) * state_ws + c_offs * state_cs,
            mask=c_mask & read_state & from_state,
            other=0.0,
        )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL)


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_spec_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    # Use the same rollback window as the output kernel.
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    shift = 1

    src_ok = state_ok
    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, STATE_WIDTH):
        m = shift + i
        from_state = m <= STATE_LEN - 1
        # Short or graph-padded spec chunks preserve the unused state tail.
        do_write = i < STATE_LEN + qlen - 1
        state_value = tl.load(
            base_state + (slot_off + m) * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state) & do_write,
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state) & do_write,
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask & do_write,
        )


def ple_conv_spec(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Run speculative short conv with channel-contiguous weights and a
    separate (race-free) state writeback."""
    if query_start_loc is None or num_accepted_tokens is None:
        raise ValueError("query_start_loc and num_accepted_tokens are required for spec decode")
    BLOCK_C = PLE_BLOCK_C
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    state_width = state_len + spec_query_len - 1
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[2] != C or conv_state.shape[1] < state_width:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_width}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()
    num_reqs = state_indices.numel()
    binary_search_iters = max(num_reqs, 1).bit_length()

    state_idx_stride = state_indices.stride(0)
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()

    _ple_conv_spec_kernel[(T, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        weights_by_tap,
        residual,
        outer_residual,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        num_reqs,
        binary_search_iters,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=K,
        SPEC_QUERY_LEN=spec_query_len,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        num_warps=PLE_NUM_WARPS,
    )
    _ple_conv_spec_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        SPEC_QUERY_LEN=spec_query_len,
        STATE_WIDTH=state_width,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=PLE_NUM_WARPS,
    )


def _ple_vectorcore_grid(num_tiles: int) -> int:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    cores = get_vectorcore_num()
    if cores <= 0:
        cores = 48
    return max(1, min(cores, num_tiles))


@triton.jit
def _ple_find_request_index(qsl_ptr, tok, num_reqs, bs_iters):
    """Locate request index `r` containing token `tok` via bounded binary search."""
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= tok
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    return tl.minimum(lo - 1, num_reqs - 1)


@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "bs_iters"])
def _ple_conv_prefill_tiled_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    num_tokens,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    """Persistent token-tiled PLE short convolution for long prefill batches.

    Interior tiles belonging to a single non-null request with `j0 >= STATE_LEN`
    avoid per-token binary search and load contiguous [BLOCK_T, BLOCK_C] tiles.
    Boundary, prologue, NULL-state, and trailing padding tokens fall back to
    exact token-wise `_store_ple_conv_output` semantics with 64-bit offsets.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    n_c = C // BLOCK_C
    n_t = (num_tokens + BLOCK_T - 1) // BLOCK_T
    total_tiles = n_t * n_c
    dt_offs = tl.arange(0, BLOCK_T)[:, None]
    total_real = tl.load(qsl_ptr + num_reqs)
    for tile in range(pid, total_tiles, num_pids):
        pid_c = tile % n_c
        pid_t = tile // n_c
        t0 = pid_t * BLOCK_T
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        r = _ple_find_request_index(qsl_ptr, t0, num_reqs, bs_iters)
        q_start = tl.load(qsl_ptr + r)
        q_end = tl.load(qsl_ptr + r + 1)
        sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
        j0 = t0 - q_start
        # Full interior tile: bounded by both request end and physical tensor length.
        if (sid != NULL_STATE_ID) & (j0 >= STATE_LEN) & (t0 + BLOCK_T <= q_end) & (t0 + BLOCK_T <= num_tokens):
            acc = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
            for k in tl.static_range(0, KERNEL_SIZE):
                wk = tl.load(w_ptr + k * C + c_offs).to(tl.float32)[None, :]
                in_t = ((t0 + DILATION * k - STATE_LEN) + dt_offs).to(tl.int64)
                tap = tl.load(x_ptr + in_t * C + c_offs[None, :]).to(tl.float32)
                acc += wk * tap
            out_t = (t0 + dt_offs).to(tl.int64)
            conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
            conv_out = (conv * tl.sigmoid(conv)).to(residual_ptr.dtype.element_ty)
            if FUSE_RESIDUAL:
                orig = tl.load(residual_ptr + out_t * C + c_offs[None, :])
                ple_out = (orig + conv_out).to(residual_ptr.dtype.element_ty)
                outer = tl.load(outer_residual_ptr + out_t * C + c_offs[None, :])
                tl.store(residual_ptr + out_t * C + c_offs[None, :], outer.to(tl.float32) + ple_out.to(tl.float32))
            else:
                tl.store(residual_ptr + out_t * C + c_offs[None, :], conv_out)
        else:
            for dt in range(0, BLOCK_T):
                t = t0 + dt
                if t < num_tokens:
                    t64 = tl.cast(t, tl.int64)
                    in_range = t < total_real
                    r2 = _ple_find_request_index(qsl_ptr, t, num_reqs, bs_iters)
                    qs2 = tl.load(qsl_ptr + r2)
                    j2 = (t - qs2).to(tl.int32)
                    sid2 = tl.load(state_idx_ptr + r2 * state_idx_stride).to(tl.int64)
                    state_ok = sid2 != NULL_STATE_ID
                    out_ok = in_range & state_ok
                    acc1 = tl.zeros([BLOCK_C], tl.float32)
                    if out_ok:
                        has_init2 = tl.load(has_init_ptr + r2) != 0
                        base_s = state_ptr + sid2 * state_bs
                        for k in tl.static_range(0, KERNEL_SIZE):
                            h = j2 + DILATION * k
                            from_s = h <= STATE_LEN - 1
                            if from_s:
                                tap1 = tl.load(
                                    base_s + h * state_ws + c_offs * state_cs,
                                    mask=c_mask & has_init2,
                                    other=0.0,
                                ).to(tl.float32)
                            else:
                                in_idx = tl.cast(qs2 + h - STATE_LEN, tl.int64)
                                tap1 = tl.load(x_ptr + in_idx * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                            wk1 = tl.load(w_ptr + k * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                            acc1 += wk1 * tap1
                    _store_ple_conv_output(
                        acc1, residual_ptr, outer_residual_ptr, t64, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL
                    )


def ple_conv_prefill(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    write_back: bool = True,
) -> None:
    """Write activated convolution into residual and optionally update state.
    A non-None outer_residual enables both fused residual additions.
    """
    BLOCK_C = PLE_BLOCK_C
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()

    if query_start_loc is None or has_initial_states is None:
        raise ValueError("query_start_loc and has_initial_states are required for prefill")
    num_reqs = state_indices.numel()
    binary_search_iters = max(num_reqs, 1).bit_length()

    # Pure-prefill indices can be a strided block-table column view.
    state_idx_stride = state_indices.stride(0)

    # Constexpr flags eliminate accesses to optional None arguments. Without a
    # token map, state_indices is an unused but device-resident placeholder.
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
    if num_reqs == 0:
        if T > 0:
            if outer_residual is not None:
                residual.copy_(outer_residual.to(torch.float32) + residual.to(torch.float32))
            else:
                residual.zero_()
        return
    if (
        token_indices is None
        and T >= 512
        and C % PLE_BLOCK_C == 0
        and state_cs == 1
        and inputs.is_contiguous()
        and residual.is_contiguous()
        and (outer_residual is None or outer_residual.is_contiguous())
        and query_start_loc.stride(0) == 1
        and has_initial_states.stride(0) == 1
        and query_start_loc.numel() > num_reqs
        and has_initial_states.numel() >= num_reqs
        and conv_weights.shape[0] == C
        and inputs.device == conv_state.device == conv_weights.device == residual.device
        and (outer_residual is None or outer_residual.device == inputs.device)
    ):
        total_tiles = triton.cdiv(T, 16) * (C // PLE_BLOCK_C)
        _ple_conv_prefill_tiled_kernel[(_ple_vectorcore_grid(total_tiles),)](
            inputs,
            conv_state,
            weights_by_tap,
            residual,
            outer_residual if outer_residual is not None else residual,
            state_indices,
            query_start_loc,
            has_initial_states,
            T,
            num_reqs,
            binary_search_iters,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_T=16,
            BLOCK_C=PLE_BLOCK_C,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            NULL_STATE_ID=NULL_BLOCK_ID,
            FUSE_RESIDUAL=outer_residual is not None,
        )
    else:
        _ple_conv_kernel[(T, triton.cdiv(C, BLOCK_C))](
            inputs,
            conv_state,
            weights_by_tap,
            residual,
            outer_residual,
            state_indices,
            query_start_loc,
            has_initial_states,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            num_reqs,
            binary_search_iters,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_C=BLOCK_C,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            FUSE_RESIDUAL=outer_residual is not None,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_warps=PLE_NUM_WARPS,
        )
    if not write_back:
        return

    _ple_conv_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        has_initial_states,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        T,
        inputs.shape[0],
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=PLE_NUM_WARPS,
    )


def ple_conv_decode(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Run decode with channel-contiguous weights and fused state writeback."""
    T, C = inputs.shape
    if token_indices is not None:
        T = token_indices.numel()
    kernel_size = conv_weights.shape[1]
    state_len = (kernel_size - 1) * dilation
    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
    _ple_conv_decode_kernel[(T, triton.cdiv(C, PLE_BLOCK_C))](
        inputs,
        conv_state,
        weights_by_tap,
        residual,
        outer_residual,
        state_indices,
        has_initial_states if has_initial_states is not None else state_indices,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_indices.stride(0),
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=PLE_BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=kernel_size,
        HAS_INIT=has_initial_states is not None,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        num_warps=PLE_NUM_WARPS,
    )
