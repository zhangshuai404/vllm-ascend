# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.
# mypy: ignore-errors

import torch
from vllm.triton_utils import tl, triton

_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "stride_z_token", "M", "N", "eps"])
def _layer_norm_fwd_1pass_kernel_npu(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row: tl.int64,  # how much to increase the pointer when moving by 1 row
    stride_y_row: tl.int64,
    stride_z_row: tl.int64,
    stride_z_token: tl.int64,
    M,  # number of rows in X
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    Z_HEADS: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    pid_m = tl.program_id(0)
    group = tl.program_id(1)
    if not IS_RMS_NORM:
        Mean += group * M
    Rstd += group * M
    W += group * N
    if HAS_BIAS:
        B += group * N

    # Compute row indices for this program
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    # Mask for valid rows and cols
    row_mask = rows < M
    col_mask = cols < N

    # Load weight once (broadcasted over rows)
    w = tl.load(W + cols, mask=col_mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=col_mask).to(tl.float32)

    # Load X: shape [BLOCK_M, BLOCK_N]
    x_ptrs = X + rows[:, None] * stride_x_row + cols[None, :] + group * N
    x = tl.load(x_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)

    # Load Z if needed
    if HAS_Z:
        if Z_HEADS:
            z_offsets = (rows // Z_HEADS) * stride_z_token + (rows % Z_HEADS) * stride_z_row
        else:
            z_offsets = rows * stride_z_row
        z_ptrs = Z + z_offsets[:, None] + cols[None, :] + group * N
        z = tl.load(z_ptrs, mask=row_mask[:, None] & col_mask[None, :]).to(tl.float32)
        if not NORM_BEFORE_GATE:
            if ACTIVATION == 0:
                x *= z * tl.sigmoid(z)
            else:
                x *= tl.sigmoid(z)

    # Compute statistics per row
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=1) / N  # [BLOCK_M]
        xbar = tl.where(col_mask[None, :], x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N
        tl.store(Mean + rows, mean, mask=row_mask)
    else:
        xbar = tl.where(col_mask[None, :], x, 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N

    rstd = 1.0 / tl.sqrt(var + eps)  # [BLOCK_M]
    tl.store(Rstd + rows, rstd, mask=row_mask)

    # Normalize
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :]
    if HAS_BIAS:
        y += b[None, :]

    # Post-gate
    if HAS_Z and NORM_BEFORE_GATE:
        if ACTIVATION == 0:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)

    # Store output
    y_ptrs = Y + rows[:, None] * stride_y_row + cols[None, :] + group * N
    tl.store(y_ptrs, y, mask=row_mask[:, None] & col_mask[None, :])


def _layernorm_vectorcore_grid(num_tiles: int) -> int:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    cores = get_vectorcore_num()
    if cores <= 0:
        cores = 48
    return max(1, min(cores, num_tiles))


@triton.jit(do_not_specialize=["stride_x_row", "stride_y_row", "stride_z_row", "M", "eps"])
def _rms_norm_gated_prefill_persistent_kernel(
    X,
    Y,
    W,
    Z,
    stride_x_row: tl.int64,
    stride_y_row: tl.int64,
    stride_z_row: tl.int64,
    M,
    eps,
    BLOCK_M: tl.constexpr,
    N: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Persistent flat gated RMSNorm for contiguous prefill tensors when rstd is not needed."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    cols = tl.arange(0, N)
    w = tl.load(W + cols).to(tl.float32)[None, :]
    n_tiles = (M + BLOCK_M - 1) // BLOCK_M
    for tile_id in range(pid, n_tiles, num_pids):
        rows = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < M
        r64 = rows.to(tl.int64)
        x = tl.load(X + r64[:, None] * stride_x_row + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        z = tl.load(Z + r64[:, None] * stride_z_row + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=1) / N
        rstd = (1.0 / tl.sqrt(var + eps))[:, None]
        y = x * rstd * w
        if ACTIVATION == 0:
            y = y * (z * tl.sigmoid(z))
        else:
            y = y * tl.sigmoid(z)
        tl.store(Y + r64[:, None] * stride_y_row + cols[None, :], y, mask=rmask[:, None])


@triton.jit(do_not_specialize=["stride_x_tok", "stride_y_tok", "stride_z_tok", "stride_z_head", "num_tokens", "eps"])
def _rms_norm_gated_3d_prefill_persistent_kernel(
    X,
    Y,
    W,
    Z,
    stride_x_tok: tl.int64,
    stride_y_tok: tl.int64,
    stride_z_tok: tl.int64,
    stride_z_head: tl.int64,
    num_tokens,
    eps,
    NUM_HEADS: tl.constexpr,
    N: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Persistent token-tiled gated RMSNorm for 3D strided gate views (power-of-two head count)."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    cols = tl.arange(0, N)
    heads = tl.arange(0, NUM_HEADS)[:, None]
    w = tl.load(W + cols).to(tl.float32)[None, :]
    for t in range(pid, num_tokens, num_pids):
        t64 = tl.cast(t, tl.int64)
        x = tl.load(X + t64 * stride_x_tok + heads * N + cols[None, :]).to(tl.float32)
        z = tl.load(Z + t64 * stride_z_tok + heads * stride_z_head + cols[None, :]).to(tl.float32)
        var = tl.sum(x * x, axis=1) / N
        rstd = (1.0 / tl.sqrt(var + eps))[:, None]
        y = x * rstd * w
        if ACTIVATION == 0:
            y = y * (z * tl.sigmoid(z))
        else:
            y = y * tl.sigmoid(z)
        tl.store(Y + t64 * stride_y_tok + heads * N + cols[None, :], y)


@triton.jit(do_not_specialize=["stride_x_tok", "stride_y_tok", "stride_z_tok", "stride_z_head", "num_tokens", "eps"])
def _rms_norm_gated_3d_split_prefill_persistent_kernel(
    X,
    Y,
    W,
    Z,
    stride_x_tok: tl.int64,
    stride_y_tok: tl.int64,
    stride_z_tok: tl.int64,
    stride_z_head: tl.int64,
    num_tokens,
    eps,
    HEADS_A: tl.constexpr,
    HEADS_B: tl.constexpr,
    N: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Unmasked 16+8 split gated RMSNorm for 24-head 3D strided prefill gates (e.g. Qwen3.8 TP2)."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    cols = tl.arange(0, N)
    w = tl.load(W + cols).to(tl.float32)[None, :]
    ha = tl.arange(0, HEADS_A)[:, None]
    hb = (HEADS_A + tl.arange(0, HEADS_B))[:, None]
    for t in range(pid, num_tokens, num_pids):
        t64 = tl.cast(t, tl.int64)
        x0 = tl.load(X + t64 * stride_x_tok + ha * N + cols[None, :]).to(tl.float32)
        z0 = tl.load(Z + t64 * stride_z_tok + ha * stride_z_head + cols[None, :]).to(tl.float32)
        y0 = x0 * (1.0 / tl.sqrt(tl.sum(x0 * x0, axis=1) / N + eps))[:, None] * w
        y0 = y0 * (z0 * tl.sigmoid(z0)) if ACTIVATION == 0 else y0 * tl.sigmoid(z0)
        tl.store(Y + t64 * stride_y_tok + ha * N + cols[None, :], y0)

        x1 = tl.load(X + t64 * stride_x_tok + hb * N + cols[None, :]).to(tl.float32)
        z1 = tl.load(Z + t64 * stride_z_tok + hb * stride_z_head + cols[None, :]).to(tl.float32)
        y1 = x1 * (1.0 / tl.sqrt(tl.sum(x1 * x1, axis=1) / N + eps))[:, None] * w
        y1 = y1 * (z1 * tl.sigmoid(z1)) if ACTIVATION == 0 else y1 * tl.sigmoid(z1)
        tl.store(Y + t64 * stride_y_tok + hb * N + cols[None, :], y1)


def layer_norm_fwd_npu(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
    *,
    return_rstd: bool = True,
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size

    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N) or (z.ndim == 3 and z.shape[0] * z.shape[1] == M and z.shape[2] == N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    if (
        not return_rstd
        and is_rms_norm
        and norm_before_gate
        and bias is None
        and z is not None
        and ngroups == 1
        and M >= 4096
        and group_size in (64, 128, 256)
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        if z.ndim == 3 and x.stride(0) == group_size and out.stride(0) == group_size:
            num_tokens, num_heads, _ = z.shape
            if num_heads in (8, 16, 32, 64) and num_heads * group_size <= 8192:
                _rms_norm_gated_3d_prefill_persistent_kernel[(_layernorm_vectorcore_grid(num_tokens),)](
                    x,
                    out,
                    weight,
                    z,
                    num_heads * group_size,
                    num_heads * group_size,
                    z.stride(0),
                    z.stride(1),
                    num_tokens,
                    eps,
                    NUM_HEADS=num_heads,
                    N=group_size,
                    ACTIVATION=_activation_id(activation),
                )
                return out, None, None
            if num_heads == 24 and 16 * group_size <= 4096:
                _rms_norm_gated_3d_split_prefill_persistent_kernel[(_layernorm_vectorcore_grid(num_tokens),)](
                    x,
                    out,
                    weight,
                    z,
                    num_heads * group_size,
                    num_heads * group_size,
                    z.stride(0),
                    z.stride(1),
                    num_tokens,
                    eps,
                    HEADS_A=16,
                    HEADS_B=8,
                    N=group_size,
                    ACTIVATION=_activation_id(activation),
                )
                return out, None, None
        if z.ndim == 2 or (z.ndim == 3 and z.stride(0) == z.shape[1] * z.stride(1)):
            z_flat = z if z.ndim == 2 else z.reshape(M, group_size)
            block_m = 64 if group_size <= 128 else 32
            n_tiles = triton.cdiv(M, block_m)
            _rms_norm_gated_prefill_persistent_kernel[(_layernorm_vectorcore_grid(n_tiles),)](
                x,
                out,
                weight,
                z_flat,
                x.stride(0),
                out.stride(0),
                z_flat.stride(0),
                M,
                eps,
                BLOCK_M=block_m,
                N=group_size,
                ACTIVATION=_activation_id(activation),
            )
            return out, None, None

    mean = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)

    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError(f"layer_norm_fwd_npu: Feature dim too large, got {group_size}, max supported is {BLOCK_N}.")

    # Choose BLOCK_M: e.g., 16, 32, 64 — depends on NPU vector core capacity
    BLOCK_M = 64  # Tune this based on your NPU's register/shared memory

    # Now grid is (num blocks over M, num groups)
    grid = (triton.cdiv(M, BLOCK_M), ngroups)
    _layer_norm_fwd_1pass_kernel_npu[grid](
        x,
        out,
        weight,
        bias,
        z,
        mean,
        rstd,
        x.stride(0),
        out.stride(0),
        z.stride(-2) if z is not None else 0,
        z.stride(0) if z is not None and z.ndim == 3 else 0,
        M,
        group_size,
        eps,
        Z_HEADS=z.shape[1] if z is not None and z.ndim == 3 else 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        NORM_BEFORE_GATE=norm_before_gate,
        IS_RMS_NORM=is_rms_norm,
        ACTIVATION=_activation_id(activation),
        # Remove multibuffer if not needed
    )
    return out, mean, rstd
