import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice


def _validate_rope_positions(
    positions: torch.Tensor,
    cache: torch.Tensor,
    tensor: torch.Tensor,
    rope_dim: int,
) -> None:
    """Check the direct-gather ABI using metadata only (safe during capture)."""
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("QSA positions must have one or three axes")
    if positions.shape[-1] != tensor.shape[0] or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA positions must be integer positions for every token")
    if cache.ndim != 2 or cache.shape[0] == 0 or cache.shape[1] != rope_dim or cache.stride(1) != 1:
        raise ValueError("QSA rotary cache must have nonempty, contiguous rotary rows")
    if tensor.dtype != torch.bfloat16 or cache.dtype != tensor.dtype:
        raise ValueError("QSA direct rotary gathering requires a BF16 cache and input")
    if positions.device != tensor.device or cache.device != tensor.device:
        raise ValueError("QSA positions, rotary cache and input must share a device")


@triton.jit(do_not_specialize=["position_stride_axis", "position_stride_token", "cache_rows"])
def _qsa_rmsnorm_mrope_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr,
    input_stride_token,
    input_stride_head,
    weight_stride: tl.constexpr,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id = tl.program_id(1) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)[:, None]
    # Use a row tile so Ascend can slice the normalized rotary lanes directly.
    offsets = tl.arange(0, BLOCK_DIM)[None, :]
    mask = (offsets < HEAD_DIM) & (head_id < NUM_HEADS)
    input_row = input_ptr + token_id * input_stride_token + tl.minimum(head_id, NUM_HEADS - 1) * input_stride_head
    values = tl.load(input_row + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets * weight_stride, mask=offsets < HEAD_DIM, other=0.0).to(tl.float32) + 1.0
    variance = tl.sum(values * values, axis=1) / HEAD_DIM
    reciprocal_std = tl.rsqrt(variance + EPS)
    normalized = (values * reciprocal_std[:, None] * weight).to(tl.bfloat16)

    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    rotary_offsets = tl.arange(0, HALF_ROPE_DIM)
    if GATHER_CACHE:
        if HAS_MROPE:
            # Pair indices cycle through t/h/w (0/1/2); each section count
            # becomes an interleaved index cutoff after multiplying by 3.
            h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
            w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
            axis = tl.where(h_mask, 1, tl.where(w_mask, 2, 0))
            position = tl.load(positions_ptr + axis * position_stride_axis + token_id * position_stride_token)
        else:
            # Keep the shared position scalar: an all-zero axis vector creates
            # a repeated-address gather unsupported by Triton Ascend lowering.
            position = tl.load(positions_ptr + token_id * position_stride_token)
        position = tl.minimum(tl.maximum(position, 0), cache_rows - 1)
        cache_row = cos_sin_ptr + position.to(tl.int64) * cos_sin_stride_token
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
    elif HAS_MROPE:
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
        cache_row = cos_sin_ptr + token_id * cos_sin_stride_token
        cos_t = tl.load(cache_row + rotary_offsets).to(tl.float32)
        cos_h = tl.load(cache_row + cos_sin_stride_axis + rotary_offsets).to(tl.float32)
        cos_w = tl.load(cache_row + 2 * cos_sin_stride_axis + rotary_offsets).to(tl.float32)
        sin_t = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        sin_h = tl.load(cache_row + cos_sin_stride_axis + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        sin_w = tl.load(cache_row + 2 * cos_sin_stride_axis + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    else:
        cache_row = cos_sin_ptr + token_id * cos_sin_stride_token
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
    # Reuse the BF16-rounded normalization in registers. Keep the product
    # casts below: the decomposed BF16 RoPE rounds each product before adding.
    first = extract_slice(normalized, offsets=(0, 0), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    second = extract_slice(normalized, offsets=(0, HALF_ROPE_DIM), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    first_cos = (first * cos).to(tl.bfloat16)
    second_sin = (second * sin).to(tl.bfloat16)
    second_cos = (second * cos).to(tl.bfloat16)
    first_sin = (first * sin).to(tl.bfloat16)
    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
    rotated_second = (second_cos + first_sin).to(tl.bfloat16)

    output_row = output_ptr + token_id * output_stride_token + tl.minimum(head_id, NUM_HEADS - 1) * output_stride_head
    output = insert_slice(normalized, rotated_first, offsets=(0, 0), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    output = insert_slice(
        output, rotated_second, offsets=(0, HALF_ROPE_DIM), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1)
    )
    tl.store(output_row + offsets, output, mask=mask)


def _qsa_mrope_vectorcore_grid(num_tiles: int) -> int:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    init_device_properties_triton()
    cores = get_vectorcore_num()
    if cores <= 0:
        cores = 48
    return max(1, min(cores, num_tiles))


@triton.jit(do_not_specialize=["num_tokens", "position_stride_axis", "position_stride_token", "cache_rows"])
def _qsa_rmsnorm_mrope_prefill_persistent_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr,
    positions_ptr,
    num_tokens,
    input_stride_token: tl.int64,
    input_stride_head: tl.int64,
    cos_sin_stride_token: tl.int64,
    output_stride_token: tl.int64,
    output_stride_head: tl.int64,
    position_stride_axis: tl.int64,
    position_stride_token: tl.int64,
    cache_rows: tl.int64,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EPS: tl.constexpr,
):
    """Persistent prefill RMSNorm+MRoPE avoiding per-lane indirect rotary gathers."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    dims = tl.arange(0, HEAD_DIM)
    rot = tl.arange(0, HALF_ROPE)
    w = tl.load(weight_ptr + dims).to(tl.float32) + 1.0
    if HAS_MROPE:
        h_mask = (rot % 3 == 1) & (rot < MROPE_SECTION_H * 3)
        w_mask = (rot % 3 == 2) & (rot < MROPE_SECTION_W * 3)
    h_offs = tl.arange(0, NUM_HEADS)
    n_t = (num_tokens + BLOCK_T - 1) // BLOCK_T
    dt_idx = tl.arange(0, BLOCK_T)[:, None]
    for tid in range(pid, n_t, num_pids):
        t0 = tid * BLOCK_T
        t_offs = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offs < num_tokens
        t_offs64 = t_offs.to(tl.int64)
        t0_64 = tl.cast(t0, tl.int64)
        pt0 = tl.load(positions_ptr + t0_64 * position_stride_token).to(tl.int64)
        pt_vec = tl.load(positions_ptr + t_offs64 * position_stride_token, mask=t_mask, other=pt0).to(tl.int64)
        is_seq = tl.sum(((pt_vec != (pt0 + tl.arange(0, BLOCK_T))) & t_mask).to(tl.int32)) == 0
        if HAS_MROPE:
            ph_vec = tl.load(
                positions_ptr + position_stride_axis + t_offs64 * position_stride_token, mask=t_mask, other=pt0
            ).to(tl.int64)
            pw_vec = tl.load(
                positions_ptr + 2 * position_stride_axis + t_offs64 * position_stride_token, mask=t_mask, other=pt0
            ).to(tl.int64)
            is_seq = is_seq & (tl.sum((((ph_vec != pt_vec) | (pw_vec != pt_vec)) & t_mask).to(tl.int32)) == 0)
        is_seq = (
            is_seq & (cache_rows >= BLOCK_T) & (pt0 >= 0) & (pt0 <= cache_rows - BLOCK_T) & (t0 + BLOCK_T <= num_tokens)
        )
        if is_seq:
            cs_base = cos_sin_ptr + pt0 * cos_sin_stride_token
            cos_2d = tl.load(cs_base + dt_idx.to(tl.int64) * cos_sin_stride_token + rot[None, :]).to(tl.float32)
            sin_2d = tl.load(cs_base + dt_idx.to(tl.int64) * cos_sin_stride_token + HALF_ROPE + rot[None, :]).to(
                tl.float32
            )
            tok_2d = (t0 + dt_idx).to(tl.int64)
            for h in tl.static_range(NUM_HEADS):
                v = tl.load(input_ptr + tok_2d * input_stride_token + h * input_stride_head + dims[None, :]).to(
                    tl.float32
                )
                rstd = tl.rsqrt(tl.sum(v * v, axis=1) / HEAD_DIM + EPS)[:, None]
                n = (v * rstd * w[None, :]).to(tl.bfloat16)
                first = extract_slice(n, offsets=(0, 0), sizes=(BLOCK_T, HALF_ROPE), strides=(1, 1))
                second = extract_slice(n, offsets=(0, HALF_ROPE), sizes=(BLOCK_T, HALF_ROPE), strides=(1, 1))
                r1 = ((first * cos_2d).to(tl.bfloat16) - (second * sin_2d).to(tl.bfloat16)).to(tl.bfloat16)
                r2 = ((second * cos_2d).to(tl.bfloat16) + (first * sin_2d).to(tl.bfloat16)).to(tl.bfloat16)
                out_t = insert_slice(n, r1, offsets=(0, 0), sizes=(BLOCK_T, HALF_ROPE), strides=(1, 1))
                out_t = insert_slice(out_t, r2, offsets=(0, HALF_ROPE), sizes=(BLOCK_T, HALF_ROPE), strides=(1, 1))
                tl.store(output_ptr + tok_2d * output_stride_token + h * output_stride_head + dims[None, :], out_t)
        else:
            for dt in range(0, BLOCK_T):
                tok = t0 + dt
                if tok < num_tokens:
                    tok64 = tl.cast(tok, tl.int64)
                    pt = tl.minimum(
                        tl.maximum(tl.load(positions_ptr + tok64 * position_stride_token).to(tl.int64), 0),
                        cache_rows - 1,
                    )
                    if HAS_MROPE:
                        ph = tl.minimum(
                            tl.maximum(
                                tl.load(positions_ptr + position_stride_axis + tok64 * position_stride_token).to(
                                    tl.int64
                                ),
                                0,
                            ),
                            cache_rows - 1,
                        )
                        pw = tl.minimum(
                            tl.maximum(
                                tl.load(positions_ptr + 2 * position_stride_axis + tok64 * position_stride_token).to(
                                    tl.int64
                                ),
                                0,
                            ),
                            cache_rows - 1,
                        )
                        rt = cos_sin_ptr + pt * cos_sin_stride_token
                        if (pt == ph) & (pt == pw):
                            cos = tl.load(rt + rot).to(tl.float32)[None, :]
                            sin = tl.load(rt + HALF_ROPE + rot).to(tl.float32)[None, :]
                        else:
                            rh = cos_sin_ptr + ph * cos_sin_stride_token
                            rw = cos_sin_ptr + pw * cos_sin_stride_token
                            cos = tl.where(
                                h_mask,
                                tl.load(rh + rot).to(tl.float32),
                                tl.where(w_mask, tl.load(rw + rot).to(tl.float32), tl.load(rt + rot).to(tl.float32)),
                            )[None, :]
                            sin = tl.where(
                                h_mask,
                                tl.load(rh + HALF_ROPE + rot).to(tl.float32),
                                tl.where(
                                    w_mask,
                                    tl.load(rw + HALF_ROPE + rot).to(tl.float32),
                                    tl.load(rt + HALF_ROPE + rot).to(tl.float32),
                                ),
                            )[None, :]
                    else:
                        rt = cos_sin_ptr + pt * cos_sin_stride_token
                        cos = tl.load(rt + rot).to(tl.float32)[None, :]
                        sin = tl.load(rt + HALF_ROPE + rot).to(tl.float32)[None, :]
                    v = tl.load(
                        input_ptr + tok64 * input_stride_token + h_offs[:, None] * input_stride_head + dims[None, :]
                    ).to(tl.float32)
                    rstd = tl.rsqrt(tl.sum(v * v, axis=1) / HEAD_DIM + EPS)[:, None]
                    n = (v * rstd * w[None, :]).to(tl.bfloat16)
                    first = extract_slice(n, offsets=(0, 0), sizes=(NUM_HEADS, HALF_ROPE), strides=(1, 1))
                    second = extract_slice(n, offsets=(0, HALF_ROPE), sizes=(NUM_HEADS, HALF_ROPE), strides=(1, 1))
                    r1 = ((first * cos).to(tl.bfloat16) - (second * sin).to(tl.bfloat16)).to(tl.bfloat16)
                    r2 = ((second * cos).to(tl.bfloat16) + (first * sin).to(tl.bfloat16)).to(tl.bfloat16)
                    out_t = insert_slice(n, r1, offsets=(0, 0), sizes=(NUM_HEADS, HALF_ROPE), strides=(1, 1))
                    out_t = insert_slice(
                        out_t, r2, offsets=(0, HALF_ROPE), sizes=(NUM_HEADS, HALF_ROPE), strides=(1, 1)
                    )
                    tl.store(
                        output_ptr + tok64 * output_stride_token + h_offs[:, None] * output_stride_head + dims[None, :],
                        out_t,
                    )


def triton_qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize and rotate, using a full cache when positions are supplied."""
    if tensor.ndim != 3:
        raise ValueError("QSA norm+RoPE input must be [tokens, heads, head_dim]")
    if tensor.dtype != torch.bfloat16 or weight.dtype != tensor.dtype:
        raise ValueError("QSA norm+RoPE requires BF16 input and weight")
    if weight.device != tensor.device:
        raise ValueError("QSA norm+RoPE weight and input must share a device")
    if tensor.stride(-1) != 1 or weight.ndim != 1 or weight.shape[0] != tensor.shape[-1]:
        raise ValueError("QSA norm+RoPE requires contiguous head rows and matching weight")
    if cos_sin.ndim not in (2, 3) or cos_sin.shape[-1] != rope_dim:
        raise ValueError("QSA norm+RoPE received an invalid rotary cache view")
    if rope_dim <= 0 or rope_dim > tensor.shape[-1] or rope_dim % 2:
        raise ValueError("QSA norm+RoPE requires an even rotary width")
    if positions is None and cos_sin.shape[-2] != tensor.shape[0]:
        raise ValueError("QSA norm+RoPE token and rotary rows must match")

    if positions is not None:
        _validate_rope_positions(positions, cos_sin, tensor, rope_dim)
    has_mrope = cos_sin.ndim == 3 if positions is None else positions.ndim == 2
    if has_mrope:
        if (positions is None and cos_sin.shape[0] != 3) or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
        cos_sin_stride_axis = cos_sin.stride(0)
    else:
        cos_sin_stride_axis = 0

    output = torch.empty_like(tensor)
    num_tokens, num_heads, head_dim = tensor.shape
    if not num_tokens:
        return output
    if (
        positions is not None
        and num_tokens >= 256
        and 1 <= num_heads <= 16
        and (num_heads & (num_heads - 1)) == 0
        and head_dim in (64, 128, 256)
        and rope_dim <= head_dim
        and ((rope_dim // 2) & ((rope_dim // 2) - 1)) == 0
        and weight.stride(0) == 1
    ):
        block_t = 64 if head_dim <= 128 else 32
        n_tiles = triton.cdiv(num_tokens, block_t)
        _qsa_rmsnorm_mrope_prefill_persistent_kernel[(_qsa_mrope_vectorcore_grid(n_tiles),)](
            tensor,
            weight,
            cos_sin,
            output,
            positions,
            num_tokens,
            tensor.stride(0),
            tensor.stride(1),
            cos_sin.stride(0),
            output.stride(0),
            output.stride(1),
            positions.stride(0) if has_mrope else 0,
            positions.stride(-1),
            cos_sin.shape[0],
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            ROPE_DIM=rope_dim,
            MROPE_SECTION_H=mrope_section[1] if has_mrope else 0,
            MROPE_SECTION_W=mrope_section[2] if has_mrope else 0,
            HAS_MROPE=has_mrope,
            BLOCK_T=block_t,
            EPS=eps,
        )
        return output
    # Amortize the position/cache reads while keeping each program's UB small.
    block_heads = min(4, triton.next_power_of_2(num_heads))
    _qsa_rmsnorm_mrope_kernel[(num_tokens, triton.cdiv(num_heads, block_heads))](
        tensor,
        weight,
        cos_sin,
        output,
        tensor.stride(0),
        tensor.stride(1),
        weight.stride(0),
        cos_sin_stride_axis,
        cos_sin.stride(-2),
        output.stride(0),
        output.stride(1),
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        EPS=eps,
        MROPE_SECTION_H=mrope_section[1] if has_mrope else 0,
        MROPE_SECTION_W=mrope_section[2] if has_mrope else 0,
        ROPE_DIM=rope_dim,
        HAS_MROPE=has_mrope,
        BLOCK_DIM=triton.next_power_of_2(head_dim),
        BLOCK_HEADS=block_heads,
        positions_ptr=positions,
        position_stride_axis=positions.stride(0) if positions is not None and positions.ndim == 2 else 0,
        position_stride_token=positions.stride(-1) if positions is not None else 0,
        cache_rows=cos_sin.shape[0],
        GATHER_CACHE=positions is not None,
        num_warps=1,
        num_stages=1,
    )
    return output


def triton_qsa_rmsnorm_mrope_fake(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(tensor)


direct_register_custom_op(
    op_name="triton_qsa_rmsnorm_mrope",
    op_func=triton_qsa_rmsnorm_mrope,
    fake_impl=triton_qsa_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
