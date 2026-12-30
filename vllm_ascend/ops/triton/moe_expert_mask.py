# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


def _get_vec_cores(total_blocks: int) -> int:
    try:
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

        try:
            vec_cores = get_vectorcore_num()
        except AssertionError:
            init_device_properties_triton()
            vec_cores = get_vectorcore_num()
    except Exception:
        vec_cores = 40
    return min(max(1, vec_cores), total_blocks)


@triton.jit
def _mask_topk_weights_range_kernel(
    weights_ptr,
    ids_ptr,
    out_ptr,
    n_elements,
    first_expert,
    last_expert,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    b = pid
    while b < num_blocks:
        offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        eid = tl.load(ids_ptr + offs, mask=mask, other=-1)
        w = tl.load(weights_ptr + offs, mask=mask, other=0.0)
        keep = (eid >= first_expert) & (eid < last_expert)
        tl.store(out_ptr + offs, tl.where(keep, w, 0.0), mask=mask)
        b += NUM_PROGS


def mask_topk_weights_range(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    first_expert: int,
    last_expert: int,
) -> torch.Tensor:
    out = torch.empty_like(topk_weights)
    n = topk_weights.numel()
    if n == 0:
        return out
    block_size = 256 if n <= 1024 else (1024 if n <= 16384 else 4096)
    num_progs = _get_vec_cores(triton.cdiv(n, block_size))
    _mask_topk_weights_range_kernel[(num_progs,)](
        topk_weights,
        topk_ids,
        out,
        n,
        first_expert,
        last_expert,
        BLOCK_SIZE=block_size,
        NUM_PROGS=num_progs,
    )
    return out
