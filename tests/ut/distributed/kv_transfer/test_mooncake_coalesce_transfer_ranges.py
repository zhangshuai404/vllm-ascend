# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for contiguous Mooncake KV transfer range coalescing."""

import numpy as np

from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    _batch_transfer_sync,
    coalesce_transfer_ranges,
)


def test_coalesce_single_and_empty() -> None:
    for n in (0, 1):
        src = np.arange(n, dtype=np.uint64) * np.uint64(1024)
        dst = np.arange(n, dtype=np.uint64) * np.uint64(1024) + np.uint64(8192)
        ln = np.full(n, 1024, dtype=np.uint64)
        cs, cd, cl = coalesce_transfer_ranges(src, dst, ln)
        assert np.array_equal(cs, src)
        assert np.array_equal(cd, dst)
        assert np.array_equal(cl, ln)


def test_coalesce_unsorted_contiguous_and_disjoint_runs() -> None:
    # Two contiguous runs presented out-of-order: [1000..4000) and [9000..11000)
    src = np.array([2000, 1000, 10000, 3000, 9000], dtype=np.uint64)
    dst = np.array([6000, 5000, 21000, 7000, 20000], dtype=np.uint64)
    ln = np.array([1000, 1000, 1000, 1000, 1000], dtype=np.uint64)

    cs, cd, cl = coalesce_transfer_ranges(src, dst, ln)
    assert cs.tolist() == [1000, 9000]
    assert cd.tolist() == [5000, 20000]
    assert cl.tolist() == [3000, 2000]
    assert cs.dtype == np.uint64 and cd.dtype == np.uint64 and cl.dtype == np.uint64


def test_coalesce_does_not_merge_when_dst_discontinuous() -> None:
    src = np.array([1000, 2000, 3000], dtype=np.uint64)
    dst = np.array([5000, 9000, 10000], dtype=np.uint64)
    ln = np.array([1000, 1000, 1000], dtype=np.uint64)

    cs, cd, cl = coalesce_transfer_ranges(src, dst, ln)
    assert cs.tolist() == [1000, 2000]
    assert cd.tolist() == [5000, 9000]
    assert cl.tolist() == [1000, 2000]


def test_batch_transfer_sync_uses_coalesced_arrays() -> None:
    captured: list[tuple[str, list[int], list[int], list[int]]] = []

    class _DummyEngine:
        def batch_transfer_sync_read_arrays(self, sid, s, d, ln) -> int:
            captured.append((sid, s.tolist(), d.tolist(), ln.tolist()))
            return 0

    src = np.array([4096, 0, 2048], dtype=np.uint64)
    dst = np.array([14096, 10000, 12048], dtype=np.uint64)
    ln = np.array([2048, 2048, 2048], dtype=np.uint64)

    rc = _batch_transfer_sync(_DummyEngine(), "sess-0", src, dst, ln, "batch_transfer_sync_read")
    assert rc == 0
    assert captured == [("sess-0", [0], [10000], [6144])]
