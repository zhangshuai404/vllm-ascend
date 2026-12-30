#include <cstddef>
#include <cstdint>

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void qsa_pack_group_indices_aiv_kernel(
    GM_ADDR block_indices_gm,
    GM_ADDR query_positions_gm,
    GM_ADDR seq_lengths_gm,
    GM_ADDR token_to_req_gm,
    GM_ADDR out_gm,
    uint32_t rows,
    uint32_t num_reqs,
    uint32_t block_topk,
    uint32_t compress_ratio,
    uint32_t out_width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    if (aivIdx >= rows) return;

    const uint32_t bufElems = ((out_width + 15) / 16) * 16;
    const uint32_t topkPad = ((block_topk + 15) / 16) * 16;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;
    TQue<QuePosition::VECOUT, 2> outQ;
    pipe.InitBuffer(inQ, 2, topkPad * sizeof(int32_t));
    pipe.InitBuffer(outQ, 2, bufElems * sizeof(int32_t));

    GlobalTensor<int32_t> biGm, slGm, t2rGm, outGm;
    GlobalTensor<int64_t> qpGm;
    biGm.SetGlobalBuffer((__gm__ int32_t*)block_indices_gm, (uint64_t)rows * block_topk);
    qpGm.SetGlobalBuffer((__gm__ int64_t*)query_positions_gm, (uint64_t)rows);
    slGm.SetGlobalBuffer((__gm__ int32_t*)seq_lengths_gm, (uint64_t)num_reqs);
    t2rGm.SetGlobalBuffer((__gm__ int32_t*)token_to_req_gm, (uint64_t)rows);
    outGm.SetGlobalBuffer((__gm__ int32_t*)out_gm, (uint64_t)rows * out_width);

    DataCopyExtParams outParams{1, static_cast<uint32_t>(out_width * sizeof(int32_t)), 0, 0, 0};

    // Prefetch first row
    {
        LocalTensor<int32_t> in0 = inQ.AllocTensor<int32_t>();
        DataCopy(in0, biGm[(uint64_t)aivIdx * block_topk], block_topk);
        inQ.EnQue(in0);
    }

    for (uint32_t row = aivIdx; row < rows; row += aivNum) {
        const uint32_t nextRow = row + aivNum;
        if (nextRow < rows) {
            LocalTensor<int32_t> inN = inQ.AllocTensor<int32_t>();
            DataCopy(inN, biGm[(uint64_t)nextRow * block_topk], block_topk);
            inQ.EnQue(inN);
        }

        const int64_t qpos = qpGm.GetValue(row);
        const int32_t req = t2rGm.GetValue(row);
        int32_t seqlen = 0;
        if (req >= 0 && static_cast<uint32_t>(req) < num_reqs) {
            seqlen = slGm.GetValue(req);
        }
        const int64_t qp1 = qpos + 1;
        int64_t cg = qp1 / static_cast<int64_t>(compress_ratio);
        const int64_t sl_g = static_cast<int64_t>(seqlen) / static_cast<int64_t>(compress_ratio);
        if (sl_g < cg) cg = sl_g;
        if (static_cast<int64_t>(block_topk) < cg) cg = static_cast<int64_t>(block_topk);
        if (cg < 0) cg = 0;
        const uint32_t complete_groups = static_cast<uint32_t>(cg);

        const int64_t tail_start = (qp1 / static_cast<int64_t>(compress_ratio)) * static_cast<int64_t>(compress_ratio);
        int64_t tc = qp1 - tail_start;
        if (tc > static_cast<int64_t>(compress_ratio - 1)) tc = static_cast<int64_t>(compress_ratio - 1);
        const int64_t rem_sl = static_cast<int64_t>(seqlen) - tail_start;
        if (rem_sl < tc) tc = rem_sl;
        if (tc < 0) tc = 0;
        const uint32_t valid_tail = static_cast<uint32_t>(tc);

        LocalTensor<int32_t> inLoc = inQ.DeQue<int32_t>();
        LocalTensor<int32_t> outLoc = outQ.AllocTensor<int32_t>();

        if (complete_groups == block_topk) {
            // Fast path: all block_topk groups are valid, direct copy!
            Adds(outLoc, inLoc, static_cast<int32_t>(0), block_topk);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(outLoc, static_cast<int32_t>(-1), bufElems);
            PipeBarrier<PIPE_V>();
            if (complete_groups > 0) {
                const uint32_t copyAligned = (complete_groups / 8) * 8;
                if (copyAligned > 0) {
                    Adds(outLoc, inLoc, static_cast<int32_t>(0), copyAligned);
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t j = copyAligned; j < complete_groups; ++j) {
                    outLoc.SetValue(j, inLoc.GetValue(j));
                }
            }
        }
        inQ.FreeTensor(inLoc);

        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        const int32_t ts32 = static_cast<int32_t>(tail_start);
        for (uint32_t k = 0; k + 1 < compress_ratio; ++k) {
            outLoc.SetValue(block_topk + k, (k < valid_tail) ? (ts32 + static_cast<int32_t>(k)) : static_cast<int32_t>(-1));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);

        outQ.EnQue(outLoc);
        outLoc = outQ.DeQue<int32_t>();
        DataCopyPad(outGm[(uint64_t)row * out_width], outLoc, outParams);
        outQ.FreeTensor(outLoc);
    }
}
#endif

extern "C" void launch_qsa_pack_group_indices_aiv(
    void* stream, void* bi, void* qp, void* sl, void* t2r, void* out,
    uint32_t rows, uint32_t num_reqs, uint32_t block_topk, uint32_t compress_ratio, uint32_t out_width,
    uint32_t maxAiv)
{
#ifndef ASCEND_PLATFORM_310P
    if (rows == 0 || maxAiv == 0) return;
    uint32_t blk = (rows < maxAiv) ? rows : maxAiv;
    qsa_pack_group_indices_aiv_kernel<<<blk, nullptr, stream>>>(
        bi, qp, sl, t2r, out, rows, num_reqs, block_topk, compress_ratio, out_width);
#endif
}
