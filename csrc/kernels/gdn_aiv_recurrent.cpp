#include <cstddef>
#include <cstdint>

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

// Sync helpers that NEVER stall MTE3 (unlike PipeBarrier<PIPE_ALL>)
__aicore__ inline void SyncMte2ToS() {
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}
__aicore__ inline void SyncVToS() {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}
__aicore__ inline void SyncSToV() {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

// Per-head (bi, hv) persistent worker:
// - Loads q, k, a, b, sidx ONCE per head (shared across all V tiles!)
// - Double-buffers stInQ (prefetches next V tile while computing current V tile)
// - Double-buffers stOutQ (overlaps MTE3 writes with PIPE_V across all Q tokens AND across heads)
// - ZERO PipeBarrier<PIPE_ALL>() inside the main loop!
template <uint32_t TILE_V>
__aicore__ inline void RunGdnHeadWorker(
    GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR v_gm, GM_ADDR state_gm,
    GM_ADDR g_gm, GM_ADDR b_gm, GM_ADDR alog_gm, GM_ADDR dtbias_gm,
    GM_ADDR asl_gm, GM_ADDR sidx_gm, GM_ADDR nacc_gm, GM_ADDR out_gm,
    uint32_t B, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t num_blocks,
    uint32_t q_stride0, uint32_t k_stride0, uint32_t v_stride0,
    uint32_t g_stride0, uint32_t b_stride0,
    uint64_t st_stride_block, uint64_t st_stride_head,
    uint32_t sidx_stride0, uint32_t has_nacc, float scale)
{
    constexpr uint32_t K = 128;
    constexpr uint32_t V = 128;
    constexpr uint32_t TILE_ELEMS = TILE_V * K;
    constexpr uint32_t V_TILES = V / TILE_V;
    constexpr uint32_t MAX_Q = 8;

    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    const uint32_t totalHeads = B * Hv;
    if (aivIdx >= totalHeads) return;
    const uint32_t gqaRatio = Hv / Hk;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> stInQ;
    TQue<QuePosition::VECOUT, 2> stOutQ;
    TQue<QuePosition::VECIN, 1> qkvInQ;
    TQue<QuePosition::VECOUT, 2> outRowQ;

    TBuf<QuePosition::VECCALC> sFBuf, tmpFBuf, deltaBcastBuf;
    TBuf<QuePosition::VECCALC> qFBuf, kFBuf, vFBuf;
    TBuf<QuePosition::VECCALC> kvMemBuf, deltaBuf, outRowFBuf;
    TBuf<QuePosition::VECCALC> redBuf, vecInBuf, vecOutBuf, vecOut2Buf, scBfBuf, scFBuf;
    TBuf<QuePosition::VECCALC> alogBuf, dtbBuf, aslBuf, naccBuf, sidxRowBuf;

    pipe.InitBuffer(stInQ, 2, TILE_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(stOutQ, 2, TILE_ELEMS * sizeof(bfloat16_t));
    pipe.InitBuffer(qkvInQ, 1, MAX_Q * (2 * K + V) * sizeof(bfloat16_t));  // full V=128 loaded once!
    pipe.InitBuffer(outRowQ, 2, TILE_V * sizeof(bfloat16_t));

    pipe.InitBuffer(sFBuf, TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(tmpFBuf, TILE_ELEMS * sizeof(float));
    pipe.InitBuffer(deltaBcastBuf, TILE_V * 8 * sizeof(float));
    pipe.InitBuffer(qFBuf, MAX_Q * K * sizeof(float));
    pipe.InitBuffer(kFBuf, MAX_Q * K * sizeof(float));
    pipe.InitBuffer(vFBuf, MAX_Q * V * sizeof(float));
    pipe.InitBuffer(kvMemBuf, TILE_V * sizeof(float));
    pipe.InitBuffer(deltaBuf, TILE_V * sizeof(float));
    pipe.InitBuffer(outRowFBuf, TILE_V * sizeof(float));
    pipe.InitBuffer(redBuf, 256);
    pipe.InitBuffer(vecInBuf, 128);
    pipe.InitBuffer(vecOutBuf, 128);
    pipe.InitBuffer(vecOut2Buf, 128);
    pipe.InitBuffer(scBfBuf, MAX_Q * 32 * sizeof(bfloat16_t));
    pipe.InitBuffer(scFBuf, MAX_Q * 32 * sizeof(float));
    pipe.InitBuffer(alogBuf, 256);
    pipe.InitBuffer(dtbBuf, 256);
    pipe.InitBuffer(aslBuf, 544);
    pipe.InitBuffer(naccBuf, 512);
    pipe.InitBuffer(sidxRowBuf, 128);

    GlobalTensor<bfloat16_t> qGm, kGm, vGm, stGm, gGm, bGm, outGm;
    GlobalTensor<float> alogGm, dtbGm;
    GlobalTensor<int32_t> aslGm, sidxGm, naccGm;

    qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_gm);
    kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_gm);
    vGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_gm);
    stGm.SetGlobalBuffer((__gm__ bfloat16_t*)state_gm);
    gGm.SetGlobalBuffer((__gm__ bfloat16_t*)g_gm);
    bGm.SetGlobalBuffer((__gm__ bfloat16_t*)b_gm);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);
    alogGm.SetGlobalBuffer((__gm__ float*)alog_gm);
    dtbGm.SetGlobalBuffer((__gm__ float*)dtbias_gm);
    aslGm.SetGlobalBuffer((__gm__ int32_t*)asl_gm);
    sidxGm.SetGlobalBuffer((__gm__ int32_t*)sidx_gm);
    if (has_nacc) naccGm.SetGlobalBuffer((__gm__ int32_t*)nacc_gm);

    LocalTensor<float> sF = sFBuf.Get<float>();
    LocalTensor<float> tmpF = tmpFBuf.Get<float>();
    LocalTensor<float> deltaBcast = deltaBcastBuf.Get<float>();
    LocalTensor<float> qAll = qFBuf.Get<float>();
    LocalTensor<float> kAll = kFBuf.Get<float>();
    LocalTensor<float> vAll = vFBuf.Get<float>();
    LocalTensor<float> kvMem = kvMemBuf.Get<float>();
    LocalTensor<float> delta = deltaBuf.Get<float>();
    LocalTensor<float> outRowF = outRowFBuf.Get<float>();
    LocalTensor<float> redF = redBuf.Get<float>();
    LocalTensor<float> vecIn = vecInBuf.Get<float>();
    LocalTensor<float> vecOut = vecOutBuf.Get<float>();
    LocalTensor<float> vecOut2 = vecOut2Buf.Get<float>();
    LocalTensor<bfloat16_t> scBf = scBfBuf.Get<bfloat16_t>();
    LocalTensor<float> scF = scFBuf.Get<float>();
    LocalTensor<float> alogL = alogBuf.Get<float>();
    LocalTensor<float> dtbL = dtbBuf.Get<float>();
    LocalTensor<int32_t> aslL = aslBuf.Get<int32_t>();
    LocalTensor<int32_t> naccL = naccBuf.Get<int32_t>();
    LocalTensor<int32_t> sidxL = sidxRowBuf.Get<int32_t>();

    // One-time per-layer metadata load
    {
        DataCopyExtParams pH{1, Hv * (uint32_t)sizeof(float), 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
        DataCopyPad(alogL, alogGm[0], pH, padF);
        DataCopyPad(dtbL, dtbGm[0], pH, padF);
        DataCopyExtParams pAsl{1, (B + 1) * (uint32_t)sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyPad(aslL, aslGm[0], pAsl, padI);
        if (has_nacc) {
            DataCopyExtParams pAcc{1, B * (uint32_t)sizeof(int32_t), 0, 0, 0};
            DataCopyPad(naccL, naccGm[0], pAcc, padI);
        }
        SyncMte2ToS();
        uint32_t hvPad = ((Hv + 7) / 8) * 8;
        Exp(alogL, alogL, hvPad);
        SyncVToS();
    }

    const BinaryRepeatParams mulRowBcast{1, 1, 1, 16, 16, 0};
    const BinaryRepeatParams mulOuter{1, 0, 1, 16, 1, 0};
    const BinaryRepeatParams addHalf{1, 1, 1, 16, 16, 16};
    const BrcbRepeatParams brcbParams{1, 8};

    float decayArr[MAX_Q];
    float betaArr[MAX_Q];
    int32_t dstSlots[MAX_Q];

    for (uint32_t bh = aivIdx; bh < totalHeads; bh += aivNum) {
        const uint32_t hv = bh % Hv;
        const uint32_t bi = bh / Hv;
        const uint32_t hk = hv / gqaRatio;

        const int32_t ql_i = aslL.GetValue(bi + 1);
        if (ql_i <= 0) continue;
        uint32_t ql = static_cast<uint32_t>(ql_i);
        if (ql > MAX_Q) ql = MAX_Q;

        uint32_t tokOff = 0;
        for (uint32_t j = 0; j < bi; ++j) {
            int32_t lj = aslL.GetValue(j + 1);
            if (lj > 0) tokOff += static_cast<uint32_t>(lj);
        }
        if (tokOff >= T) continue;
        if (tokOff + ql > T) ql = T - tokOff;

        // 1. Load sidx + q, k, v (full V=128!), a, b ONCE for this head
        const uint32_t sidxCount = (sidx_stride0 > 0) ? sidx_stride0 : ql;
        const uint64_t sidxBase = (sidx_stride0 > 0) ? ((uint64_t)bi * sidx_stride0) : (uint64_t)tokOff;
        {
            DataCopyExtParams pS{1, sidxCount * (uint32_t)sizeof(int32_t), 0, 0, 0};
            DataCopyPadExtParams<int32_t> padI{false, 0, 0, -1};
            DataCopyPad(sidxL, sidxGm[sidxBase], pS, padI);
        }

        LocalTensor<bfloat16_t> qkv = qkvInQ.AllocTensor<bfloat16_t>();
        const uint32_t qkvChunk = 2 * K + V;
        DataCopyExtParams p1{1, (uint32_t)sizeof(bfloat16_t), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padB{false, 0, 0, static_cast<bfloat16_t>(0)};
        for (uint32_t ti = 0; ti < ql; ++ti) {
            const uint32_t row = tokOff + ti;
            DataCopy(qkv[ti * qkvChunk], qGm[(uint64_t)row * q_stride0 + (uint64_t)hk * K], K);
            DataCopy(qkv[ti * qkvChunk + K], kGm[(uint64_t)row * k_stride0 + (uint64_t)hk * K], K);
            DataCopy(qkv[ti * qkvChunk + 2 * K], vGm[(uint64_t)row * v_stride0 + (uint64_t)hv * V], V);
            DataCopyPad(scBf[ti * 32], gGm[(uint64_t)row * g_stride0 + hv], p1, padB);
            DataCopyPad(scBf[ti * 32 + 16], bGm[(uint64_t)row * b_stride0 + hv], p1, padB);
        }
        qkvInQ.EnQue(qkv);
        SyncMte2ToS();

        int32_t acc = has_nacc ? naccL.GetValue(bi) : 1;
        if (acc < 1) acc = 1;
        if (static_cast<uint32_t>(acc) > sidxCount) acc = static_cast<int32_t>(sidxCount);
        const int32_t initSlot = sidxL.GetValue(acc - 1);
        for (uint32_t ti = 0; ti < ql; ++ti) {
            dstSlots[ti] = sidxL.GetValue(ti);
        }

        // Prefetch vBlock=0 state tile immediately (overlaps with q/k/a/b precompute!)
        const bool hasInit = (initSlot >= 0 && static_cast<uint32_t>(initSlot) < num_blocks);
        const uint64_t initHeadBase = (uint64_t)initSlot * st_stride_block + (uint64_t)hv * st_stride_head;
        if (hasInit) {
            LocalTensor<bfloat16_t> sIn0 = stInQ.AllocTensor<bfloat16_t>();
            DataCopy(sIn0, stGm[initHeadBase], TILE_ELEMS);
            stInQ.EnQue(sIn0);
        }

        // Unpack q, k, v, a, b ONCE
        qkv = qkvInQ.DeQue<bfloat16_t>();
        for (uint32_t ti = 0; ti < ql; ++ti) {
            Cast(qAll[ti * K], qkv[ti * qkvChunk], RoundMode::CAST_NONE, K);
            Cast(kAll[ti * K], qkv[ti * qkvChunk + K], RoundMode::CAST_NONE, K);
            Cast(vAll[ti * V], qkv[ti * qkvChunk + 2 * K], RoundMode::CAST_NONE, V);
        }
        qkvInQ.FreeTensor(qkv);

        Cast(scF, scBf, RoundMode::CAST_NONE, ql * 32);
        Mul(tmpF, qAll, qAll, ql * K);
        Mul(tmpF[ql * K], kAll, kAll, ql * K);
        PipeBarrier<PIPE_V>();
        Add(tmpF, tmpF, tmpF[64], 64, 2 * ql, addHalf);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(redF, tmpF, 64, 2 * ql, 1, 1, 16);
        SyncVToS();

        const float expAlog = alogL.GetValue(hv);
        const float dtb = dtbL.GetValue(hv);

        Duplicate(vecIn, 0.0f, 32);
        SyncVToS();
        float qSqArr[MAX_Q], kSqArr[MAX_Q], aArr[MAX_Q];
        for (uint32_t ti = 0; ti < ql; ++ti) {
            qSqArr[ti] = redF.GetValue(ti) + 1e-6f;
            kSqArr[ti] = redF.GetValue(ql + ti) + 1e-6f;
            aArr[ti] = scF.GetValue(ti * 32) + dtb;
            float bVal = scF.GetValue(ti * 32 + 16);
            vecIn.SetValue(ti, qSqArr[ti]);
            vecIn.SetValue(8 + ti, kSqArr[ti]);
            vecIn.SetValue(16 + ti, (aArr[ti] > 20.0f) ? 0.0f : aArr[ti]);
            vecIn.SetValue(24 + ti, -bVal);
        }
        SyncSToV();
        Rsqrt(vecOut, vecIn, 16);
        Exp(vecOut2, vecIn[16], 16);
        PipeBarrier<PIPE_V>();
        Adds(vecOut2, vecOut2, 1.0f, 8);
        PipeBarrier<PIPE_V>();
        Ln(vecOut2, vecOut2, 8);
        SyncVToS();

        for (uint32_t ti = 0; ti < ql; ++ti) {
            float sp = (aArr[ti] > 20.0f) ? aArr[ti] : vecOut2.GetValue(ti);
            vecIn.SetValue(ti, -expAlog * sp);
            betaArr[ti] = 1.0f / (1.0f + vecOut2.GetValue(8 + ti));
        }
        SyncSToV();
        Exp(vecIn, vecIn, 8);
        SyncVToS();
        for (uint32_t ti = 0; ti < ql; ++ti) {
            decayArr[ti] = vecIn.GetValue(ti);
            float qInv = vecOut.GetValue(ti);
            qInv = qInv * (1.5f - 0.5f * qSqArr[ti] * qInv * qInv);
            qInv = qInv * (1.5f - 0.5f * qSqArr[ti] * qInv * qInv);
            float kInv = vecOut.GetValue(8 + ti);
            kInv = kInv * (1.5f - 0.5f * kSqArr[ti] * kInv * kInv);
            kInv = kInv * (1.5f - 0.5f * kSqArr[ti] * kInv * kInv);
            Muls(qAll[ti * K], qAll[ti * K], qInv * scale, K);
            Muls(kAll[ti * K], kAll[ti * K], kInv, K);
        }

        // 2. Loop over V tiles with double-buffered prefetch of next V tile!
        for (uint32_t vBlock = 0; vBlock < V_TILES; ++vBlock) {
            const uint32_t v0 = vBlock * TILE_V;
            if (hasInit) {
                LocalTensor<bfloat16_t> sIn = stInQ.DeQue<bfloat16_t>();
                Cast(sF, sIn, RoundMode::CAST_NONE, TILE_ELEMS);
                stInQ.FreeTensor(sIn);
                // Immediately prefetch next V tile (overlapped with all Q tokens!)
                if (vBlock + 1 < V_TILES) {
                    LocalTensor<bfloat16_t> sNext = stInQ.AllocTensor<bfloat16_t>();
                    DataCopy(sNext, stGm[initHeadBase + (uint64_t)(vBlock + 1) * TILE_ELEMS], TILE_ELEMS);
                    stInQ.EnQue(sNext);
                }
            } else {
                Duplicate(sF, 0.0f, TILE_ELEMS);
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t ti = 0; ti < ql; ++ti) {
                LocalTensor<float> qT = qAll[ti * K];
                LocalTensor<float> kT = kAll[ti * K];
                LocalTensor<float> vT = vAll[ti * V + v0];

                Muls(sF, sF, decayArr[ti], TILE_ELEMS);
                PipeBarrier<PIPE_V>();

                Mul(tmpF, sF, kT, 64, TILE_V, mulRowBcast);
                Mul(tmpF[64], sF[64], kT[64], 64, TILE_V, mulRowBcast);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[64], 64, TILE_V, addHalf);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(deltaBcast, tmpF, TILE_V, 64, 1, 1, 16);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(kvMem, deltaBcast, TILE_V / 8, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();

                Sub(delta, vT, kvMem, TILE_V);
                PipeBarrier<PIPE_V>();
                Muls(delta, delta, betaArr[ti], TILE_V);
                PipeBarrier<PIPE_V>();

                Brcb(deltaBcast, delta, TILE_V / 8, brcbParams);
                PipeBarrier<PIPE_V>();
                Mul(tmpF, deltaBcast, kT, 64, TILE_V, mulOuter);
                Mul(tmpF[64], deltaBcast, kT[64], 64, TILE_V, mulOuter);
                PipeBarrier<PIPE_V>();
                Add(sF, sF, tmpF, TILE_ELEMS);
                PipeBarrier<PIPE_V>();

                const int32_t dstSlot = dstSlots[ti];
                if (dstSlot >= 0 && static_cast<uint32_t>(dstSlot) < num_blocks) {
                    LocalTensor<bfloat16_t> sOut = stOutQ.AllocTensor<bfloat16_t>();
                    Cast(sOut, sF, RoundMode::CAST_RINT, TILE_ELEMS);
                    stOutQ.EnQue(sOut);
                    sOut = stOutQ.DeQue<bfloat16_t>();
                    const uint64_t dstOff =
                        (uint64_t)dstSlot * st_stride_block + (uint64_t)hv * st_stride_head + (uint64_t)v0 * K;
                    DataCopy(stGm[dstOff], sOut, TILE_ELEMS);
                    stOutQ.FreeTensor(sOut);
                }

                Mul(tmpF, sF, qT, 64, TILE_V, mulRowBcast);
                Mul(tmpF[64], sF[64], qT[64], 64, TILE_V, mulRowBcast);
                PipeBarrier<PIPE_V>();
                Add(tmpF, tmpF, tmpF[64], 64, TILE_V, addHalf);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(deltaBcast, tmpF, TILE_V, 64, 1, 1, 16);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(outRowF, deltaBcast, TILE_V / 8, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();

                LocalTensor<bfloat16_t> oBf = outRowQ.AllocTensor<bfloat16_t>();
                Cast(oBf, outRowF, RoundMode::CAST_RINT, TILE_V);
                outRowQ.EnQue(oBf);
                oBf = outRowQ.DeQue<bfloat16_t>();
                const uint32_t row = tokOff + ti;
                DataCopy(outGm[(uint64_t)row * (Hv * V) + (uint64_t)hv * V + v0], oBf, TILE_V);
                outRowQ.FreeTensor(oBf);
            }
        }
    }
}


extern "C" __global__ __aicore__ void gdn_aiv_recurrent_bf16_kernel(
    GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR v_gm, GM_ADDR state_gm,
    GM_ADDR g_gm, GM_ADDR b_gm, GM_ADDR alog_gm, GM_ADDR dtbias_gm,
    GM_ADDR asl_gm, GM_ADDR sidx_gm, GM_ADDR nacc_gm, GM_ADDR out_gm,
    uint32_t B, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t num_blocks,
    uint32_t q_stride0, uint32_t k_stride0, uint32_t v_stride0,
    uint32_t g_stride0, uint32_t b_stride0,
    uint64_t st_stride_block, uint64_t st_stride_head,
    uint32_t sidx_stride0, uint32_t has_nacc, float scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunGdnHeadWorker<64>(
        q_gm, k_gm, v_gm, state_gm, g_gm, b_gm, alog_gm, dtbias_gm,
        asl_gm, sidx_gm, nacc_gm, out_gm,
        B, T, Hk, Hv, num_blocks, q_stride0, k_stride0, v_stride0, g_stride0, b_stride0,
        st_stride_block, st_stride_head, sidx_stride0, has_nacc, scale);
}
#endif

extern "C" void launch_gdn_aiv_recurrent_bf16(
    void* stream,
    void* q, void* k, void* v, void* state,
    void* g, void* b, void* alog, void* dtbias,
    void* asl, void* sidx, void* nacc, void* out,
    uint32_t B, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t num_blocks,
    uint32_t q_stride0, uint32_t k_stride0, uint32_t v_stride0,
    uint32_t g_stride0, uint32_t b_stride0,
    uint64_t st_stride_block, uint64_t st_stride_head,
    uint32_t sidx_stride0, uint32_t has_nacc, float scale, uint32_t maxAiv)
{
#ifndef ASCEND_PLATFORM_310P
    if (B == 0 || T == 0 || Hv == 0 || maxAiv == 0) return;
    uint32_t totalHeads = B * Hv;
    uint32_t blkDim = (totalHeads < maxAiv) ? totalHeads : maxAiv;
    gdn_aiv_recurrent_bf16_kernel<<<blkDim, nullptr, stream>>>(
        q, k, v, state, g, b, alog, dtbias, asl, sidx, nacc, out,
        B, T, Hk, Hv, num_blocks,
        q_stride0, k_stride0, v_stride0, g_stride0, b_stride0,
        st_stride_block, st_stride_head, sidx_stride0, has_nacc, scale);
#endif
}
