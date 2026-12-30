#include <cstddef>
#include <cstdint>

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void HcSyncMte2ToS() {
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}
__aicore__ inline void HcSyncMte2ToV() {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
__aicore__ inline void HcSyncVToS() {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

// Mode 0: row-persistent (1 AIV core handles full row across all 4 streams;
//         preloads full gamma once, double-buffers res across s=0..3, zero PIPE_ALL)
// Mode 1: stream-parallel (1 AIV core handles 1 (row, stream) pair; optimal for small T <= aivNum/4)
extern "C" __global__ __aicore__ void hc_aiv_combine_final_norm_bf16_kernel(
    GM_ADDR res_gm, GM_ADDR blk_gm, GM_ADDR inj_gm, GM_ADDR gamma_gm,
    GM_ADDR comb_gm, GM_ADDR norm_gm,
    uint32_t T, uint32_t H, float eps, uint32_t weight_shared, uint32_t gamma_fp32, uint32_t stream_parallel)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    const uint32_t totalTasks = stream_parallel ? (T * 4) : T;
    if (aivIdx >= totalTasks) return;

    const uint32_t hPad = ((H + 63) / 64) * 64;
    const bool preloadAllGamma = (!weight_shared && H <= 2560);
    const uint32_t gammaElems = preloadAllGamma ? (4 * H) : H;
    const uint32_t gammaPad = ((gammaElems + 63) / 64) * 64;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQ;
    TQue<QuePosition::VECOUT, 2> outCombQ, outNormQ;
    TBuf<QuePosition::VECCALC> blkBuf, gammaBuf, f0Buf, f1Buf, workBuf, sumBuf, injBf16Buf, injF32Buf;

    pipe.InitBuffer(inQ, 2, hPad * sizeof(bfloat16_t));
    pipe.InitBuffer(outCombQ, 2, hPad * sizeof(bfloat16_t));
    pipe.InitBuffer(outNormQ, 2, hPad * sizeof(bfloat16_t));
    pipe.InitBuffer(blkBuf, hPad * sizeof(float));
    pipe.InitBuffer(gammaBuf, gammaPad * sizeof(float));
    pipe.InitBuffer(f0Buf, hPad * sizeof(float));
    pipe.InitBuffer(f1Buf, hPad * sizeof(float));
    pipe.InitBuffer(workBuf, hPad * sizeof(float));
    pipe.InitBuffer(sumBuf, 64 * sizeof(float));
    pipe.InitBuffer(injBf16Buf, 32 * sizeof(bfloat16_t));
    pipe.InitBuffer(injF32Buf, 32 * sizeof(float));

    GlobalTensor<bfloat16_t> resGm, blkGm, injGm, gammaGm, combGm, normGm;
    GlobalTensor<float> gammaGmF;
    resGm.SetGlobalBuffer((__gm__ bfloat16_t*)res_gm, (uint64_t)T * 4 * H);
    blkGm.SetGlobalBuffer((__gm__ bfloat16_t*)blk_gm, (uint64_t)T * H);
    injGm.SetGlobalBuffer((__gm__ bfloat16_t*)inj_gm, (uint64_t)T * 4);
    gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma_gm, (uint64_t)(weight_shared ? H : (4 * H)));
    gammaGmF.SetGlobalBuffer((__gm__ float*)gamma_gm, (uint64_t)(weight_shared ? H : (4 * H)));
    combGm.SetGlobalBuffer((__gm__ bfloat16_t*)comb_gm, (uint64_t)T * 4 * H);
    normGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_gm, (uint64_t)T * 4 * H);

    LocalTensor<float> blkF = blkBuf.Get<float>();
    LocalTensor<float> gamF = gammaBuf.Get<float>();
    LocalTensor<float> f0 = f0Buf.Get<float>();
    LocalTensor<float> f1 = f1Buf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> sumT = sumBuf.Get<float>();
    LocalTensor<bfloat16_t> injB = injBf16Buf.Get<bfloat16_t>();
    LocalTensor<float> injF = injF32Buf.Get<float>();

    // Preload gamma once before task loop (covers both weight_shared and H<=2560 full 4*H!)
    if (weight_shared || preloadAllGamma) {
        if (gamma_fp32) {
            DataCopy(gamF, gammaGmF[0], gammaElems);
            HcSyncMte2ToV();
        } else {
            uint32_t chunks = preloadAllGamma ? 4u : 1u;
            for (uint32_t c = 0; c < chunks; ++c) {
                LocalTensor<bfloat16_t> gLoc = inQ.AllocTensor<bfloat16_t>();
                DataCopy(gLoc, gammaGm[(uint64_t)c * H], H);
                inQ.EnQue(gLoc);
                gLoc = inQ.DeQue<bfloat16_t>();
                Cast(gamF[c * H], gLoc, RoundMode::CAST_NONE, H);
                inQ.FreeTensor(gLoc);
            }
        }
        Adds(gamF, gamF, 1.0f, gammaElems);
        PipeBarrier<PIPE_V>();
    }

    const float invH = 1.0f / static_cast<float>(H);
    DataCopyExtParams injParams{1, static_cast<uint32_t>(4 * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> injPad{false, 0, 0, static_cast<bfloat16_t>(0)};

    if (stream_parallel) {
        for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
            const uint32_t row = task >> 2;
            const uint32_t s = task & 3;
            const uint64_t off = (uint64_t)row * 4 * H + (uint64_t)s * H;

            // Issue inj + blk + res loads together before waiting!
            DataCopyPad(injB, injGm[(uint64_t)row * 4], injParams, injPad);
            LocalTensor<bfloat16_t> bLoc = inQ.AllocTensor<bfloat16_t>();
            DataCopy(bLoc, blkGm[(uint64_t)row * H], H);
            inQ.EnQue(bLoc);
            LocalTensor<bfloat16_t> rLoc = inQ.AllocTensor<bfloat16_t>();
            DataCopy(rLoc, resGm[off], H);
            inQ.EnQue(rLoc);

            HcSyncMte2ToV();
            Cast(injF, injB, RoundMode::CAST_NONE, 16);
            HcSyncVToS();
            const float scale = injF.GetValue(s);

            if (!weight_shared && !preloadAllGamma) {
                if (gamma_fp32) {
                    DataCopy(gamF, gammaGmF[(uint64_t)s * H], H);
                    HcSyncMte2ToV();
                } else {
                    // inQ has 2 entries; drain bLoc first below
                }
            }

            bLoc = inQ.DeQue<bfloat16_t>();
            Cast(blkF, bLoc, RoundMode::CAST_NONE, H);
            inQ.FreeTensor(bLoc);

            rLoc = inQ.DeQue<bfloat16_t>();
            Cast(f0, rLoc, RoundMode::CAST_NONE, H);
            inQ.FreeTensor(rLoc);

            if (!weight_shared && !preloadAllGamma && !gamma_fp32) {
                LocalTensor<bfloat16_t> gLoc = inQ.AllocTensor<bfloat16_t>();
                DataCopy(gLoc, gammaGm[(uint64_t)s * H], H);
                inQ.EnQue(gLoc);
                gLoc = inQ.DeQue<bfloat16_t>();
                Cast(gamF, gLoc, RoundMode::CAST_NONE, H);
                inQ.FreeTensor(gLoc);
                Adds(gamF, gamF, 1.0f, H);
            } else if (!weight_shared && !preloadAllGamma && gamma_fp32) {
                Adds(gamF, gamF, 1.0f, H);
            }

            LocalTensor<float> gamS = (preloadAllGamma) ? gamF[s * H] : gamF;

            Axpy(f0, blkF, scale, H);
            PipeBarrier<PIPE_V>();
            LocalTensor<bfloat16_t> cLoc = outCombQ.AllocTensor<bfloat16_t>();
            Cast(cLoc, f0, RoundMode::CAST_RINT, H);
            PipeBarrier<PIPE_V>();
            Cast(f0, cLoc, RoundMode::CAST_NONE, H);
            outCombQ.EnQue(cLoc);
            cLoc = outCombQ.DeQue<bfloat16_t>();
            DataCopy(combGm[off], cLoc, H);
            outCombQ.FreeTensor(cLoc);

            Mul(f1, f0, f0, H);
            PipeBarrier<PIPE_V>();
            ReduceSum<float>(sumT, f1, work, H);
            PipeBarrier<PIPE_V>();
            Muls(sumT, sumT, invH, 8);
            PipeBarrier<PIPE_V>();
            Adds(sumT, sumT, eps, 8);
            HcSyncVToS();
            const float meanSq = sumT.GetValue(0);
            Rsqrt(sumT, sumT, 8);
            HcSyncVToS();
            float invRms = sumT.GetValue(0);
            invRms = invRms * (1.5f - 0.5f * meanSq * invRms * invRms);
            invRms = invRms * (1.5f - 0.5f * meanSq * invRms * invRms);

            Muls(f0, f0, invRms, H);
            PipeBarrier<PIPE_V>();
            Mul(f0, f0, gamS, H);
            PipeBarrier<PIPE_V>();
            LocalTensor<bfloat16_t> nLoc = outNormQ.AllocTensor<bfloat16_t>();
            Cast(nLoc, f0, RoundMode::CAST_RINT, H);
            outNormQ.EnQue(nLoc);
            nLoc = outNormQ.DeQue<bfloat16_t>();
            DataCopy(normGm[off], nLoc, H);
            outNormQ.FreeTensor(nLoc);
        }
    } else {
        for (uint32_t row = aivIdx; row < T; row += aivNum) {
            const uint64_t rowBase = (uint64_t)row * 4 * H;
            DataCopyPad(injB, injGm[(uint64_t)row * 4], injParams, injPad);

            // Issue blk[row] AND prefetch res[row, s=0] together!
            LocalTensor<bfloat16_t> bLoc = inQ.AllocTensor<bfloat16_t>();
            DataCopy(bLoc, blkGm[(uint64_t)row * H], H);
            inQ.EnQue(bLoc);

            LocalTensor<bfloat16_t> rLoc0 = inQ.AllocTensor<bfloat16_t>();
            DataCopy(rLoc0, resGm[rowBase], H);
            inQ.EnQue(rLoc0);

            HcSyncMte2ToV();
            Cast(injF, injB, RoundMode::CAST_NONE, 16);
            bLoc = inQ.DeQue<bfloat16_t>();
            Cast(blkF, bLoc, RoundMode::CAST_NONE, H);
            inQ.FreeTensor(bLoc);
            HcSyncVToS();

            float scales[4];
            scales[0] = injF.GetValue(0);
            scales[1] = injF.GetValue(1);
            scales[2] = injF.GetValue(2);
            scales[3] = injF.GetValue(3);

            for (uint32_t s = 0; s < 4; ++s) {
                const uint64_t off = rowBase + (uint64_t)s * H;
                LocalTensor<bfloat16_t> rLoc = inQ.DeQue<bfloat16_t>();
                Cast(f0, rLoc, RoundMode::CAST_NONE, H);
                inQ.FreeTensor(rLoc);

                // Immediately prefetch res[row, s+1] so MTE2 overlaps with all PIPE_V + MTE3 below!
                if (s + 1 < 4) {
                    LocalTensor<bfloat16_t> rNext = inQ.AllocTensor<bfloat16_t>();
                    DataCopy(rNext, resGm[rowBase + (uint64_t)(s + 1) * H], H);
                    inQ.EnQue(rNext);
                }

                if (!weight_shared && !preloadAllGamma) {
                    if (gamma_fp32) {
                        DataCopy(gamF, gammaGmF[(uint64_t)s * H], H);
                        HcSyncMte2ToV();
                    } else {
                        LocalTensor<bfloat16_t> gLoc = inQ.AllocTensor<bfloat16_t>();
                        DataCopy(gLoc, gammaGm[(uint64_t)s * H], H);
                        inQ.EnQue(gLoc);
                        gLoc = inQ.DeQue<bfloat16_t>();
                        Cast(gamF, gLoc, RoundMode::CAST_NONE, H);
                        inQ.FreeTensor(gLoc);
                    }
                    Adds(gamF, gamF, 1.0f, H);
                    PipeBarrier<PIPE_V>();
                }
                LocalTensor<float> gamS = (preloadAllGamma) ? gamF[s * H] : gamF;

                Axpy(f0, blkF, scales[s], H);
                PipeBarrier<PIPE_V>();
                LocalTensor<bfloat16_t> cLoc = outCombQ.AllocTensor<bfloat16_t>();
                Cast(cLoc, f0, RoundMode::CAST_RINT, H);
                PipeBarrier<PIPE_V>();
                Cast(f0, cLoc, RoundMode::CAST_NONE, H);
                outCombQ.EnQue(cLoc);
                cLoc = outCombQ.DeQue<bfloat16_t>();
                DataCopy(combGm[off], cLoc, H);
                outCombQ.FreeTensor(cLoc);

                Mul(f1, f0, f0, H);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(sumT, f1, work, H);
                PipeBarrier<PIPE_V>();
                Muls(sumT, sumT, invH, 8);
                PipeBarrier<PIPE_V>();
                Adds(sumT, sumT, eps, 8);
                HcSyncVToS();
                const float meanSq = sumT.GetValue(0);
                Rsqrt(sumT, sumT, 8);
                HcSyncVToS();
                float invRms = sumT.GetValue(0);
                invRms = invRms * (1.5f - 0.5f * meanSq * invRms * invRms);
                invRms = invRms * (1.5f - 0.5f * meanSq * invRms * invRms);

                Muls(f0, f0, invRms, H);
                PipeBarrier<PIPE_V>();
                Mul(f0, f0, gamS, H);
                PipeBarrier<PIPE_V>();
                LocalTensor<bfloat16_t> nLoc = outNormQ.AllocTensor<bfloat16_t>();
                Cast(nLoc, f0, RoundMode::CAST_RINT, H);
                outNormQ.EnQue(nLoc);
                nLoc = outNormQ.DeQue<bfloat16_t>();
                DataCopy(normGm[off], nLoc, H);
                outNormQ.FreeTensor(nLoc);
            }
        }
    }
}
#endif

extern "C" void launch_hc_aiv_combine_final_norm_bf16(
    void* stream, void* res, void* blk, void* inj, void* gamma,
    void* comb, void* norm,
    uint32_t T, uint32_t H, float eps, uint32_t weight_shared, uint32_t gamma_fp32, uint32_t maxAiv)
{
#ifndef ASCEND_PLATFORM_310P
    if (T == 0 || H == 0 || maxAiv == 0) return;
    uint32_t streamParallel = (T * 4 <= maxAiv) ? 1 : 0;
    uint32_t totalTasks = streamParallel ? (T * 4) : T;
    uint32_t blkDim = (totalTasks < maxAiv) ? totalTasks : maxAiv;
    hc_aiv_combine_final_norm_bf16_kernel<<<blkDim, nullptr, stream>>>(
        res, blk, inj, gamma, comb, norm, T, H, eps, weight_shared, gamma_fp32, streamParallel);
#endif
}
