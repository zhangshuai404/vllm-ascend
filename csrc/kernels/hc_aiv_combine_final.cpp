#include <cstddef>
#include <cstdint>

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void HcCfSyncMte2ToV() {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}
__aicore__ inline void HcCfSyncVToS() {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

extern "C" __global__ __aicore__ void hc_aiv_combine_final_bf16_kernel(
    GM_ADDR res_gm, GM_ADDR blk_gm, GM_ADDR inj_gm, GM_ADDR out_gm,
    uint32_t T, uint32_t H, uint32_t tileH, uint32_t nChunks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    const uint32_t totalTasks = T * nChunks;
    if (aivIdx >= totalTasks) return;

    const uint32_t tilePad = ((tileH + 63) / 64) * 64;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inResQ;
    TQue<QuePosition::VECIN, 1> inBlkQ;
    TQue<QuePosition::VECOUT, 2> outQ;
    TBuf<QuePosition::VECCALC> blkBuf, resBuf, injBf16Buf, injF32Buf;

    pipe.InitBuffer(inResQ, 2, tilePad * sizeof(bfloat16_t));
    pipe.InitBuffer(inBlkQ, 1, tilePad * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ, 2, tilePad * sizeof(bfloat16_t));
    pipe.InitBuffer(blkBuf, tilePad * sizeof(float));
    pipe.InitBuffer(resBuf, tilePad * sizeof(float));
    pipe.InitBuffer(injBf16Buf, 32 * sizeof(bfloat16_t));
    pipe.InitBuffer(injF32Buf, 32 * sizeof(float));

    GlobalTensor<bfloat16_t> resGm, blkGm, injGm, outGm;
    resGm.SetGlobalBuffer((__gm__ bfloat16_t*)res_gm, (uint64_t)T * 4 * H);
    blkGm.SetGlobalBuffer((__gm__ bfloat16_t*)blk_gm, (uint64_t)T * H);
    injGm.SetGlobalBuffer((__gm__ bfloat16_t*)inj_gm, (uint64_t)T * 4);
    outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm, (uint64_t)T * 4 * H);

    LocalTensor<float> blkF = blkBuf.Get<float>();
    LocalTensor<float> resF = resBuf.Get<float>();
    LocalTensor<bfloat16_t> injB = injBf16Buf.Get<bfloat16_t>();
    LocalTensor<float> injF = injF32Buf.Get<float>();

    DataCopyExtParams injParams{1, static_cast<uint32_t>(4 * sizeof(bfloat16_t)), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> injPad{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
        const uint32_t row = task / nChunks;
        const uint32_t chunk = task % nChunks;
        const uint32_t colOff = chunk * tileH;
        const uint32_t len = (colOff + tileH <= H) ? tileH : (H - colOff);
        const uint64_t rowBase = (uint64_t)row * 4 * H + colOff;

        DataCopyPad(injB, injGm[(uint64_t)row * 4], injParams, injPad);

        LocalTensor<bfloat16_t> bLoc = inBlkQ.AllocTensor<bfloat16_t>();
        DataCopy(bLoc, blkGm[(uint64_t)row * H + colOff], len);
        inBlkQ.EnQue(bLoc);

        LocalTensor<bfloat16_t> r0 = inResQ.AllocTensor<bfloat16_t>();
        DataCopy(r0, resGm[rowBase], len);
        inResQ.EnQue(r0);

        HcCfSyncMte2ToV();
        Cast(injF, injB, RoundMode::CAST_NONE, 16);
        bLoc = inBlkQ.DeQue<bfloat16_t>();
        Cast(blkF, bLoc, RoundMode::CAST_NONE, len);
        inBlkQ.FreeTensor(bLoc);
        HcCfSyncVToS();

        float scales[4];
        scales[0] = injF.GetValue(0);
        scales[1] = injF.GetValue(1);
        scales[2] = injF.GetValue(2);
        scales[3] = injF.GetValue(3);

        for (uint32_t s = 0; s < 4; ++s) {
            const uint64_t off = rowBase + (uint64_t)s * H;
            LocalTensor<bfloat16_t> rLoc = inResQ.DeQue<bfloat16_t>();
            Cast(resF, rLoc, RoundMode::CAST_NONE, len);
            inResQ.FreeTensor(rLoc);

            if (s + 1 < 4) {
                LocalTensor<bfloat16_t> rNext = inResQ.AllocTensor<bfloat16_t>();
                DataCopy(rNext, resGm[rowBase + (uint64_t)(s + 1) * H], len);
                inResQ.EnQue(rNext);
            }

            Axpy(resF, blkF, scales[s], len);
            PipeBarrier<PIPE_V>();

            LocalTensor<bfloat16_t> oLoc = outQ.AllocTensor<bfloat16_t>();
            Cast(oLoc, resF, RoundMode::CAST_RINT, len);
            outQ.EnQue(oLoc);
            oLoc = outQ.DeQue<bfloat16_t>();
            DataCopy(outGm[off], oLoc, len);
            outQ.FreeTensor(oLoc);
        }
    }
}
#endif

extern "C" void launch_hc_aiv_combine_final_bf16(
    void* stream, void* res, void* blk, void* inj, void* out,
    uint32_t T, uint32_t H, uint32_t maxAiv)
{
#ifndef ASCEND_PLATFORM_310P
    if (T == 0 || H == 0 || maxAiv == 0) return;
    uint32_t tileH = H;
    if (T * 4 <= maxAiv && H >= 1024 && (H % 512 == 0)) {
        tileH = 512;
    } else if (T * 2 <= maxAiv && H >= 1024 && (H % 256 == 0)) {
        tileH = H / 2;
        tileH = (tileH / 16) * 16;
    }
    if (tileH > 2560) {
        tileH = 2048;
    }
    uint32_t nChunks = (H + tileH - 1) / tileH;
    uint32_t totalTasks = T * nChunks;
    uint32_t blkNum = (totalTasks < maxAiv) ? totalTasks : maxAiv;
    hc_aiv_combine_final_bf16_kernel<<<blkNum, nullptr, stream>>>(res, blk, inj, out, T, H, tileH, nChunks);
#endif
}
