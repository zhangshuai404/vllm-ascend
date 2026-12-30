#include <cstddef>
#include <cstdint>

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void hc_aiv_gate_mix_bf16_kernel(
    GM_ADDR x_gm, GM_ADDR gate_gm, GM_ADDR out_gm,
    uint32_t T, uint32_t H, uint32_t tileH, uint32_t nChunks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    const uint32_t totalTasks = T * nChunks;
    if (aivIdx >= totalTasks) return;

    const uint32_t tilePad = ((tileH + 63) / 64) * 64;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inX, inG;
    TQue<QuePosition::VECOUT, 2> outQ;
    TBuf<QuePosition::VECCALC> accBuf, xBuf, gBuf;
    pipe.InitBuffer(inX, 2, tilePad * sizeof(bfloat16_t));
    pipe.InitBuffer(inG, 2, tilePad * sizeof(bfloat16_t));
    pipe.InitBuffer(outQ, 2, tilePad * sizeof(bfloat16_t));
    pipe.InitBuffer(accBuf, tilePad * sizeof(float));
    pipe.InitBuffer(xBuf, tilePad * sizeof(float));
    pipe.InitBuffer(gBuf, tilePad * sizeof(float));

    GlobalTensor<bfloat16_t> xGm, gGm, oGm;
    xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_gm, (uint64_t)T * 4 * H);
    gGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate_gm, (uint64_t)T * 4 * H);
    oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm, (uint64_t)T * H);

    LocalTensor<float> acc = accBuf.Get<float>();
    LocalTensor<float> xf = xBuf.Get<float>();
    LocalTensor<float> gf = gBuf.Get<float>();

    for (uint32_t task = aivIdx; task < totalTasks; task += aivNum) {
        const uint32_t row = task / nChunks;
        const uint32_t chunk = task % nChunks;
        const uint32_t colOff = chunk * tileH;
        const uint32_t len = (colOff + tileH <= H) ? tileH : (H - colOff);
        const uint64_t rowBase = (uint64_t)row * 4 * H + colOff;

        // Prefetch s=0 before loop
        {
            LocalTensor<bfloat16_t> x0 = inX.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> g0 = inG.AllocTensor<bfloat16_t>();
            DataCopy(x0, xGm[rowBase], len);
            DataCopy(g0, gGm[rowBase], len);
            inX.EnQue(x0);
            inG.EnQue(g0);
        }

        for (uint32_t s = 0; s < 4; ++s) {
            LocalTensor<bfloat16_t> xLoc = inX.DeQue<bfloat16_t>();
            LocalTensor<bfloat16_t> gLoc = inG.DeQue<bfloat16_t>();
            Cast(xf, xLoc, RoundMode::CAST_NONE, len);
            Cast(gf, gLoc, RoundMode::CAST_NONE, len);
            inX.FreeTensor(xLoc);
            inG.FreeTensor(gLoc);

            // Immediately prefetch s+1 while PIPE_V runs sigmoid + mul + axpy!
            if (s + 1 < 4) {
                const uint64_t nextOff = rowBase + (uint64_t)(s + 1) * H;
                LocalTensor<bfloat16_t> xN = inX.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> gN = inG.AllocTensor<bfloat16_t>();
                DataCopy(xN, xGm[nextOff], len);
                DataCopy(gN, gGm[nextOff], len);
                inX.EnQue(xN);
                inG.EnQue(gN);
            }

            // sigmoid(gf) = 1 / (1 + exp(-gf))
            Muls(gf, gf, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(gf, gf, len);
            PipeBarrier<PIPE_V>();
            Adds(gf, gf, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Reciprocal(gf, gf, len);
            PipeBarrier<PIPE_V>();
            Mul(xf, xf, gf, len);
            PipeBarrier<PIPE_V>();
            if (s == 0) {
                Muls(acc, xf, 0.25f, len);
            } else {
                Axpy(acc, xf, 0.25f, len);
            }
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<bfloat16_t> oLoc = outQ.AllocTensor<bfloat16_t>();
        Cast(oLoc, acc, RoundMode::CAST_RINT, len);
        outQ.EnQue(oLoc);
        oLoc = outQ.DeQue<bfloat16_t>();
        DataCopy(oGm[(uint64_t)row * H + colOff], oLoc, len);
        outQ.FreeTensor(oLoc);
    }
}
#endif

extern "C" void launch_hc_aiv_gate_mix_bf16(
    void* stream, void* x, void* gate, void* out,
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
    uint32_t blk = (totalTasks < maxAiv) ? totalTasks : maxAiv;
    hc_aiv_gate_mix_bf16_kernel<<<blk, nullptr, stream>>>(x, gate, out, T, H, tileH, nChunks);
#endif
}
