#include <cstddef>
#include <cstdint>

#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void qsa_store_c8_kv_aiv_kernel(
    GM_ADDR keys_gm,
    GM_ADDR values_gm,
    GM_ADDR v_scale_gm,
    GM_ADDR slots_gm,
    GM_ADDR key_codes_gm,
    GM_ADDR value_codes_gm,
    GM_ADDR key_scales_gm,
    uint32_t num_rows,
    uint32_t heads,
    uint32_t dim,
    uint32_t page_size,
    uint64_t capacity,
    uint32_t slots_is_int64,
    uint64_t kc_page_stride,
    uint64_t kc_token_stride,
    uint64_t kc_head_stride,
    uint64_t vc_page_stride,
    uint64_t vc_token_stride,
    uint64_t vc_head_stride,
    uint64_t ks_page_stride,
    uint64_t ks_token_stride,
    uint64_t ks_head_stride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t aivNum = GetBlockNum();
    if (aivIdx >= num_rows) return;

    const uint32_t dimPad = ((dim + 63) / 64) * 64;
    const uint32_t maxHeads = (heads > 2) ? 2 : heads;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inKQ, inVQ;
    TQue<QuePosition::VECOUT, 2> outKQ, outVQ, outScQ;
    TBuf<QuePosition::VECCALC> invVsBuf, kfBuf, vfBuf, absBuf, workBuf, tmpHalfBuf, scRedBuf;

    pipe.InitBuffer(inKQ, 2, dimPad * sizeof(bfloat16_t));
    pipe.InitBuffer(inVQ, 2, dimPad * sizeof(bfloat16_t));
    pipe.InitBuffer(outKQ, 2, dimPad * sizeof(int8_t));
    pipe.InitBuffer(outVQ, 2, dimPad * sizeof(int8_t));
    pipe.InitBuffer(invVsBuf, maxHeads * dimPad * sizeof(float));
    pipe.InitBuffer(kfBuf, dimPad * sizeof(float));
    pipe.InitBuffer(vfBuf, dimPad * sizeof(float));
    pipe.InitBuffer(absBuf, dimPad * sizeof(float));
    pipe.InitBuffer(workBuf, dimPad * sizeof(float));
    pipe.InitBuffer(tmpHalfBuf, dimPad * sizeof(half));
    pipe.InitBuffer(outScQ, 2, 16 * sizeof(float));
    pipe.InitBuffer(scRedBuf, 16 * sizeof(float));

    GlobalTensor<bfloat16_t> kGm, vGm;
    GlobalTensor<float> vsGm, ksGm;
    GlobalTensor<int8_t> kcGm, vcGm;
    GlobalTensor<int32_t> sl32Gm;
    GlobalTensor<int64_t> sl64Gm;

    kGm.SetGlobalBuffer((__gm__ bfloat16_t*)keys_gm, (uint64_t)num_rows * heads * dim);
    vGm.SetGlobalBuffer((__gm__ bfloat16_t*)values_gm, (uint64_t)num_rows * heads * dim);
    vsGm.SetGlobalBuffer((__gm__ float*)v_scale_gm, (uint64_t)heads * dim);
    kcGm.SetGlobalBuffer((__gm__ int8_t*)key_codes_gm);
    vcGm.SetGlobalBuffer((__gm__ int8_t*)value_codes_gm);
    ksGm.SetGlobalBuffer((__gm__ float*)key_scales_gm);
    sl32Gm.SetGlobalBuffer((__gm__ int32_t*)slots_gm, (uint64_t)num_rows);
    sl64Gm.SetGlobalBuffer((__gm__ int64_t*)slots_gm, (uint64_t)num_rows);

    LocalTensor<float> invVs = invVsBuf.Get<float>();
    LocalTensor<float> kf = kfBuf.Get<float>();
    LocalTensor<float> vf = vfBuf.Get<float>();
    LocalTensor<float> ab = absBuf.Get<float>();
    LocalTensor<float> wk = workBuf.Get<float>();
    LocalTensor<half> th = tmpHalfBuf.Get<half>();
    LocalTensor<float> scRed = scRedBuf.Get<float>();

    // Preload 1.0f / v_scale for all heads (<=2) once per core!
    for (uint32_t h = 0; h < maxHeads; ++h) {
        DataCopy(invVs[h * dimPad], vsGm[(uint64_t)h * dim], dim);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t h = 0; h < maxHeads; ++h) {
        Reciprocal(invVs[h * dimPad], invVs[h * dimPad], dim);
    }
    PipeBarrier<PIPE_V>();

    DataCopyExtParams scParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    constexpr float kQuantMax = 127.0f;
    constexpr float kScaleMin = 1.1920928955078125e-7f;  // torch.finfo(float32).eps

    for (uint32_t row = aivIdx; row < num_rows; row += aivNum) {
        const int64_t slot = slots_is_int64 ? sl64Gm.GetValue(row) : static_cast<int64_t>(sl32Gm.GetValue(row));
        if (slot < 0 || static_cast<uint64_t>(slot) >= capacity) continue;

        const uint64_t page = static_cast<uint64_t>(slot) / page_size;
        const uint64_t tok = static_cast<uint64_t>(slot) % page_size;

        // Prefetch h=0
        {
            const uint64_t src0 = (uint64_t)row * heads * dim;
            LocalTensor<bfloat16_t> k0 = inKQ.AllocTensor<bfloat16_t>();
            LocalTensor<bfloat16_t> v0 = inVQ.AllocTensor<bfloat16_t>();
            DataCopy(k0, kGm[src0], dim);
            DataCopy(v0, vGm[src0], dim);
            inKQ.EnQue(k0);
            inVQ.EnQue(v0);
        }

        for (uint32_t h = 0; h < heads; ++h) {
            if (h + 1 < heads) {
                const uint64_t srcN = ((uint64_t)row * heads + (h + 1)) * dim;
                LocalTensor<bfloat16_t> kN = inKQ.AllocTensor<bfloat16_t>();
                LocalTensor<bfloat16_t> vN = inVQ.AllocTensor<bfloat16_t>();
                DataCopy(kN, kGm[srcN], dim);
                DataCopy(vN, vGm[srcN], dim);
                inKQ.EnQue(kN);
                inVQ.EnQue(vN);
            }

            LocalTensor<bfloat16_t> kLoc = inKQ.DeQue<bfloat16_t>();
            LocalTensor<bfloat16_t> vLoc = inVQ.DeQue<bfloat16_t>();
            Cast(kf, kLoc, RoundMode::CAST_NONE, dim);
            Cast(vf, vLoc, RoundMode::CAST_NONE, dim);
            inKQ.FreeTensor(kLoc);
            inVQ.FreeTensor(vLoc);
            PipeBarrier<PIPE_V>();

            // Dynamic per-head INT8 K quantization
            Abs(ab, kf, dim);
            PipeBarrier<PIPE_V>();
            ReduceMax<float>(scRed, ab, wk, dim, false);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float k_sc = scRed.GetValue(0) / kQuantMax;
            if (k_sc < kScaleMin) k_sc = kScaleMin;
            LocalTensor<float> scLoc = outScQ.AllocTensor<float>();
            scLoc.SetValue(0, k_sc);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            outScQ.EnQue(scLoc);
            scLoc = outScQ.DeQue<float>();
            DataCopyPad(ksGm[page * ks_page_stride + tok * ks_token_stride + h * ks_head_stride], scLoc, scParams);
            outScQ.FreeTensor(scLoc);

            const float inv_k_sc = 1.0f / k_sc;
            Muls(kf, kf, inv_k_sc, dim);
            PipeBarrier<PIPE_V>();
            Mins(kf, kf, 127.0f, dim);
            PipeBarrier<PIPE_V>();
            Maxs(kf, kf, -127.0f, dim);
            PipeBarrier<PIPE_V>();
            Cast(th, kf, RoundMode::CAST_RINT, dim);
            PipeBarrier<PIPE_V>();
            LocalTensor<int8_t> ko = outKQ.AllocTensor<int8_t>();
            Cast(ko, th, RoundMode::CAST_RINT, dim);
            outKQ.EnQue(ko);

            // Static per-channel INT8 V quantization
            LocalTensor<float> iv = invVs[(h < maxHeads ? h : 0) * dimPad];
            Mul(vf, vf, iv, dim);
            PipeBarrier<PIPE_V>();
            Mins(vf, vf, 127.0f, dim);
            PipeBarrier<PIPE_V>();
            Maxs(vf, vf, -128.0f, dim);
            PipeBarrier<PIPE_V>();
            Cast(th, vf, RoundMode::CAST_RINT, dim);
            PipeBarrier<PIPE_V>();
            LocalTensor<int8_t> vo = outVQ.AllocTensor<int8_t>();
            Cast(vo, th, RoundMode::CAST_RINT, dim);
            outVQ.EnQue(vo);

            ko = outKQ.DeQue<int8_t>();
            vo = outVQ.DeQue<int8_t>();
            DataCopy(kcGm[page * kc_page_stride + tok * kc_token_stride + h * kc_head_stride], ko, dim);
            DataCopy(vcGm[page * vc_page_stride + tok * vc_token_stride + h * vc_head_stride], vo, dim);
            outKQ.FreeTensor(ko);
            outVQ.FreeTensor(vo);
        }
    }
}
#endif

extern "C" void launch_qsa_store_c8_kv_aiv(
    void* stream, void* keys, void* values, void* v_scale, void* slots,
    void* kc, void* vc, void* ks,
    uint32_t num_rows, uint32_t heads, uint32_t dim, uint32_t page_size, uint64_t capacity,
    uint32_t slots_is_int64,
    uint64_t kc_ps, uint64_t kc_ts, uint64_t kc_hs,
    uint64_t vc_ps, uint64_t vc_ts, uint64_t vc_hs,
    uint64_t ks_ps, uint64_t ks_ts, uint64_t ks_hs,
    uint32_t maxAiv)
{
#ifndef ASCEND_PLATFORM_310P
    if (num_rows == 0 || maxAiv == 0) return;
    uint32_t blk = (num_rows < maxAiv) ? num_rows : maxAiv;
    qsa_store_c8_kv_aiv_kernel<<<blk, nullptr, stream>>>(
        keys, values, v_scale, slots, kc, vc, ks,
        num_rows, heads, dim, page_size, capacity, slots_is_int64,
        kc_ps, kc_ts, kc_hs, vc_ps, vc_ts, vc_hs, ks_ps, ks_ts, ks_hs);
#endif
}
