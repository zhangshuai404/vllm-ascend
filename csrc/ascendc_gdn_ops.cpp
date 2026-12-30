#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "ascendc_device_utils.h"

extern "C" void launch_gdn_aiv_recurrent_bf16(
    void* stream,
    void* q, void* k, void* v, void* state,
    void* g, void* b, void* alog, void* dtbias,
    void* asl, void* sidx, void* nacc, void* out,
    uint32_t B, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t num_blocks,
    uint32_t q_stride0, uint32_t k_stride0, uint32_t v_stride0,
    uint32_t g_stride0, uint32_t b_stride0,
    uint64_t st_stride_block, uint64_t st_stride_head,
    uint32_t sidx_stride0, uint32_t has_nacc, float scale, uint32_t maxAiv);

namespace vllm_ascend {

at::Tensor gdn_aiv_recurrent_bf16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& state,
    const at::Tensor& g,
    const at::Tensor& b,
    const at::Tensor& alog,
    const at::Tensor& dtbias,
    const at::Tensor& asl,
    const at::Tensor& sidx,
    const c10::optional<at::Tensor>& nacc_opt,
    double scale)
{
    TORCH_CHECK(q.dtype() == at::kBFloat16 && k.dtype() == at::kBFloat16 &&
                v.dtype() == at::kBFloat16 && state.dtype() == at::kBFloat16 &&
                g.dtype() == at::kBFloat16 && b.dtype() == at::kBFloat16,
                "gdn_aiv_recurrent_bf16: bf16 inputs/state required");
    TORCH_CHECK(alog.dtype() == at::kFloat && dtbias.dtype() == at::kFloat,
                "gdn_aiv_recurrent_bf16: fp32 A_log and dt_bias required");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && state.dim() == 4,
                "gdn_aiv_recurrent_bf16: invalid dims");
    uint32_t T = static_cast<uint32_t>(q.size(0));
    uint32_t Hk = static_cast<uint32_t>(q.size(1));
    uint32_t Hv = static_cast<uint32_t>(v.size(1));
    uint32_t K = static_cast<uint32_t>(q.size(2));
    uint32_t V = static_cast<uint32_t>(v.size(2));
    TORCH_CHECK(K == 128 && V == 128 && Hv <= 64 && Hk <= 64 && Hv % Hk == 0,
                "gdn_aiv_recurrent_bf16: requires K=V=128, Hv<=64, Hv%Hk==0");
    TORCH_CHECK(q.stride(2) == 1 && q.stride(1) == 128 &&
                k.stride(2) == 1 && k.stride(1) == 128 &&
                v.stride(2) == 1 && v.stride(1) == 128,
                "gdn_aiv_recurrent_bf16: q/k/v inner strides must be (128, 1)");
    TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == 128,
                "gdn_aiv_recurrent_bf16: state inner strides must be (128, 1)");
    TORCH_CHECK(asl.dim() == 1 && asl.size(0) >= 2 && asl.size(0) <= 129,
                "gdn_aiv_recurrent_bf16: invalid actual_seq_lengths");

    uint32_t B = static_cast<uint32_t>(asl.size(0) - 1);
    uint32_t num_blocks = static_cast<uint32_t>(state.size(0));

    at::Tensor g_c = (g.stride(1) == 1) ? g : g.contiguous();
    at::Tensor b_c = (b.stride(1) == 1) ? b : b.contiguous();
    at::Tensor alog_c = alog.contiguous();
    at::Tensor dtb_c = dtbias.contiguous();
    at::Tensor asl_i32 = (asl.dtype() == at::kInt && asl.is_contiguous()) ? asl : asl.to(at::kInt).contiguous();
    at::Tensor sidx_i32 = (sidx.dtype() == at::kInt && sidx.is_contiguous()) ? sidx : sidx.to(at::kInt).contiguous();
    uint32_t sidx_stride0 = (sidx_i32.dim() == 2) ? static_cast<uint32_t>(sidx_i32.stride(0)) : 0u;
    TORCH_CHECK(sidx_stride0 <= 32, "gdn_aiv_recurrent_bf16: sidx row stride exceeds 32 int32");

    at::Tensor nacc_i32;
    uint32_t has_nacc = 0;
    void* p_nacc = nullptr;
    if (nacc_opt.has_value() && nacc_opt.value().defined()) {
        const at::Tensor& na = nacc_opt.value();
        nacc_i32 = (na.dtype() == at::kInt && na.is_contiguous()) ? na : na.to(at::kInt).contiguous();
        has_nacc = 1;
        p_nacc = nacc_i32.data_ptr();
    }

    at::Tensor out = at::empty({static_cast<int64_t>(T), static_cast<int64_t>(Hv), 128}, v.options());

    void* p_q = q.data_ptr();
    void* p_k = k.data_ptr();
    void* p_v = v.data_ptr();
    void* p_st = state.data_ptr();
    void* p_g = g_c.data_ptr();
    void* p_b = b_c.data_ptr();
    void* p_al = alog_c.data_ptr();
    void* p_dt = dtb_c.data_ptr();
    void* p_asl = asl_i32.data_ptr();
    void* p_sidx = sidx_i32.data_ptr();
    void* p_out = out.data_ptr();

    uint32_t q_s0 = static_cast<uint32_t>(q.stride(0));
    uint32_t k_s0 = static_cast<uint32_t>(k.stride(0));
    uint32_t v_s0 = static_cast<uint32_t>(v.stride(0));
    uint32_t g_s0 = static_cast<uint32_t>(g_c.stride(0));
    uint32_t b_s0 = static_cast<uint32_t>(b_c.stride(0));
    uint64_t st_sb = static_cast<uint64_t>(state.stride(0));
    uint64_t st_sh = static_cast<uint64_t>(state.stride(1));
    float scale_f = static_cast<float>(scale);
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("gdn_aiv_recurrent_bf16");
    cmd.SetCustomHandler([p_q, p_k, p_v, p_st, p_g, p_b, p_al, p_dt, p_asl, p_sidx, p_nacc, p_out,
                          B, T, Hk, Hv, num_blocks, q_s0, k_s0, v_s0, g_s0, b_s0,
                          st_sb, st_sh, sidx_stride0, has_nacc, scale_f, aivNum, stream]() -> int {
        launch_gdn_aiv_recurrent_bf16(
            stream, p_q, p_k, p_v, p_st, p_g, p_b, p_al, p_dt, p_asl, p_sidx, p_nacc, p_out,
            B, T, Hk, Hv, num_blocks, q_s0, k_s0, v_s0, g_s0, b_s0,
            st_sb, st_sh, sidx_stride0, has_nacc, scale_f, aivNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor gdn_aiv_recurrent_bf16_meta(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& state,
    const at::Tensor& g,
    const at::Tensor& b,
    const at::Tensor& alog,
    const at::Tensor& dtbias,
    const at::Tensor& asl,
    const at::Tensor& sidx,
    const c10::optional<at::Tensor>& nacc_opt,
    double scale)
{
    return at::empty({q.size(0), v.size(1), 128}, v.options());
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("gdn_aiv_recurrent_bf16(Tensor q, Tensor k, Tensor v, Tensor(a!) state, Tensor g, Tensor b, Tensor alog, Tensor dtbias, Tensor asl, Tensor sidx, Tensor? nacc, float scale) -> Tensor");
    ops.impl("gdn_aiv_recurrent_bf16", torch::kPrivateUse1, &vllm_ascend::gdn_aiv_recurrent_bf16);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("gdn_aiv_recurrent_bf16", &vllm_ascend::gdn_aiv_recurrent_bf16_meta);
}

#endif  // VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
