#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "ascendc_device_utils.h"

extern "C" {
void launch_hc_aic_wup_bf16(void* stream, void* ws_act, void* w_up_zn, void* ws_gate, uint32_t T, uint32_t D, uint32_t R, uint32_t numAic);
void launch_hc_aic_wdown_ksplit(void* stream, void* ws_norm, void* w_down_zn, void* ws_down, uint32_t T, uint32_t D, uint32_t R_in, uint32_t numAic);
void launch_hc_aiv_silu_inject_ksplit(void* stream, void* ws_down, void* ws_act, void* inj_out, uint32_t T, uint32_t R, uint32_t R_in, uint32_t uc, uint32_t maxAiv);
void launch_hc_aiv_gate_mix_bf16(void* stream, void* x, void* gate, void* out, uint32_t T, uint32_t H, uint32_t maxAiv);
void launch_hc_aiv_combine_final_bf16(void* stream, void* res, void* blk, void* inj, void* out, uint32_t T, uint32_t H, uint32_t maxAiv);
void launch_hc_aiv_combine_final_norm_bf16(
    void* stream, void* res, void* blk, void* inj, void* gamma,
    void* comb, void* norm,
    uint32_t T, uint32_t H, float eps, uint32_t weight_shared, uint32_t gamma_fp32, uint32_t maxAiv);
}

namespace vllm_ascend {

at::Tensor hc_aic_wup_bf16(const at::Tensor& act, const at::Tensor& w_up_zn) {
    TORCH_CHECK(act.dtype() == at::kBFloat16 && w_up_zn.dtype() == at::kBFloat16, "hc_aic_wup_bf16: bf16 required");
    TORCH_CHECK(act.dim() == 2 && w_up_zn.dim() == 2 && act.size(1) == w_up_zn.size(1), "hc_aic_wup_bf16: shape mismatch");
    uint32_t T = static_cast<uint32_t>(act.size(0));
    uint32_t R = static_cast<uint32_t>(act.size(1));
    uint32_t D = static_cast<uint32_t>(w_up_zn.size(0));
    at::Tensor out = at::empty({static_cast<int64_t>(T), static_cast<int64_t>(D)}, act.options());
    void* p_act = act.data_ptr();
    void* p_w = w_up_zn.data_ptr();
    void* p_out = out.data_ptr();
    uint32_t aicNum = get_device_aic_core_num(24);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aic_wup_bf16");
    cmd.SetCustomHandler([p_act, p_w, p_out, T, D, R, aicNum, stream]() -> int {
        launch_hc_aic_wup_bf16(stream, p_act, p_w, p_out, T, D, R, aicNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor hc_aic_wup_bf16_meta(const at::Tensor& act, const at::Tensor& w_up_zn) {
    return at::empty({act.size(0), w_up_zn.size(0)}, act.options());
}

std::tuple<at::Tensor, at::Tensor> hc_aic_wdown_silu_inject_bf16(
    const at::Tensor& norm,
    const at::Tensor& w_down_zn,
    int64_t lowrank,
    bool use_combine)
{
    TORCH_CHECK(norm.dtype() == at::kBFloat16 && w_down_zn.dtype() == at::kBFloat16, "hc_aic_wdown: bf16 required");
    TORCH_CHECK(norm.dim() == 2 && w_down_zn.dim() == 2 && norm.size(1) == w_down_zn.size(1), "hc_aic_wdown: shape mismatch");
    uint32_t T = static_cast<uint32_t>(norm.size(0));
    uint32_t D = static_cast<uint32_t>(norm.size(1));
    uint32_t R_in = static_cast<uint32_t>(w_down_zn.size(0));
    uint32_t R = static_cast<uint32_t>(lowrank);
    uint32_t uc = use_combine ? 1u : 0u;
    at::Tensor ws_down = at::empty({4, static_cast<int64_t>(T), static_cast<int64_t>(R_in)}, norm.options().dtype(at::kFloat));
    at::Tensor act = at::empty({static_cast<int64_t>(T), static_cast<int64_t>(R)}, norm.options());
    at::Tensor inj = at::empty({static_cast<int64_t>(T), 4}, norm.options());
    void* p_norm = norm.data_ptr();
    void* p_w = w_down_zn.data_ptr();
    void* p_ws = ws_down.data_ptr();
    void* p_act = act.data_ptr();
    void* p_inj = inj.data_ptr();
    uint32_t aicNum = get_device_aic_core_num(24);
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aic_wdown_silu_inject_bf16");
    cmd.SetCustomHandler([p_norm, p_w, p_ws, p_act, p_inj, T, D, R, R_in, uc, aicNum, aivNum, stream]() -> int {
        launch_hc_aic_wdown_ksplit(stream, p_norm, p_w, p_ws, T, D, R_in, aicNum);
        launch_hc_aiv_silu_inject_ksplit(stream, p_ws, p_act, p_inj, T, R, R_in, uc, aivNum);
        return 0;
    });
    cmd.Run();
    return std::make_tuple(act, inj);
}

std::tuple<at::Tensor, at::Tensor> hc_aic_wdown_silu_inject_bf16_meta(
    const at::Tensor& norm,
    const at::Tensor& w_down_zn,
    int64_t lowrank,
    bool use_combine)
{
    return std::make_tuple(
        at::empty({norm.size(0), lowrank}, norm.options()),
        at::empty({norm.size(0), 4}, norm.options()));
}

at::Tensor hc_aiv_gate_mix_bf16(const at::Tensor& x, const at::Tensor& gate) {
    TORCH_CHECK(x.dtype() == at::kBFloat16 && gate.dtype() == at::kBFloat16, "hc_aiv_gate_mix_bf16: bf16 required");
    TORCH_CHECK(x.dim() == 2 && gate.sizes() == x.sizes(), "hc_aiv_gate_mix_bf16: shape mismatch");
    uint32_t T = static_cast<uint32_t>(x.size(0));
    uint32_t D = static_cast<uint32_t>(x.size(1));
    TORCH_CHECK(D % 64 == 0, "hc_aiv_gate_mix_bf16: D must be multiple of 64");
    uint32_t H = D / 4;
    at::Tensor out = at::empty({static_cast<int64_t>(T), static_cast<int64_t>(H)}, x.options());
    void* p_x = x.data_ptr();
    void* p_g = gate.data_ptr();
    void* p_o = out.data_ptr();
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aiv_gate_mix_bf16");
    cmd.SetCustomHandler([p_x, p_g, p_o, T, H, aivNum, stream]() -> int {
        launch_hc_aiv_gate_mix_bf16(stream, p_x, p_g, p_o, T, H, aivNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor hc_aiv_gate_mix_bf16_meta(const at::Tensor& x, const at::Tensor& gate) {
    return at::empty({x.size(0), x.size(1) / 4}, x.options());
}

at::Tensor hc_aiv_combine_final_bf16(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection)
{
    TORCH_CHECK(residual.dtype() == at::kBFloat16 && block_output.dtype() == at::kBFloat16 &&
                injection.dtype() == at::kBFloat16,
                "hc_aiv_combine_final_bf16: bf16 inputs required");
    uint32_t T = static_cast<uint32_t>(residual.size(0));
    uint32_t D = static_cast<uint32_t>(residual.size(1));
    TORCH_CHECK(D % 64 == 0, "hc_aiv_combine_final_bf16: D must be multiple of 64");
    uint32_t H = D / 4;
    TORCH_CHECK(block_output.size(0) == T && block_output.size(1) == H, "hc_aiv_combine_final_bf16: blk shape");
    TORCH_CHECK(injection.size(0) == T && injection.size(1) == 4, "hc_aiv_combine_final_bf16: inj shape");
    at::Tensor out = at::empty_like(residual);
    void* p_r = residual.data_ptr();
    void* p_b = block_output.data_ptr();
    void* p_i = injection.data_ptr();
    void* p_o = out.data_ptr();
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aiv_combine_final_bf16");
    cmd.SetCustomHandler([p_r, p_b, p_i, p_o, T, H, aivNum, stream]() -> int {
        launch_hc_aiv_combine_final_bf16(stream, p_r, p_b, p_i, p_o, T, H, aivNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor hc_aiv_combine_final_bf16_meta(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection)
{
    return at::empty_like(residual);
}

std::tuple<at::Tensor, at::Tensor> hc_aiv_combine_final_norm_bf16(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    const at::Tensor& gamma,
    double eps)
{
    TORCH_CHECK(residual.dtype() == at::kBFloat16 && block_output.dtype() == at::kBFloat16 &&
                injection.dtype() == at::kBFloat16 &&
                (gamma.dtype() == at::kBFloat16 || gamma.dtype() == at::kFloat),
                "hc_aiv_combine_final_norm_bf16: bf16 inputs and bf16/fp32 gamma required");
    uint32_t T = static_cast<uint32_t>(residual.size(0));
    uint32_t D = static_cast<uint32_t>(residual.size(1));
    uint32_t H = D / 4;
    TORCH_CHECK(D == 4 * H && H % 16 == 0 && H <= 4096, "hc_aiv_combine_final_norm_bf16: unsupported H");
    TORCH_CHECK(block_output.size(0) == T && block_output.size(1) == H, "hc_aiv_combine_final_norm_bf16: blk shape");
    TORCH_CHECK(injection.size(0) == T && injection.size(1) == 4, "hc_aiv_combine_final_norm_bf16: inj shape");
    uint32_t weight_shared = (gamma.numel() == H) ? 1u : 0u;
    uint32_t gamma_fp32 = (gamma.dtype() == at::kFloat) ? 1u : 0u;
    TORCH_CHECK(weight_shared == 1u || gamma.numel() == D, "hc_aiv_combine_final_norm_bf16: gamma shape");

    at::Tensor comb = at::empty_like(residual);
    at::Tensor norm = at::empty_like(residual);
    void* p_r = residual.data_ptr();
    void* p_b = block_output.data_ptr();
    void* p_i = injection.data_ptr();
    void* p_g = gamma.data_ptr();
    void* p_c = comb.data_ptr();
    void* p_n = norm.data_ptr();
    float eps_f = static_cast<float>(eps);
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hc_aiv_combine_final_norm_bf16");
    cmd.SetCustomHandler([p_r, p_b, p_i, p_g, p_c, p_n, T, H, eps_f, weight_shared, gamma_fp32, aivNum, stream]() -> int {
        launch_hc_aiv_combine_final_norm_bf16(
            stream, p_r, p_b, p_i, p_g, p_c, p_n, T, H, eps_f, weight_shared, gamma_fp32, aivNum);
        return 0;
    });
    cmd.Run();
    return std::make_tuple(comb, norm);
}

std::tuple<at::Tensor, at::Tensor> hc_aiv_combine_final_norm_bf16_meta(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    const at::Tensor& gamma,
    double eps)
{
    return std::make_tuple(at::empty_like(residual), at::empty_like(residual));
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("hc_aic_wup_bf16(Tensor act, Tensor w_up_zn) -> Tensor");
    ops.impl("hc_aic_wup_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aic_wup_bf16);

    ops.def("hc_aic_wdown_silu_inject_bf16(Tensor norm, Tensor w_down_zn, int lowrank, bool use_combine) -> (Tensor, Tensor)");
    ops.impl("hc_aic_wdown_silu_inject_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aic_wdown_silu_inject_bf16);

    ops.def("hc_aiv_gate_mix_bf16(Tensor x, Tensor gate) -> Tensor");
    ops.impl("hc_aiv_gate_mix_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aiv_gate_mix_bf16);

    ops.def("hc_aiv_combine_final_bf16(Tensor residual, Tensor block_output, Tensor injection) -> Tensor");
    ops.impl("hc_aiv_combine_final_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aiv_combine_final_bf16);

    ops.def("hc_aiv_combine_final_norm_bf16(Tensor residual, Tensor block_output, Tensor injection, Tensor gamma, float eps) -> (Tensor, Tensor)");
    ops.impl("hc_aiv_combine_final_norm_bf16", torch::kPrivateUse1, &vllm_ascend::hc_aiv_combine_final_norm_bf16);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("hc_aic_wup_bf16", &vllm_ascend::hc_aic_wup_bf16_meta);
    ops.impl("hc_aic_wdown_silu_inject_bf16", &vllm_ascend::hc_aic_wdown_silu_inject_bf16_meta);
    ops.impl("hc_aiv_gate_mix_bf16", &vllm_ascend::hc_aiv_gate_mix_bf16_meta);
    ops.impl("hc_aiv_combine_final_bf16", &vllm_ascend::hc_aiv_combine_final_bf16_meta);
    ops.impl("hc_aiv_combine_final_norm_bf16", &vllm_ascend::hc_aiv_combine_final_norm_bf16_meta);
}

#endif  // VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
