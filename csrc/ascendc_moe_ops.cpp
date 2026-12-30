#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "ascendc_device_utils.h"

extern "C" {
void launch_fused_shared_gate_dot_add_bf16(
    void* stream, void* x, void* w_gate, void* shared_out, void* routed_out, void* out,
    uint32_t T, uint32_t H, uint32_t maxCores);
void launch_router_aic_bf16_to_fp32(
    void* stream, void* x, void* w_zn, void* out,
    uint32_t T, uint32_t H, uint32_t E, uint32_t numAic);
}

namespace vllm_ascend {

at::Tensor fused_shared_gate_dot_add(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const at::Tensor& shared_out,
    const at::Tensor& routed_out)
{
    TORCH_CHECK(x.dtype() == at::kBFloat16 && shared_out.dtype() == at::kBFloat16 &&
                routed_out.dtype() == at::kBFloat16 && w_gate.dtype() == at::kBFloat16,
                "fused_shared_gate_dot_add: all inputs must be bf16");
    TORCH_CHECK(x.dim() == 2 && shared_out.sizes() == x.sizes() && routed_out.sizes() == x.sizes(),
                "fused_shared_gate_dot_add: shape mismatch");
    uint32_t T = static_cast<uint32_t>(x.size(0));
    uint32_t H = static_cast<uint32_t>(x.size(1));
    TORCH_CHECK(H % 64 == 0 && H <= 4096, "fused_shared_gate_dot_add: H must be multiple of 64 and <= 4096");
    at::Tensor out = at::empty_like(routed_out);
    void* p_x = x.data_ptr();
    void* p_w = w_gate.data_ptr();
    void* p_s = shared_out.data_ptr();
    void* p_r = routed_out.data_ptr();
    void* p_o = out.data_ptr();
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("fused_shared_gate_dot_add");
    cmd.SetCustomHandler([p_x, p_w, p_s, p_r, p_o, T, H, aivNum, stream]() -> int {
        launch_fused_shared_gate_dot_add_bf16(stream, p_x, p_w, p_s, p_r, p_o, T, H, aivNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor fused_shared_gate_dot_add_meta(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const at::Tensor& shared_out,
    const at::Tensor& routed_out)
{
    return at::empty_like(routed_out);
}

at::Tensor router_aic_bf16_to_fp32(const at::Tensor& x, const at::Tensor& w_zn) {
    TORCH_CHECK(x.dtype() == at::kBFloat16 && w_zn.dtype() == at::kBFloat16, "router_aic_bf16_to_fp32: bf16 required");
    TORCH_CHECK(x.dim() == 2 && w_zn.dim() == 2 && x.size(1) == w_zn.size(1), "router_aic_bf16_to_fp32: shape mismatch");
    uint32_t T = static_cast<uint32_t>(x.size(0));
    uint32_t H = static_cast<uint32_t>(x.size(1));
    uint32_t E = static_cast<uint32_t>(w_zn.size(0));
    at::Tensor out = at::empty({static_cast<int64_t>(T), static_cast<int64_t>(E)}, x.options().dtype(at::kFloat));
    void* p_x = x.data_ptr();
    void* p_w = w_zn.data_ptr();
    void* p_o = out.data_ptr();
    uint32_t aicNum = get_device_aic_core_num(24);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("router_aic_bf16_to_fp32");
    cmd.SetCustomHandler([p_x, p_w, p_o, T, H, E, aicNum, stream]() -> int {
        launch_router_aic_bf16_to_fp32(stream, p_x, p_w, p_o, T, H, E, aicNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor router_aic_bf16_to_fp32_meta(const at::Tensor& x, const at::Tensor& w_zn) {
    return at::empty({x.size(0), w_zn.size(0)}, x.options().dtype(at::kFloat));
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("fused_shared_gate_dot_add(Tensor x, Tensor w_gate, Tensor shared_out, Tensor routed_out) -> Tensor");
    ops.impl("fused_shared_gate_dot_add", torch::kPrivateUse1, &vllm_ascend::fused_shared_gate_dot_add);

    ops.def("router_aic_bf16_to_fp32(Tensor x, Tensor w_zn) -> Tensor");
    ops.impl("router_aic_bf16_to_fp32", torch::kPrivateUse1, &vllm_ascend::router_aic_bf16_to_fp32);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("fused_shared_gate_dot_add", &vllm_ascend::fused_shared_gate_dot_add_meta);
    ops.impl("router_aic_bf16_to_fp32", &vllm_ascend::router_aic_bf16_to_fp32_meta);
}

#endif  // VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
