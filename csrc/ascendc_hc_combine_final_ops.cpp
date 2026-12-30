#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "ascendc_device_utils.h"

extern "C" {
void launch_hc_aiv_combine_final_bf16(
    void* stream, void* res, void* blk, void* inj, void* out,
    uint32_t T, uint32_t H, uint32_t maxAiv);
}

namespace vllm_ascend {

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

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("hc_aiv_combine_final_bf16(Tensor residual, Tensor block_output, Tensor injection) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("hc_aiv_combine_final_bf16", &vllm_ascend::hc_aiv_combine_final_bf16);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("hc_aiv_combine_final_bf16", &vllm_ascend::hc_aiv_combine_final_bf16_meta);
}
#endif
