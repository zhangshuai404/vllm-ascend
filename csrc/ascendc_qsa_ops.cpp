#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "ascendc_device_utils.h"

extern "C" {
void launch_qsa_pack_group_indices_aiv(
    void* stream, void* bi, void* qp, void* sl, void* t2r, void* out,
    uint32_t rows, uint32_t num_reqs, uint32_t block_topk, uint32_t compress_ratio, uint32_t out_width,
    uint32_t maxAiv);

void launch_qsa_store_c8_kv_aiv(
    void* stream, void* keys, void* values, void* v_scale, void* slots,
    void* kc, void* vc, void* ks,
    uint32_t num_rows, uint32_t heads, uint32_t dim, uint32_t page_size, uint64_t capacity,
    uint32_t slots_is_int64,
    uint64_t kc_ps, uint64_t kc_ts, uint64_t kc_hs,
    uint64_t vc_ps, uint64_t vc_ts, uint64_t vc_hs,
    uint64_t ks_ps, uint64_t ks_ts, uint64_t ks_hs,
    uint32_t maxAiv);
}

namespace vllm_ascend {

at::Tensor qsa_pack_group_indices_aiv(
    const at::Tensor& block_indices,
    const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths,
    const at::Tensor& token_to_req,
    int64_t compress_ratio,
    const at::Tensor& out)
{
    uint32_t rows = static_cast<uint32_t>(block_indices.size(0));
    uint32_t block_topk = static_cast<uint32_t>(block_indices.size(1));
    uint32_t num_reqs = static_cast<uint32_t>(sequence_lengths.size(0));
    uint32_t cr = static_cast<uint32_t>(compress_ratio);
    uint32_t out_width = static_cast<uint32_t>(out.size(1));
    void* p_bi = block_indices.data_ptr();
    void* p_qp = query_positions.data_ptr();
    void* p_sl = sequence_lengths.data_ptr();
    void* p_tr = token_to_req.data_ptr();
    void* p_out = out.data_ptr();
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("qsa_pack_group_indices_aiv");
    cmd.SetCustomHandler([=]() -> int {
        launch_qsa_pack_group_indices_aiv(
            stream, p_bi, p_qp, p_sl, p_tr, p_out, rows, num_reqs, block_topk, cr, out_width, aivNum);
        return 0;
    });
    cmd.Run();
    return out;
}

at::Tensor qsa_pack_group_indices_aiv_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, const at::Tensor& out)
{
    return out;
}

void qsa_store_c8_kv_aiv(
    const at::Tensor& keys,
    const at::Tensor& values,
    const at::Tensor& v_scale,
    const at::Tensor& slots,
    const at::Tensor& key_codes,
    const at::Tensor& value_codes,
    const at::Tensor& key_scales)
{
    uint32_t num_rows = static_cast<uint32_t>(std::min(slots.size(0), keys.size(0)));
    uint32_t heads = static_cast<uint32_t>(keys.size(1));
    uint32_t dim = static_cast<uint32_t>(keys.size(2));
    uint32_t page_size = static_cast<uint32_t>(key_codes.size(1));
    uint64_t capacity = static_cast<uint64_t>(key_codes.size(0)) * page_size;
    uint32_t slots_is_int64 = (slots.scalar_type() == at::kLong) ? 1u : 0u;
    uint64_t kc_ps = static_cast<uint64_t>(key_codes.stride(0));
    uint64_t kc_ts = static_cast<uint64_t>(key_codes.stride(1));
    uint64_t kc_hs = static_cast<uint64_t>(key_codes.stride(2));
    uint64_t vc_ps = static_cast<uint64_t>(value_codes.stride(0));
    uint64_t vc_ts = static_cast<uint64_t>(value_codes.stride(1));
    uint64_t vc_hs = static_cast<uint64_t>(value_codes.stride(2));
    uint64_t ks_ps = static_cast<uint64_t>(key_scales.stride(0));
    uint64_t ks_ts = static_cast<uint64_t>(key_scales.stride(1));
    uint64_t ks_hs = static_cast<uint64_t>(key_scales.stride(2));
    void* p_k = keys.data_ptr();
    void* p_v = values.data_ptr();
    void* p_vs = v_scale.data_ptr();
    void* p_sl = slots.data_ptr();
    void* p_kc = key_codes.data_ptr();
    void* p_vc = value_codes.data_ptr();
    void* p_ks = key_scales.data_ptr();
    uint32_t aivNum = get_device_aiv_core_num(48);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("qsa_store_c8_kv_aiv");
    cmd.SetCustomHandler([=]() -> int {
        launch_qsa_store_c8_kv_aiv(
            stream, p_k, p_v, p_vs, p_sl, p_kc, p_vc, p_ks,
            num_rows, heads, dim, page_size, capacity, slots_is_int64,
            kc_ps, kc_ts, kc_hs, vc_ps, vc_ts, vc_hs, ks_ps, ks_ts, ks_hs, aivNum);
        return 0;
    });
    cmd.Run();
}

void qsa_store_c8_kv_aiv_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&)
{
}

}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("qsa_pack_group_indices_aiv(Tensor block_indices, Tensor query_positions, Tensor sequence_lengths, Tensor token_to_req, int compress_ratio, Tensor(a!) out) -> Tensor(a!)");
    ops.impl("qsa_pack_group_indices_aiv", torch::kPrivateUse1, &vllm_ascend::qsa_pack_group_indices_aiv);

    ops.def("qsa_store_c8_kv_aiv(Tensor keys, Tensor values, Tensor v_scale, Tensor slots, Tensor(a!) key_codes, Tensor(b!) value_codes, Tensor(c!) key_scales) -> ()");
    ops.impl("qsa_store_c8_kv_aiv", torch::kPrivateUse1, &vllm_ascend::qsa_store_c8_kv_aiv);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("qsa_pack_group_indices_aiv", &vllm_ascend::qsa_pack_group_indices_aiv_meta);
    ops.impl("qsa_store_c8_kv_aiv", &vllm_ascend::qsa_store_c8_kv_aiv_meta);
}

#endif  // VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
