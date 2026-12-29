#pragma once

#include <acl/acl.h>
#include <cstdint>

namespace vllm_ascend {

inline uint32_t get_device_aic_core_num(uint32_t fallback = 24) {
    static thread_local int32_t cached_dev = -1;
    static thread_local uint32_t cached_val = 0;
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS) {
        return fallback;
    }
    if (dev_id == cached_dev && cached_val > 0) {
        return cached_val;
    }
    int64_t val = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev_id), ACL_DEV_ATTR_CUBE_CORE_NUM, &val) == ACL_SUCCESS &&
        val > 0) {
        cached_dev = dev_id;
        cached_val = static_cast<uint32_t>(val);
        return cached_val;
    }
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev_id), ACL_DEV_ATTR_AICORE_CORE_NUM, &val) == ACL_SUCCESS &&
        val > 0) {
        cached_dev = dev_id;
        cached_val = static_cast<uint32_t>(val);
        return cached_val;
    }
    return fallback;
}

inline uint32_t get_device_aiv_core_num(uint32_t fallback = 48) {
    static thread_local int32_t cached_dev = -1;
    static thread_local uint32_t cached_val = 0;
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS) {
        return fallback;
    }
    if (dev_id == cached_dev && cached_val > 0) {
        return cached_val;
    }
    int64_t val = 0;
    if (aclrtGetDeviceInfo(static_cast<uint32_t>(dev_id), ACL_DEV_ATTR_VECTOR_CORE_NUM, &val) == ACL_SUCCESS &&
        val > 0) {
        cached_dev = dev_id;
        cached_val = static_cast<uint32_t>(val);
        return cached_val;
    }
    return get_device_aic_core_num(fallback / 2) * 2;
}

}  // namespace vllm_ascend
