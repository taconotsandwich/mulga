#pragma once
#include "rtm/math.h"
#include "rtm/types.h"
#include "rtm/version.h"
#include "rtm/impl/compiler_utils.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
namespace rtm_impl {
inline bool vqm_has_identity_scale_shear(const vqmf& input) RTM_NO_EXCEPT {
    return mg_vqmf_has_identity_scale_shear(mg_shim::mg_cast<MgVqmf>(input));
}
inline bool vqm_has_identity_scale_shear(const vqmd& input) RTM_NO_EXCEPT {
    return mg_vqmd_has_identity_scale_shear(mg_shim::mg_cast<MgVqmd>(input));
}
struct vqm_identity_impl {
    inline RTM_SIMD_CALL operator vqmd() const RTM_NO_EXCEPT {
        return mg_shim::mg_cast<vqmd>(mg_vqmd_identity());
    }
    inline RTM_SIMD_CALL operator vqmf() const RTM_NO_EXCEPT {
        return mg_shim::mg_cast<vqmf>(mg_vqmf_identity());
    }
};
} // namespace rtm_impl
inline constexpr rtm_impl::vqm_identity_impl RTM_SIMD_CALL vqm_identity() RTM_NO_EXCEPT {
    return rtm_impl::vqm_identity_impl();
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
