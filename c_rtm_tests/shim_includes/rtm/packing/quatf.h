#pragma once
#include "rtm/math.h"
#include "rtm/quatf.h"
#include "rtm/vector4f.h"
#include "rtm/version.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline quatf RTM_SIMD_CALL quat_ensure_positive_w(quatf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<quatf>(mg_quatf_ensure_positive_w(mg_shim::mg_cast<MgQuatf>(input)));
}
inline quatf RTM_SIMD_CALL quat_from_positive_w(vector4f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<quatf>(mg_quatf_from_positive_w(mg_shim::mg_cast<MgVec4f>(input)));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
