#pragma once
#include "rtm/math.h"
#include "rtm/quatd.h"
#include "rtm/vector4d.h"
#include "rtm/version.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline quatd RTM_SIMD_CALL quat_ensure_positive_w(quatd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<quatd>(mg_quatd_ensure_positive_w(mg_shim::mg_cast<MgQuatd>(input)));
}
inline quatd RTM_SIMD_CALL quat_from_positive_w(vector4d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<quatd>(mg_quatd_from_positive_w(mg_shim::mg_cast<MgVec4d>(input)));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
