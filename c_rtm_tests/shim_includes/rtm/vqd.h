#pragma once
#include "rtm/math.h"
#include "rtm/matrix3x3d.h"
#include "rtm/matrix3x4d.h"
#include "rtm/matrix3x4d.h"
#include "rtm/quatd.h"
#include "rtm/scalard.h"
#include "rtm/vector4d.h"
#include "rtm/version.h"
#include "rtm/impl/compiler_utils.h"
#include "rtm/impl/vq_common.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqd RTM_SIMD_CALL vq_cast(vqf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_cast_from_f(mg_shim::mg_cast<MgVqf>(input)));
}
inline vqd RTM_SIMD_CALL vq_from_matrix(matrix3x3d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_from_mat3x3(mg_shim::mg_cast<MgMat3x3d>(input)));
}
inline vqd RTM_SIMD_CALL vq_from_matrix(matrix3x4d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_from_mat3x4(mg_shim::mg_cast<MgMat3x4d>(input)));
}
inline vqd RTM_SIMD_CALL vq_mul(vqd_arg0 lhs, vqd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_mul(mg_shim::mg_cast<MgVqd>(lhs), mg_shim::mg_cast<MgVqd>(rhs)));
}
inline vector4d RTM_SIMD_CALL vq_mul_point3(vector4d_arg0 point, vqd_arg1 vq) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqd_mul_point3(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqd>(vq)));
}
inline vqd RTM_SIMD_CALL vq_inverse(vqd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_inverse(mg_shim::mg_cast<MgVqd>(input)));
}
inline vqd RTM_SIMD_CALL vq_normalize(vqd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_normalize(mg_shim::mg_cast<MgVqd>(input)));
}
inline vqd RTM_SIMD_CALL vq_lerp(vqd_arg0 start, vqd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_lerp(mg_shim::mg_cast<MgVqd>(start), mg_shim::mg_cast<MgVqd>(end), alpha));
}
inline vqd RTM_SIMD_CALL vq_slerp(vqd_arg0 start, vqd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqd>(mg_vqd_slerp(mg_shim::mg_cast<MgVqd>(start), mg_shim::mg_cast<MgVqd>(end), alpha));
}
inline bool RTM_SIMD_CALL vq_is_finite(vqd_arg0 input) RTM_NO_EXCEPT {
    return mg_vqd_is_finite(mg_shim::mg_cast<MgVqd>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
