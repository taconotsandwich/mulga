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
#include "rtm/impl/vqv_common.h"
#include "rtm/impl/mg_bridge.h"
#include <limits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqvd RTM_SIMD_CALL vqv_cast(vqvf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_cast_from_f(mg_shim::mg_cast<MgVqvf>(input)));
}
inline vqvd RTM_SIMD_CALL vqv_from_matrix(matrix3x3d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_from_mat3x3(mg_shim::mg_cast<MgMat3x3d>(input)));
}
inline vqvd RTM_SIMD_CALL vqv_from_matrix(matrix3x4d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_from_mat3x4(mg_shim::mg_cast<MgMat3x4d>(input)));
}
inline vqvd RTM_SIMD_CALL vqv_mul(vqvd_arg0 lhs, vqvd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_mul(mg_shim::mg_cast<MgVqvd>(lhs), mg_shim::mg_cast<MgVqvd>(rhs)));
}
inline vqvd RTM_SIMD_CALL vqv_mul_no_scale(vqvd_arg0 lhs, vqvd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_mul_no_scale(mg_shim::mg_cast<MgVqvd>(lhs), mg_shim::mg_cast<MgVqvd>(rhs)));
}
inline vector4d RTM_SIMD_CALL vqv_mul_point3(vector4d_arg0 point, vqvd_arg1 vqv) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqvd_mul_point3(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqvd>(vqv)));
}
inline vector4d RTM_SIMD_CALL vqv_mul_point3_no_scale(vector4d_arg0 point, vqvd_arg1 vqv) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqvd_mul_point3_no_scale(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqvd>(vqv)));
}
inline vector4d RTM_SIMD_CALL vqv_inverse_mul_point3(vector4d_arg0 point, vqvd_arg1 vqv) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqvd_inverse_mul_point3(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqvd>(vqv)));
}
inline vector4d RTM_SIMD_CALL vqv_inverse_mul_point3(vector4d_arg0 point, vqvd_arg1 vqv, vector4d_arg4 fb, double threshold = (std::numeric_limits<double>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqvd_inverse_mul_point3_fallback(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqvd>(vqv), mg_shim::mg_cast<MgVec4d>(fb), threshold));
}
inline vqvd RTM_SIMD_CALL vqv_mul_inverse(vqvd_arg0 lhs, vqvd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_mul_inverse(mg_shim::mg_cast<MgVqvd>(lhs), mg_shim::mg_cast<MgVqvd>(rhs)));
}
inline vqvd RTM_SIMD_CALL vqv_mul_inverse(vqvd_arg0 lhs, vqvd_arg1 rhs, vector4d_arg6 fb, double threshold = (std::numeric_limits<double>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_mul_inverse_fallback(mg_shim::mg_cast<MgVqvd>(lhs), mg_shim::mg_cast<MgVqvd>(rhs), mg_shim::mg_cast<MgVec4d>(fb), threshold));
}
inline vqvd RTM_SIMD_CALL vqv_inverse_mul(vqvd_arg0 lhs, vqvd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_inverse_mul(mg_shim::mg_cast<MgVqvd>(lhs), mg_shim::mg_cast<MgVqvd>(rhs)));
}
inline vqvd RTM_SIMD_CALL vqv_inverse_mul(vqvd_arg0 lhs, vqvd_arg1 rhs, vector4d_arg6 fb, double threshold = (std::numeric_limits<double>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_inverse_mul_fallback(mg_shim::mg_cast<MgVqvd>(lhs), mg_shim::mg_cast<MgVqvd>(rhs), mg_shim::mg_cast<MgVec4d>(fb), threshold));
}
inline vqvd RTM_SIMD_CALL vqv_inverse(vqvd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_inverse(mg_shim::mg_cast<MgVqvd>(input)));
}
inline vqvd RTM_SIMD_CALL vqv_inverse(vqvd_arg0 input, vector4d_arg3 fb, double threshold = (std::numeric_limits<double>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_inverse_fallback(mg_shim::mg_cast<MgVqvd>(input), mg_shim::mg_cast<MgVec4d>(fb), threshold));
}
inline vqvd RTM_SIMD_CALL vqv_inverse_no_scale(vqvd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_inverse_no_scale(mg_shim::mg_cast<MgVqvd>(input)));
}
inline vqvd RTM_SIMD_CALL vqv_normalize(vqvd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_normalize(mg_shim::mg_cast<MgVqvd>(input)));
}
inline vqvd RTM_SIMD_CALL vqv_lerp(vqvd_arg0 start, vqvd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_lerp(mg_shim::mg_cast<MgVqvd>(start), mg_shim::mg_cast<MgVqvd>(end), alpha));
}
inline vqvd RTM_SIMD_CALL vqv_lerp_no_scale(vqvd_arg0 start, vqvd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_lerp_no_scale(mg_shim::mg_cast<MgVqvd>(start), mg_shim::mg_cast<MgVqvd>(end), alpha));
}
inline vqvd RTM_SIMD_CALL vqv_slerp(vqvd_arg0 start, vqvd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_slerp(mg_shim::mg_cast<MgVqvd>(start), mg_shim::mg_cast<MgVqvd>(end), alpha));
}
inline vqvd RTM_SIMD_CALL vqv_slerp_no_scale(vqvd_arg0 start, vqvd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvd>(mg_vqvd_slerp_no_scale(mg_shim::mg_cast<MgVqvd>(start), mg_shim::mg_cast<MgVqvd>(end), alpha));
}
inline bool RTM_SIMD_CALL vqv_is_finite(vqvd_arg0 input) RTM_NO_EXCEPT {
    return mg_vqvd_is_finite(mg_shim::mg_cast<MgVqvd>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
