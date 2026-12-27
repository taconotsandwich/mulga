#pragma once
#include "rtm/math.h"
#include "rtm/matrix3x3f.h"
#include "rtm/matrix3x4f.h"
#include "rtm/matrix3x4f.h"
#include "rtm/quatf.h"
#include "rtm/scalarf.h"
#include "rtm/vector4f.h"
#include "rtm/version.h"
#include "rtm/impl/compiler_utils.h"
#include "rtm/impl/vqv_common.h"
#include "rtm/impl/mg_bridge.h"
#include <limits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqvf RTM_SIMD_CALL vqv_cast(vqvd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_cast_from_d(mg_shim::mg_cast<MgVqvd>(input)));
}
inline vqvf RTM_SIMD_CALL vqv_from_matrix(matrix3x3f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_from_mat3x3(mg_shim::mg_cast<MgMat3x3f>(input)));
}
inline vqvf RTM_SIMD_CALL vqv_from_matrix(matrix3x4f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_from_mat3x4(mg_shim::mg_cast<MgMat3x4f>(input)));
}
inline vqvf RTM_SIMD_CALL vqv_mul(vqvf_arg0 lhs, vqvf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_mul(mg_shim::mg_cast<MgVqvf>(lhs), mg_shim::mg_cast<MgVqvf>(rhs)));
}
inline vqvf RTM_SIMD_CALL vqv_mul_no_scale(vqvf_arg0 lhs, vqvf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_mul_no_scale(mg_shim::mg_cast<MgVqvf>(lhs), mg_shim::mg_cast<MgVqvf>(rhs)));
}
inline vector4f RTM_SIMD_CALL vqv_mul_point3(vector4f_arg0 point, vqvf_arg1 vqv) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqvf_mul_point3(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqvf>(vqv)));
}
inline vector4f RTM_SIMD_CALL vqv_mul_point3_no_scale(vector4f_arg0 point, vqvf_arg1 vqv) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqvf_mul_point3_no_scale(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqvf>(vqv)));
}
inline vector4f RTM_SIMD_CALL vqv_inverse_mul_point3(vector4f_arg0 point, vqvf_arg1 vqv) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqvf_inverse_mul_point3(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqvf>(vqv)));
}
inline vector4f RTM_SIMD_CALL vqv_inverse_mul_point3(vector4f_arg0 point, vqvf_arg1 vqv, vector4f_arg4 fb, float threshold = (std::numeric_limits<float>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqvf_inverse_mul_point3_fallback(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqvf>(vqv), mg_shim::mg_cast<MgVec4f>(fb), threshold));
}
inline vqvf RTM_SIMD_CALL vqv_mul_inverse(vqvf_arg0 lhs, vqvf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_mul_inverse(mg_shim::mg_cast<MgVqvf>(lhs), mg_shim::mg_cast<MgVqvf>(rhs)));
}
inline vqvf RTM_SIMD_CALL vqv_mul_inverse(vqvf_arg0 lhs, vqvf_arg1 rhs, vector4f_arg6 fb, float threshold = (std::numeric_limits<float>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_mul_inverse_fallback(mg_shim::mg_cast<MgVqvf>(lhs), mg_shim::mg_cast<MgVqvf>(rhs), mg_shim::mg_cast<MgVec4f>(fb), threshold));
}
inline vqvf RTM_SIMD_CALL vqv_inverse_mul(vqvf_arg0 lhs, vqvf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_inverse_mul(mg_shim::mg_cast<MgVqvf>(lhs), mg_shim::mg_cast<MgVqvf>(rhs)));
}
inline vqvf RTM_SIMD_CALL vqv_inverse_mul(vqvf_arg0 lhs, vqvf_arg1 rhs, vector4f_arg6 fb, float threshold = (std::numeric_limits<float>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_inverse_mul_fallback(mg_shim::mg_cast<MgVqvf>(lhs), mg_shim::mg_cast<MgVqvf>(rhs), mg_shim::mg_cast<MgVec4f>(fb), threshold));
}
inline vqvf RTM_SIMD_CALL vqv_inverse(vqvf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_inverse(mg_shim::mg_cast<MgVqvf>(input)));
}
inline vqvf RTM_SIMD_CALL vqv_inverse(vqvf_arg0 input, vector4f_arg3 fb, float threshold = (std::numeric_limits<float>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_inverse_fallback(mg_shim::mg_cast<MgVqvf>(input), mg_shim::mg_cast<MgVec4f>(fb), threshold));
}
inline vqvf RTM_SIMD_CALL vqv_inverse_no_scale(vqvf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_inverse_no_scale(mg_shim::mg_cast<MgVqvf>(input)));
}
inline vqvf RTM_SIMD_CALL vqv_normalize(vqvf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_normalize(mg_shim::mg_cast<MgVqvf>(input)));
}
inline vqvf RTM_SIMD_CALL vqv_lerp(vqvf_arg0 start, vqvf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_lerp(mg_shim::mg_cast<MgVqvf>(start), mg_shim::mg_cast<MgVqvf>(end), alpha));
}
inline vqvf RTM_SIMD_CALL vqv_lerp_no_scale(vqvf_arg0 start, vqvf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_lerp_no_scale(mg_shim::mg_cast<MgVqvf>(start), mg_shim::mg_cast<MgVqvf>(end), alpha));
}
inline vqvf RTM_SIMD_CALL vqv_slerp(vqvf_arg0 start, vqvf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_slerp(mg_shim::mg_cast<MgVqvf>(start), mg_shim::mg_cast<MgVqvf>(end), alpha));
}
inline vqvf RTM_SIMD_CALL vqv_slerp_no_scale(vqvf_arg0 start, vqvf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqvf>(mg_vqvf_slerp_no_scale(mg_shim::mg_cast<MgVqvf>(start), mg_shim::mg_cast<MgVqvf>(end), alpha));
}
inline bool RTM_SIMD_CALL vqv_is_finite(vqvf_arg0 input) RTM_NO_EXCEPT {
    return mg_vqvf_is_finite(mg_shim::mg_cast<MgVqvf>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
