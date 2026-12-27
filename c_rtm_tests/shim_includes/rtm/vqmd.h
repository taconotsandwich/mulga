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
#include "rtm/impl/vqm_common.h"
#include "rtm/impl/mg_bridge.h"
#include <limits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqmd RTM_SIMD_CALL vqm_cast(const vqmf& input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_cast_from_f(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_set(quatd_arg0 rot, vector4d_arg1 trans, matrix3x3d_arg0 scale_shear) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_set_mat3x3(mg_shim::mg_cast<MgQuatd>(rot), mg_shim::mg_cast<MgVec4d>(trans), mg_shim::mg_cast<MgMat3x3d>(scale_shear)));
}
inline vqmd RTM_SIMD_CALL vqm_set(quatd_arg0 rot, vector4d_arg1 trans, vector4d_arg2 scale) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_set_scale(mg_shim::mg_cast<MgQuatd>(rot), mg_shim::mg_cast<MgVec4d>(trans), mg_shim::mg_cast<MgVec4d>(scale)));
}
inline matrix3x3d RTM_SIMD_CALL vqm_get_scale_shear(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x3d>(mg_vqmd_get_scale_shear(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_from_matrix(matrix3x3d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_from_mat3x3(mg_shim::mg_cast<MgMat3x3d>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_from_matrix(matrix3x4d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_from_mat3x4(mg_shim::mg_cast<MgMat3x4d>(input)));
}
inline quatd RTM_SIMD_CALL vqm_get_rotation(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<quatd>(mg_vqmd_get_rotation(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_set_rotation(vqmd_arg0 input, quatd_arg1 rot) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_set_rotation(mg_shim::mg_cast<MgVqmd>(input), mg_shim::mg_cast<MgQuatd>(rot)));
}
inline vector4d RTM_SIMD_CALL vqm_get_translation(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqmd_get_translation(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_set_translation(vqmd_arg0 input, vector4d_arg1 trans) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_set_translation(mg_shim::mg_cast<MgVqmd>(input), mg_shim::mg_cast<MgVec4d>(trans)));
}
inline vector4d RTM_SIMD_CALL vqm_get_scale(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqmd_get_scale(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_set_scale(vqmd_arg0 input, vector4d_arg1 scale) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_with_scale(mg_shim::mg_cast<MgVqmd>(input), mg_shim::mg_cast<MgVec4d>(scale)));
}
inline vqmd RTM_SIMD_CALL vqm_set_scale_shear(vqmd_arg0 input, matrix3x3d_arg1 scale_shear) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_with_scale_shear(mg_shim::mg_cast<MgVqmd>(input), mg_shim::mg_cast<MgMat3x3d>(scale_shear)));
}
inline vqmd RTM_SIMD_CALL vqm_add(vqmd_arg0 lhs, vqmd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_add(mg_shim::mg_cast<MgVqmd>(lhs), mg_shim::mg_cast<MgVqmd>(rhs)));
}
inline vqmd RTM_SIMD_CALL vqm_mul(vqmd_arg0 lhs, vqmd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_mul(mg_shim::mg_cast<MgVqmd>(lhs), mg_shim::mg_cast<MgVqmd>(rhs)));
}
inline vqmd RTM_SIMD_CALL vqm_mul(vqmd_arg0 vqm, double scalar) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_mul_scalar(mg_shim::mg_cast<MgVqmd>(vqm), scalar));
}
inline vector4d RTM_SIMD_CALL vqm_mul_point3(vector4d_arg0 point, vqmd_arg1 vqm) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqmd_mul_point3(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqmd>(vqm)));
}
inline vector4d RTM_SIMD_CALL vqm_mul_vector3(vector4d_arg0 vec3, vqmd_arg1 vqm) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqmd_mul_vector3(mg_shim::mg_cast<MgVec4d>(vec3), mg_shim::mg_cast<MgVqmd>(vqm)));
}
inline vqmd RTM_SIMD_CALL vqm_inverse(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_inverse(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_inverse(vqmd_arg0 input, vector4d_arg1 fb, double threshold = (std::numeric_limits<double>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_inverse_fallback(mg_shim::mg_cast<MgVqmd>(input), mg_shim::mg_cast<MgVec4d>(fb), threshold));
}
inline matrix3x4d RTM_SIMD_CALL matrix_from_vqm(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4d>(mg_vqmd_to_mat3x4(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_normalize(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_normalize(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmd RTM_SIMD_CALL vqm_lerp(vqmd_arg0 start, vqmd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_lerp(mg_shim::mg_cast<MgVqmd>(start), mg_shim::mg_cast<MgVqmd>(end), alpha));
}
inline vqmd RTM_SIMD_CALL vqm_slerp(vqmd_arg0 start, vqmd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmd>(mg_vqmd_slerp(mg_shim::mg_cast<MgVqmd>(start), mg_shim::mg_cast<MgVqmd>(end), alpha));
}
inline bool RTM_SIMD_CALL vqm_is_finite(vqmd_arg0 input) RTM_NO_EXCEPT {
    return mg_vqmd_is_finite(mg_shim::mg_cast<MgVqmd>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
