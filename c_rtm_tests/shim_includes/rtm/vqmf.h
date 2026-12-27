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
#include "rtm/impl/vqm_common.h"
#include "rtm/impl/mg_bridge.h"
#include <limits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqmf RTM_SIMD_CALL vqm_cast(const vqmd& input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_cast_from_d(mg_shim::mg_cast<MgVqmd>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_set(quatf_arg0 rot, vector4f_arg1 trans, matrix3x3f_arg0 scale_shear) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_set_mat3x3(mg_shim::mg_cast<MgQuatf>(rot), mg_shim::mg_cast<MgVec4f>(trans), mg_shim::mg_cast<MgMat3x3f>(scale_shear)));
}
inline vqmf RTM_SIMD_CALL vqm_set(quatf_arg0 rot, vector4f_arg1 trans, vector4f_arg2 scale) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_set_scale(mg_shim::mg_cast<MgQuatf>(rot), mg_shim::mg_cast<MgVec4f>(trans), mg_shim::mg_cast<MgVec4f>(scale)));
}
inline matrix3x3f RTM_SIMD_CALL vqm_get_scale_shear(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x3f>(mg_vqmf_get_scale_shear(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_from_matrix(matrix3x3f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_from_mat3x3(mg_shim::mg_cast<MgMat3x3f>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_from_matrix(matrix3x4f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_from_mat3x4(mg_shim::mg_cast<MgMat3x4f>(input)));
}
inline quatf RTM_SIMD_CALL vqm_get_rotation(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<quatf>(mg_vqmf_get_rotation(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_set_rotation(vqmf_arg0 input, quatf_arg1 rot) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_set_rotation(mg_shim::mg_cast<MgVqmf>(input), mg_shim::mg_cast<MgQuatf>(rot)));
}
inline vector4f RTM_SIMD_CALL vqm_get_translation(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqmf_get_translation(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_set_translation(vqmf_arg0 input, vector4f_arg1 trans) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_set_translation(mg_shim::mg_cast<MgVqmf>(input), mg_shim::mg_cast<MgVec4f>(trans)));
}
inline vector4f RTM_SIMD_CALL vqm_get_scale(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqmf_get_scale(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_set_scale(vqmf_arg0 input, vector4f_arg1 scale) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_with_scale(mg_shim::mg_cast<MgVqmf>(input), mg_shim::mg_cast<MgVec4f>(scale)));
}
inline vqmf RTM_SIMD_CALL vqm_set_scale_shear(vqmf_arg0 input, matrix3x3f_arg1 scale_shear) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_with_scale_shear(mg_shim::mg_cast<MgVqmf>(input), mg_shim::mg_cast<MgMat3x3f>(scale_shear)));
}
inline vqmf RTM_SIMD_CALL vqm_add(vqmf_arg0 lhs, vqmf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_add(mg_shim::mg_cast<MgVqmf>(lhs), mg_shim::mg_cast<MgVqmf>(rhs)));
}
inline vqmf RTM_SIMD_CALL vqm_mul(vqmf_arg0 lhs, vqmf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_mul(mg_shim::mg_cast<MgVqmf>(lhs), mg_shim::mg_cast<MgVqmf>(rhs)));
}
inline vqmf RTM_SIMD_CALL vqm_mul(vqmf_arg0 vqm, float scalar) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_mul_scalar(mg_shim::mg_cast<MgVqmf>(vqm), scalar));
}
inline vector4f RTM_SIMD_CALL vqm_mul_point3(vector4f_arg0 point, vqmf_arg1 vqm) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqmf_mul_point3(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqmf>(vqm)));
}
inline vector4f RTM_SIMD_CALL vqm_mul_vector3(vector4f_arg0 vec3, vqmf_arg1 vqm) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqmf_mul_vector3(mg_shim::mg_cast<MgVec4f>(vec3), mg_shim::mg_cast<MgVqmf>(vqm)));
}
inline vqmf RTM_SIMD_CALL vqm_inverse(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_inverse(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_inverse(vqmf_arg0 input, vector4f_arg1 fb, float threshold = (std::numeric_limits<float>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_inverse_fallback(mg_shim::mg_cast<MgVqmf>(input), mg_shim::mg_cast<MgVec4f>(fb), threshold));
}
inline matrix3x4f RTM_SIMD_CALL matrix_from_vqm(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4f>(mg_vqmf_to_mat3x4(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_normalize(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_normalize(mg_shim::mg_cast<MgVqmf>(input)));
}
inline vqmf RTM_SIMD_CALL vqm_lerp(vqmf_arg0 start, vqmf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_lerp(mg_shim::mg_cast<MgVqmf>(start), mg_shim::mg_cast<MgVqmf>(end), alpha));
}
inline vqmf RTM_SIMD_CALL vqm_slerp(vqmf_arg0 start, vqmf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqmf>(mg_vqmf_slerp(mg_shim::mg_cast<MgVqmf>(start), mg_shim::mg_cast<MgVqmf>(end), alpha));
}
inline bool RTM_SIMD_CALL vqm_is_finite(vqmf_arg0 input) RTM_NO_EXCEPT {
    return mg_vqmf_is_finite(mg_shim::mg_cast<MgVqmf>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
