#pragma once
#include "rtm/math.h"
#include "rtm/matrix3x3f.h"
#include "rtm/matrix3x4f.h"
#include "rtm/quatf.h"
#include "rtm/scalarf.h"
#include "rtm/vector4f.h"
#include "rtm/version.h"
#include "rtm/impl/compiler_utils.h"
#include "rtm/impl/vqs_common.h"
#include "rtm/impl/matrix_affine_common.h"
#include "rtm/impl/mg_bridge.h"
#include <limits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqsf RTM_SIMD_CALL vqs_cast(vqsd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_cast_from_d(mg_shim::mg_cast<MgVqsd>(input)));
}
inline vqsf RTM_SIMD_CALL vqs_from_matrix(matrix3x3f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_from_mat3x3(mg_shim::mg_cast<MgMat3x3f>(input)));
}
inline vqsf RTM_SIMD_CALL vqs_from_matrix(matrix3x4f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_from_mat3x4(mg_shim::mg_cast<MgMat3x4f>(input)));
}
inline quatf RTM_SIMD_CALL vqs_get_rotation(vqsf_arg0 input) RTM_NO_EXCEPT {
    return input.rotation;
}
inline vector4f RTM_SIMD_CALL vqs_get_translation(vqsf_arg0 input) RTM_NO_EXCEPT {
    return input.translation_scale;
}
inline constexpr rtm_impl::vector4f_vector_get_w RTM_SIMD_CALL vqs_get_scale(vqsf_arg0 input) RTM_NO_EXCEPT {
    return rtm_impl::vector4f_vector_get_w{ input.translation_scale };
}
inline vqsf RTM_SIMD_CALL vqs_mul(vqsf_arg0 lhs, vqsf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_mul(mg_shim::mg_cast<MgVqsf>(lhs), mg_shim::mg_cast<MgVqsf>(rhs)));
}
inline vqsf RTM_SIMD_CALL vqs_mul_no_scale(vqsf_arg0 lhs, vqsf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_mul_no_scale(mg_shim::mg_cast<MgVqsf>(lhs), mg_shim::mg_cast<MgVqsf>(rhs)));
}
inline vector4f RTM_SIMD_CALL vqs_mul_point3(vector4f_arg0 point, vqsf_arg1 vqs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqsf_mul_point3(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqsf>(vqs)));
}
inline vector4f RTM_SIMD_CALL vqs_mul_point3_no_scale(vector4f_arg0 point, vqsf_arg1 vqs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqsf_mul_point3_no_scale(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqsf>(vqs)));
}
inline vqsf RTM_SIMD_CALL vqs_inverse(vqsf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_inverse(mg_shim::mg_cast<MgVqsf>(input)));
}
inline vqsf RTM_SIMD_CALL vqs_inverse(vqsf_arg0 input, float fallback_scale, float threshold = (std::numeric_limits<float>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_inverse_fallback(mg_shim::mg_cast<MgVqsf>(input), fallback_scale, threshold));
}
inline vqsf RTM_SIMD_CALL vqs_inverse_no_scale(vqsf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_inverse_no_scale(mg_shim::mg_cast<MgVqsf>(input)));
}
inline vqsf RTM_SIMD_CALL vqs_normalize(vqsf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_normalize(mg_shim::mg_cast<MgVqsf>(input)));
}
inline vqsf RTM_SIMD_CALL vqs_lerp(vqsf_arg0 start, vqsf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_lerp(mg_shim::mg_cast<MgVqsf>(start), mg_shim::mg_cast<MgVqsf>(end), alpha));
}
inline vqsf RTM_SIMD_CALL vqs_lerp_no_scale(vqsf_arg0 start, vqsf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_lerp_no_scale(mg_shim::mg_cast<MgVqsf>(start), mg_shim::mg_cast<MgVqsf>(end), alpha));
}
inline vqsf RTM_SIMD_CALL vqs_slerp(vqsf_arg0 start, vqsf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_slerp(mg_shim::mg_cast<MgVqsf>(start), mg_shim::mg_cast<MgVqsf>(end), alpha));
}
inline vqsf RTM_SIMD_CALL vqs_slerp_no_scale(vqsf_arg0 start, vqsf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsf>(mg_vqsf_slerp_no_scale(mg_shim::mg_cast<MgVqsf>(start), mg_shim::mg_cast<MgVqsf>(end), alpha));
}
inline bool RTM_SIMD_CALL vqs_is_finite(vqsf_arg0 input) RTM_NO_EXCEPT {
    return mg_vqsf_is_finite(mg_shim::mg_cast<MgVqsf>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
