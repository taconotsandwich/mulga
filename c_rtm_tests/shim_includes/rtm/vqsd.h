#pragma once
#include "rtm/math.h"
#include "rtm/matrix3x3d.h"
#include "rtm/matrix3x4d.h"
#include "rtm/quatd.h"
#include "rtm/scalard.h"
#include "rtm/vector4d.h"
#include "rtm/version.h"
#include "rtm/impl/compiler_utils.h"
#include "rtm/impl/vqs_common.h"
#include "rtm/impl/matrix_affine_common.h"
#include "rtm/impl/mg_bridge.h"
#include <limits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqsd RTM_SIMD_CALL vqs_cast(vqsf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_cast_from_f(mg_shim::mg_cast<MgVqsf>(input)));
}
inline vqsd RTM_SIMD_CALL vqs_from_matrix(matrix3x3d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_from_mat3x3(mg_shim::mg_cast<MgMat3x3d>(input)));
}
inline vqsd RTM_SIMD_CALL vqs_from_matrix(matrix3x4d_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_from_mat3x4(mg_shim::mg_cast<MgMat3x4d>(input)));
}
inline quatd RTM_SIMD_CALL vqs_get_rotation(vqsd_arg0 input) RTM_NO_EXCEPT {
    return input.rotation;
}
inline vector4d RTM_SIMD_CALL vqs_get_translation(vqsd_arg0 input) RTM_NO_EXCEPT {
    return input.translation_scale;
}
inline constexpr rtm_impl::vector4d_vector_get_w RTM_SIMD_CALL vqs_get_scale(vqsd_arg0 input) RTM_NO_EXCEPT {
    return rtm_impl::vector4d_vector_get_w{ input.translation_scale };
}
inline vqsd RTM_SIMD_CALL vqs_mul(vqsd_arg0 lhs, vqsd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_mul(mg_shim::mg_cast<MgVqsd>(lhs), mg_shim::mg_cast<MgVqsd>(rhs)));
}
inline vqsd RTM_SIMD_CALL vqs_mul_no_scale(vqsd_arg0 lhs, vqsd_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_mul_no_scale(mg_shim::mg_cast<MgVqsd>(lhs), mg_shim::mg_cast<MgVqsd>(rhs)));
}
inline vector4d RTM_SIMD_CALL vqs_mul_point3(vector4d_arg0 point, vqsd_arg1 vqs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqsd_mul_point3(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqsd>(vqs)));
}
inline vector4d RTM_SIMD_CALL vqs_mul_point3_no_scale(vector4d_arg0 point, vqsd_arg1 vqs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4d>(mg_vqsd_mul_point3_no_scale(mg_shim::mg_cast<MgVec4d>(point), mg_shim::mg_cast<MgVqsd>(vqs)));
}
inline vqsd RTM_SIMD_CALL vqs_inverse(vqsd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_inverse(mg_shim::mg_cast<MgVqsd>(input)));
}
inline vqsd RTM_SIMD_CALL vqs_inverse(vqsd_arg0 input, double fallback_scale, double threshold = (std::numeric_limits<double>::min)()) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_inverse_fallback(mg_shim::mg_cast<MgVqsd>(input), fallback_scale, threshold));
}
inline vqsd RTM_SIMD_CALL vqs_inverse_no_scale(vqsd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_inverse_no_scale(mg_shim::mg_cast<MgVqsd>(input)));
}
inline vqsd RTM_SIMD_CALL vqs_normalize(vqsd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_normalize(mg_shim::mg_cast<MgVqsd>(input)));
}
inline vqsd RTM_SIMD_CALL vqs_lerp(vqsd_arg0 start, vqsd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_lerp(mg_shim::mg_cast<MgVqsd>(start), mg_shim::mg_cast<MgVqsd>(end), alpha));
}
inline vqsd RTM_SIMD_CALL vqs_lerp_no_scale(vqsd_arg0 start, vqsd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_lerp_no_scale(mg_shim::mg_cast<MgVqsd>(start), mg_shim::mg_cast<MgVqsd>(end), alpha));
}
inline vqsd RTM_SIMD_CALL vqs_slerp(vqsd_arg0 start, vqsd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_slerp(mg_shim::mg_cast<MgVqsd>(start), mg_shim::mg_cast<MgVqsd>(end), alpha));
}
inline vqsd RTM_SIMD_CALL vqs_slerp_no_scale(vqsd_arg0 start, vqsd_arg1 end, double alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqsd>(mg_vqsd_slerp_no_scale(mg_shim::mg_cast<MgVqsd>(start), mg_shim::mg_cast<MgVqsd>(end), alpha));
}
inline bool RTM_SIMD_CALL vqs_is_finite(vqsd_arg0 input) RTM_NO_EXCEPT {
    return mg_vqsd_is_finite(mg_shim::mg_cast<MgVqsd>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
