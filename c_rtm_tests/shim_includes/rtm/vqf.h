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
#include "rtm/impl/vq_common.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline vqf RTM_SIMD_CALL vq_cast(vqd_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_cast_from_d(mg_shim::mg_cast<MgVqd>(input)));
}
inline vqf RTM_SIMD_CALL vq_from_matrix(matrix3x3f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_from_mat3x3(mg_shim::mg_cast<MgMat3x3f>(input)));
}
inline vqf RTM_SIMD_CALL vq_from_matrix(matrix3x4f_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_from_mat3x4(mg_shim::mg_cast<MgMat3x4f>(input)));
}
inline vqf RTM_SIMD_CALL vq_mul(vqf_arg0 lhs, vqf_arg1 rhs) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_mul(mg_shim::mg_cast<MgVqf>(lhs), mg_shim::mg_cast<MgVqf>(rhs)));
}
inline vector4f RTM_SIMD_CALL vq_mul_point3(vector4f_arg0 point, vqf_arg1 vq) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vqf_mul_point3(mg_shim::mg_cast<MgVec4f>(point), mg_shim::mg_cast<MgVqf>(vq)));
}
inline vqf RTM_SIMD_CALL vq_inverse(vqf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_inverse(mg_shim::mg_cast<MgVqf>(input)));
}
inline vqf RTM_SIMD_CALL vq_normalize(vqf_arg0 input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_normalize(mg_shim::mg_cast<MgVqf>(input)));
}
inline vqf RTM_SIMD_CALL vq_lerp(vqf_arg0 start, vqf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_lerp(mg_shim::mg_cast<MgVqf>(start), mg_shim::mg_cast<MgVqf>(end), alpha));
}
inline vqf RTM_SIMD_CALL vq_slerp(vqf_arg0 start, vqf_arg1 end, float alpha) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vqf>(mg_vqf_slerp(mg_shim::mg_cast<MgVqf>(start), mg_shim::mg_cast<MgVqf>(end), alpha));
}
inline bool RTM_SIMD_CALL vq_is_finite(vqf_arg0 input) RTM_NO_EXCEPT {
    return mg_vqf_is_finite(mg_shim::mg_cast<MgVqf>(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
