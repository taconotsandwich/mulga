#pragma once
#include "rtm/math.h"
#include "rtm/matrix3x4f.h"
#include "rtm/matrix4x4f.h"
#include "rtm/vector4f.h"
#include "rtm/version.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline matrix3x4f RTM_SIMD_CALL matrix_look_to(vector4f_arg0 pos, vector4f_arg1 dir, vector4f_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4f>(mg_cameraf_matrix_look_to(mg_shim::mg_cast<MgVec4f>(pos), mg_shim::mg_cast<MgVec4f>(dir), mg_shim::mg_cast<MgVec4f>(up)));
}
inline matrix3x4f RTM_SIMD_CALL matrix_look_at(vector4f_arg0 pos, vector4f_arg1 loc, vector4f_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4f>(mg_cameraf_matrix_look_at(mg_shim::mg_cast<MgVec4f>(pos), mg_shim::mg_cast<MgVec4f>(loc), mg_shim::mg_cast<MgVec4f>(up)));
}
inline matrix3x4f RTM_SIMD_CALL view_look_to(vector4f_arg0 pos, vector4f_arg1 dir, vector4f_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4f>(mg_cameraf_view_look_to(mg_shim::mg_cast<MgVec4f>(pos), mg_shim::mg_cast<MgVec4f>(dir), mg_shim::mg_cast<MgVec4f>(up)));
}
inline matrix3x4f RTM_SIMD_CALL view_look_at(vector4f_arg0 pos, vector4f_arg1 loc, vector4f_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4f>(mg_cameraf_view_look_at(mg_shim::mg_cast<MgVec4f>(pos), mg_shim::mg_cast<MgVec4f>(loc), mg_shim::mg_cast<MgVec4f>(up)));
}
inline matrix4x4f RTM_SIMD_CALL proj_perspective(float w, float h, float n, float f) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix4x4f>(mg_cameraf_proj_perspective(w, h, n, f));
}
inline matrix4x4f RTM_SIMD_CALL proj_perspective_fov(float fov_y, float aspect, float n, float f) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix4x4f>(mg_cameraf_proj_perspective_fov(fov_y, aspect, n, f));
}
inline matrix4x4f RTM_SIMD_CALL proj_orthographic(float w, float h, float n, float f) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix4x4f>(mg_cameraf_proj_orthographic(w, h, n, f));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
