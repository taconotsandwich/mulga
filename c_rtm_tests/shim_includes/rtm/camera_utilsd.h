#pragma once
#include "rtm/math.h"
#include "rtm/matrix3x4d.h"
#include "rtm/matrix4x4d.h"
#include "rtm/vector4d.h"
#include "rtm/version.h"
#include "rtm/impl/mg_bridge.h"

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline matrix3x4d RTM_SIMD_CALL matrix_look_to(vector4d_arg0 pos, vector4d_arg1 dir, vector4d_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4d>(mg_camerad_matrix_look_to(mg_shim::mg_cast<MgVec4d>(pos), mg_shim::mg_cast<MgVec4d>(dir), mg_shim::mg_cast<MgVec4d>(up)));
}
inline matrix3x4d RTM_SIMD_CALL matrix_look_at(vector4d_arg0 pos, vector4d_arg1 loc, vector4d_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4d>(mg_camerad_matrix_look_at(mg_shim::mg_cast<MgVec4d>(pos), mg_shim::mg_cast<MgVec4d>(loc), mg_shim::mg_cast<MgVec4d>(up)));
}
inline matrix3x4d RTM_SIMD_CALL view_look_to(vector4d_arg0 pos, vector4d_arg1 dir, vector4d_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4d>(mg_camerad_view_look_to(mg_shim::mg_cast<MgVec4d>(pos), mg_shim::mg_cast<MgVec4d>(dir), mg_shim::mg_cast<MgVec4d>(up)));
}
inline matrix3x4d RTM_SIMD_CALL view_look_at(vector4d_arg0 pos, vector4d_arg1 loc, vector4d_arg2 up) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix3x4d>(mg_camerad_view_look_at(mg_shim::mg_cast<MgVec4d>(pos), mg_shim::mg_cast<MgVec4d>(loc), mg_shim::mg_cast<MgVec4d>(up)));
}
inline matrix4x4d RTM_SIMD_CALL proj_perspective(double w, double h, double n, double f) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix4x4d>(mg_camerad_proj_perspective(w, h, n, f));
}
inline matrix4x4d RTM_SIMD_CALL proj_perspective_fov(double fov_y, double aspect, double n, double f) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix4x4d>(mg_camerad_proj_perspective_fov(fov_y, aspect, n, f));
}
inline matrix4x4d RTM_SIMD_CALL proj_orthographic(double w, double h, double n, double f) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<matrix4x4d>(mg_camerad_proj_orthographic(w, h, n, f));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
