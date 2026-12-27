#pragma once
#include "mulga_ffi.h"
#include "rtm/types.h"
#include "rtm/version.h"
#include <cstring>
#include <type_traits>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
namespace mg_shim {

static_assert(sizeof(vector4f) == sizeof(MgVec4f), "vector4f ABI mismatch");
static_assert(sizeof(vector4d) == sizeof(MgVec4d), "vector4d ABI mismatch");
static_assert(sizeof(quatf) == sizeof(MgQuatf), "quatf ABI mismatch");
static_assert(sizeof(quatd) == sizeof(MgQuatd), "quatd ABI mismatch");
static_assert(sizeof(vqf) == sizeof(MgVqf), "vqf ABI mismatch");
static_assert(sizeof(vqd) == sizeof(MgVqd), "vqd ABI mismatch");
static_assert(sizeof(vqsf) == sizeof(MgVqsf), "vqsf ABI mismatch");
static_assert(sizeof(vqsd) == sizeof(MgVqsd), "vqsd ABI mismatch");
static_assert(sizeof(vqvf) == sizeof(MgVqvf), "vqvf ABI mismatch");
static_assert(sizeof(vqvd) == sizeof(MgVqvd), "vqvd ABI mismatch");
static_assert(sizeof(vqmf) == sizeof(MgVqmf), "vqmf ABI mismatch");
static_assert(sizeof(vqmd) == sizeof(MgVqmd), "vqmd ABI mismatch");
static_assert(sizeof(matrix3x3f) == sizeof(MgMat3x3f), "matrix3x3f ABI mismatch");
static_assert(sizeof(matrix3x3d) == sizeof(MgMat3x3d), "matrix3x3d ABI mismatch");
static_assert(sizeof(matrix3x4f) == sizeof(MgMat3x4f), "matrix3x4f ABI mismatch");
static_assert(sizeof(matrix3x4d) == sizeof(MgMat3x4d), "matrix3x4d ABI mismatch");
static_assert(sizeof(matrix4x4f) == sizeof(MgMat4x4f), "matrix4x4f ABI mismatch");
static_assert(sizeof(matrix4x4d) == sizeof(MgMat4x4d), "matrix4x4d ABI mismatch");

template <typename To, typename From>
inline To mg_cast(const From& src) noexcept {
    static_assert(sizeof(To) == sizeof(From), "mg_cast size mismatch");
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

} // namespace mg_shim
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
