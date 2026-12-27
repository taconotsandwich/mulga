#pragma once
#include "rtm/math.h"
#include "rtm/vector4f.h"
#include "rtm/version.h"
#include "rtm/impl/mg_bridge.h"
#include <cstdint>

namespace rtm {
RTM_IMPL_VERSION_NAMESPACE_BEGIN
inline void RTM_SIMD_CALL vector_pack_half(vector4f_arg0 input, uint16_t* output) RTM_NO_EXCEPT {
    mg_vector_pack_half(mg_shim::mg_cast<MgVec4f>(input), output);
}
inline vector4f RTM_SIMD_CALL vector_unpack_half(const uint16_t* input) RTM_NO_EXCEPT {
    return mg_shim::mg_cast<vector4f>(mg_vector_unpack_half(input));
}
RTM_IMPL_VERSION_NAMESPACE_END
} // namespace rtm
