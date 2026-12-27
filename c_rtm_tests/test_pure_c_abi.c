/*
 * Pure C11 ABI Layout, Unaligned-Pointer, Aliased-Pointer & FTZ/DAZ Subnormal Verification
 * against mulga_ffi.h + libmulga_ffi.a (`gcc -std=c11 -Wall -Wextra -Werror`).
 */
#include "mulga_ffi.h"
#include <assert.h>
#include <math.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

/* =========================================================================
 * Compile-Time C11 Struct Size, Alignment & Field-Offset Layout Proofs
 * ========================================================================= */
_Static_assert(sizeof(MgVec4f) == 16 && alignof(MgVec4f) == 4, "MgVec4f layout");
_Static_assert(offsetof(MgVec4f, x) == 0 && offsetof(MgVec4f, y) == 4 && offsetof(MgVec4f, z) == 8 && offsetof(MgVec4f, w) == 12, "MgVec4f offsets");
_Static_assert(sizeof(MgVec4d) == 32 && alignof(MgVec4d) == alignof(double), "MgVec4d layout");
_Static_assert(offsetof(MgVec4d, x) == 0 && offsetof(MgVec4d, y) == 8 && offsetof(MgVec4d, z) == 16 && offsetof(MgVec4d, w) == 24, "MgVec4d offsets");

_Static_assert(sizeof(MgQuatf) == 16 && alignof(MgQuatf) == 4, "MgQuatf layout");
_Static_assert(offsetof(MgQuatf, x) == 0 && offsetof(MgQuatf, y) == 4 && offsetof(MgQuatf, z) == 8 && offsetof(MgQuatf, w) == 12, "MgQuatf offsets");
_Static_assert(sizeof(MgQuatd) == 32 && alignof(MgQuatd) == alignof(double), "MgQuatd layout");
_Static_assert(offsetof(MgQuatd, x) == 0 && offsetof(MgQuatd, y) == 8 && offsetof(MgQuatd, z) == 16 && offsetof(MgQuatd, w) == 24, "MgQuatd offsets");

_Static_assert(sizeof(MgVqf) == 32 && offsetof(MgVqf, rotation) == 0 && offsetof(MgVqf, translation) == 16, "MgVqf layout");
_Static_assert(sizeof(MgVqd) == 64 && offsetof(MgVqd, rotation) == 0 && offsetof(MgVqd, translation) == 32, "MgVqd layout");

_Static_assert(sizeof(MgVqsf) == 32 && offsetof(MgVqsf, rotation) == 0 && offsetof(MgVqsf, translation_scale) == 16, "MgVqsf layout");
_Static_assert(sizeof(MgVqsd) == 64 && offsetof(MgVqsd, rotation) == 0 && offsetof(MgVqsd, translation_scale) == 32, "MgVqsd layout");

_Static_assert(sizeof(MgVqvf) == 48 && offsetof(MgVqvf, rotation) == 0 && offsetof(MgVqvf, translation) == 16 && offsetof(MgVqvf, scale) == 32, "MgVqvf layout");
_Static_assert(sizeof(MgVqvd) == 96 && offsetof(MgVqvd, rotation) == 0 && offsetof(MgVqvd, translation) == 32 && offsetof(MgVqvd, scale) == 64, "MgVqvd layout");

_Static_assert(sizeof(MgVqmf) == 64 && offsetof(MgVqmf, rotation) == 0 && offsetof(MgVqmf, translation_m22) == 16 && offsetof(MgVqmf, x_axis_m20) == 32 && offsetof(MgVqmf, y_axis_m21) == 48, "MgVqmf layout");
_Static_assert(sizeof(MgVqmd) == 128 && offsetof(MgVqmd, rotation) == 0 && offsetof(MgVqmd, translation_m22) == 32 && offsetof(MgVqmd, x_axis_m20) == 64 && offsetof(MgVqmd, y_axis_m21) == 96, "MgVqmd layout");

_Static_assert(sizeof(MgMat3x3f) == 48 && offsetof(MgMat3x3f, x_axis) == 0 && offsetof(MgMat3x3f, y_axis) == 16 && offsetof(MgMat3x3f, z_axis) == 32, "MgMat3x3f layout");
_Static_assert(sizeof(MgMat3x3d) == 96 && offsetof(MgMat3x3d, x_axis) == 0 && offsetof(MgMat3x3d, y_axis) == 32 && offsetof(MgMat3x3d, z_axis) == 64, "MgMat3x3d layout");

_Static_assert(sizeof(MgMat3x4f) == 64 && offsetof(MgMat3x4f, x_axis) == 0 && offsetof(MgMat3x4f, y_axis) == 16 && offsetof(MgMat3x4f, z_axis) == 32 && offsetof(MgMat3x4f, w_axis) == 48, "MgMat3x4f layout");
_Static_assert(sizeof(MgMat3x4d) == 128 && offsetof(MgMat3x4d, x_axis) == 0 && offsetof(MgMat3x4d, y_axis) == 32 && offsetof(MgMat3x4d, z_axis) == 64 && offsetof(MgMat3x4d, w_axis) == 96, "MgMat3x4d layout");

_Static_assert(sizeof(MgMat4x4f) == 64 && offsetof(MgMat4x4f, x_axis) == 0 && offsetof(MgMat4x4f, y_axis) == 16 && offsetof(MgMat4x4f, z_axis) == 32 && offsetof(MgMat4x4f, w_axis) == 48, "MgMat4x4f layout");
_Static_assert(sizeof(MgMat4x4d) == 128 && offsetof(MgMat4x4d, x_axis) == 0 && offsetof(MgMat4x4d, y_axis) == 32 && offsetof(MgMat4x4d, z_axis) == 64 && offsetof(MgMat4x4d, w_axis) == 96, "MgMat4x4d layout");

static int near_f(float a, float b, float eps) { return fabsf(a - b) <= eps; }
static int near_d(double a, double b, double eps) { return fabs(a - b) <= eps; }

int main(void) {
    /* 1. Scalar & Angle C ABI + Aliased & Null Pointer Safety */
    assert(near_f(mg_scalarf_eerp(2.0f, 8.0f, 0.5f), 4.0f, 1e-6f));
    assert(near_d(mg_scalard_eerp(2.0, 8.0, 0.5), 4.0, 1e-12));
    assert(mg_scalarf_round_symmetric(2.5f) == 3.0f);
    assert(mg_scalarf_round_symmetric(-2.5f) == -3.0f);

    float s = 0.0f, c = 0.0f;
    mg_scalarf_sincos(mg_scalarf_deg_to_rad(90.0f), &s, &c);
    assert(near_f(s, 1.0f, 1e-5f) && near_f(c, 0.0f, 1e-5f));
    mg_scalarf_sincos(0.0f, &s, &s); /* aliased pointer out_sin == out_cos */
    assert(near_f(s, 1.0f, 1e-6f));
    mg_scalarf_sincos(0.5f, NULL, NULL);

    /* 2. Packing C ABI + Odd-Byte Unaligned Stream Pointer Safety */
    MgVec4f v_in = { 1.0f, -2.0f, 0.5f, 65504.0f };
    uint8_t raw_stream[16];
    memset(raw_stream, 0, sizeof(raw_stream));
    uint16_t* unaligned_half_ptr;
    void* odd_addr = (void*)(raw_stream + 1);
    memcpy(&unaligned_half_ptr, &odd_addr, sizeof(unaligned_half_ptr));
    mg_vector_pack_half(v_in, unaligned_half_ptr);
    MgVec4f v_out = mg_vector_unpack_half((const uint16_t*)unaligned_half_ptr);
    assert(v_out.x == 1.0f && v_out.y == -2.0f && v_out.z == 0.5f && v_out.w == 65504.0f);

    MgQuatf rot = mg_quatf_from_euler(0.2f, -0.4f, 0.7f);
    uint32_t q_packed = mg_quatf_pack_smallest3_u32(rot);
    MgQuatf rot_unpacked = mg_quatf_unpack_smallest3_u32(q_packed);
    MgQuatf rot_pos = mg_quatf_ensure_positive_w(rot);
    MgQuatf rot_unp_pos = mg_quatf_ensure_positive_w(rot_unpacked);
    assert(near_f(rot_pos.x, rot_unp_pos.x, 2e-3f) && near_f(rot_pos.w, rot_unp_pos.w, 2e-3f));

    /* 3. VQS, VQV (QVV), and VQM group inversion round-trips */
    MgVqsf vqs = { rot, { 3.0f, -5.0f, 7.0f, 2.5f } };
    MgVqsf vqs_id = mg_vqsf_mul(vqs, mg_vqsf_inverse(vqs));
    assert(near_f(vqs_id.translation_scale.x, 0.0f, 1e-5f));
    assert(near_f(vqs_id.translation_scale.w, 1.0f, 1e-5f));

    MgVqvf vqv = { rot, { 1.5f, -2.5f, 4.0f, 0.0f }, { 2.0f, -0.5f, 1.25f, 0.0f } };
    MgVec4f pt = { -3.0f, 2.0f, 1.0f, 0.0f };
    MgVec4f world_pt = mg_vqvf_mul_point3(pt, vqv);
    MgVec4f local_pt = mg_vqvf_inverse_mul_point3(world_pt, vqv);
    assert(near_f(pt.x, local_pt.x, 1e-5f) && near_f(pt.y, local_pt.y, 1e-5f) && near_f(pt.z, local_pt.z, 1e-5f));

    /* 4. VQM quiet-NaN identity flag & full sheared group inverse */
    MgVqmf vqm_id = mg_vqmf_identity();
    assert(mg_vqmf_has_identity_scale_shear(vqm_id));
    assert(mg_vqmf_is_finite(vqm_id));

    MgMat3x3f shear = {
        { 1.5f, 0.25f, -0.1f, 0.0f },
        { -0.2f, 2.0f, 0.3f, 0.0f },
        { 0.15f, -0.35f, 0.8f, 0.0f }
    };
    MgVqmf vqm = mg_vqmf_set_mat3x3(rot, (MgVec4f){ 4.0f, -1.0f, 2.0f, 0.0f }, shear);
    assert(!mg_vqmf_has_identity_scale_shear(vqm));
    MgVqmf vqm_roundtrip = mg_vqmf_mul(vqm, mg_vqmf_inverse(vqm));
    MgVec4f p_rt = mg_vqmf_mul_point3(pt, vqm_roundtrip);
    assert(near_f(pt.x, p_rt.x, 1e-5f) && near_f(pt.y, p_rt.y, 1e-5f) && near_f(pt.z, p_rt.z, 1e-5f));

    /* 5. Camera Utils */
    MgMat4x4f proj = mg_cameraf_proj_perspective_fov(1.04719755f, 16.0f / 9.0f, 0.1f, 100.0f);
    assert(proj.z_axis.w == 1.0f && proj.w_axis.w == 0.0f);

    /* 6. Hardware FTZ/DAZ (Flush-To-Zero / Denormals-Are-Zero) Engine Mode Verification */
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    unsigned int saved_mxcsr = _mm_getcsr();
    /* Enable FTZ (0x8000) and DAZ (0x0040) as Unreal/Unity worker threads do */
    _mm_setcsr(saved_mxcsr | 0x8040U);
#elif defined(__aarch64__)
    uint64_t saved_fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(saved_fpcr));
    uint64_t ftz_fpcr = saved_fpcr | (1ULL << 24);
    __asm__ __volatile__("msr fpcr, %0" : : "r"(ftz_fpcr));
#endif
    {
        /* Subnormal quaternion imaginary lanes (1.0e-41f) + negative zero W */
        MgQuatf sub_q = { 1.0e-41f, -1.0e-41f, 1.0e-41f, -1.0f };
        MgQuatf pos_q = mg_quatf_ensure_positive_w(sub_q);
        assert(!signbit(pos_q.w) && pos_q.w == 1.0f);
        MgVec4f sub_xyz = { 1.0e-41f, -1.0e-41f, 1.0e-41f, 0.0f };
        MgQuatf rec_q = mg_quatf_from_positive_w(sub_xyz);
        assert(rec_q.w == 1.0f && !signbit(rec_q.w));
        /* VQM quiet-NaN identity sentinel must remain untouched under FTZ/DAZ! */
        MgVqmf id_ftz = mg_vqmf_mul(mg_vqmf_identity(), mg_vqmf_identity());
        assert(mg_vqmf_has_identity_scale_shear(id_ftz) && mg_vqmf_is_finite(id_ftz));
    }
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(saved_mxcsr);
#elif defined(__aarch64__)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(saved_fpcr));
#endif

    printf("[Pure C11 ABI] All mulga_ffi.h C11 assertions passed! (18 struct layouts, unaligned/aliased ptrs, FTZ/DAZ)\n");
    return 0;
}
