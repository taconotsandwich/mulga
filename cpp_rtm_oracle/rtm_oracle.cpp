// Direct C++ differential reference oracle compiled against unmodified upstream nfrechette/rtm v2.4.99
#define RTM_NO_INTRINSICS
#include <cstdint>
#include <cstring>
#include <cmath>

#include <rtm/version.h>
#include <rtm/scalarf.h>
#include <rtm/scalard.h>
#include <rtm/quatf.h>
#include <rtm/quatd.h>
#include <rtm/vqf.h>
#include <rtm/vqd.h>
#include <rtm/vqsf.h>
#include <rtm/vqsd.h>
#include <rtm/vqvf.h>
#include <rtm/vqvd.h>
#include <rtm/vqmf.h>
#include <rtm/vqmd.h>
#include <rtm/matrix3x3f.h>
#include <rtm/matrix3x4f.h>
#include <rtm/matrix4x4f.h>
#include <rtm/camera_utilsf.h>
#include <rtm/packing/quatf.h>
#include <rtm/packing/quatd.h>
#include <rtm/packing/vector4f.h>

#define EXPORT extern "C" __attribute__((visibility("default")))

static float g_in_f32[64];
static float g_out_f32[256];
static double g_out_f64[32];
static uint16_t g_out_u16[16];
static uint32_t g_out_u32[32];

static inline void store_vec3(const rtm::vector4f& v, float* dst) {
    dst[0] = rtm::vector_get_x(v);
    dst[1] = rtm::vector_get_y(v);
    dst[2] = rtm::vector_get_z(v);
}

static inline void store_quat(const rtm::quatf& q, float* dst) {
    rtm::quat_store(q, dst);
}

static inline void store_mat4(const rtm::matrix4x4f& m, float* dst) {
    rtm::vector_store(m.x_axis, dst + 0);
    rtm::vector_store(m.y_axis, dst + 4);
    rtm::vector_store(m.z_axis, dst + 8);
    rtm::vector_store(m.w_axis, dst + 12);
}

static inline void store_mat3x4_as_mat4(const rtm::matrix3x4f& m, float* dst) {
    store_mat4(rtm::matrix_cast(m), dst);
}

// Reconstruct XYZ Euler (same math as glam::Quat::from_euler(EulerRot::XYZ, rx, ry, rz))
static inline rtm::quatf quat_from_glam_xyz(float rx, float ry, float rz) {
    float sx, cx, sy, cy, sz, cz;
    rtm::scalar_sincos(rx * 0.5f, sx, cx);
    rtm::scalar_sincos(ry * 0.5f, sy, cy);
    rtm::scalar_sincos(rz * 0.5f, sz, cz);
    // glam EulerRot::XYZ: Qx * Qy * Qz (in column-vector Hamilton), which in rtm row-vector quat_mul is quat_mul(Qz, quat_mul(Qy, Qx))
    rtm::quatf qx = rtm::quat_set(sx, 0.0f, 0.0f, cx);
    rtm::quatf qy = rtm::quat_set(0.0f, sy, 0.0f, cy);
    rtm::quatf qz = rtm::quat_set(0.0f, 0.0f, sz, cz);
    return rtm::quat_mul(qz, rtm::quat_mul(qy, qx));
}

EXPORT float* rtm_in_f32_ptr() { return g_in_f32; }
EXPORT float* rtm_out_f32_ptr() { return g_out_f32; }
EXPORT double* rtm_out_f64_ptr() { return g_out_f64; }
EXPORT uint16_t* rtm_out_u16_ptr() { return g_out_u16; }
EXPORT uint32_t* rtm_out_u32_ptr() { return g_out_u32; }

EXPORT uint32_t cpp_rtm_version_packed() {
    return (RTM_VERSION_MAJOR << 16) | (RTM_VERSION_MINOR << 8) | RTM_VERSION_PATCH;
}

// 1. Scalar & Angle APIs
EXPORT float cpp_scalar_eerp(float start, float end, float alpha) {
    return rtm::scalar_eerp(start, end, alpha);
}
EXPORT double cpp_scalar_eerp_f64(double start, double end, double alpha) {
    return rtm::scalar_eerp(start, end, alpha);
}
EXPORT float cpp_scalar_round_symmetric(float v) {
    return rtm::scalar_round_symmetric(v);
}
EXPORT double cpp_scalar_round_symmetric_f64(double v) {
    return rtm::scalar_round_symmetric(v);
}
EXPORT float cpp_scalar_sqrt_reciprocal(float v) {
    return rtm::scalar_sqrt_reciprocal(v);
}
EXPORT void cpp_scalar_sincos(float rad) {
    float s, c;
    rtm::scalar_sincos(rad, s, c);
    g_out_f32[0] = s;
    g_out_f32[1] = c;
}
EXPORT float cpp_scalar_mul_add(float a, float b, float c) {
    return rtm::scalar_mul_add(a, b, c);
}
EXPORT float cpp_scalar_neg_mul_sub(float a, float b, float minuend) {
    return rtm::scalar_neg_mul_sub(a, b, minuend);
}
EXPORT float cpp_deg_to_rad(float deg) {
    return rtm::scalar_deg_to_rad(deg);
}
EXPORT float cpp_rad_to_deg(float rad) {
    return rtm::scalar_rad_to_deg(rad);
}
EXPORT double cpp_deg_to_rad_f64(double deg) {
    return rtm::scalar_deg_to_rad(deg);
}
EXPORT double cpp_rad_to_deg_f64(double rad) {
    return rtm::scalar_rad_to_deg(rad);
}

// 2. Quaternion & Packing APIs
EXPORT void cpp_quat_ensure_positive_w(float x, float y, float z, float w) {
    store_quat(rtm::quat_ensure_positive_w(rtm::quat_set(x, y, z, w)), g_out_f32);
}
EXPORT void cpp_quat_from_positive_w(float x, float y, float z) {
    store_quat(rtm::quat_from_positive_w(rtm::vector_set(x, y, z)), g_out_f32);
}
EXPORT void cpp_quat_lerp(float ax, float ay, float az, float aw, float bx, float by, float bz, float bw, float alpha) {
    store_quat(rtm::quat_lerp(rtm::quat_set(ax, ay, az, aw), rtm::quat_set(bx, by, bz, bw), alpha), g_out_f32);
}
EXPORT void cpp_quat_slerp(float ax, float ay, float az, float aw, float bx, float by, float bz, float bw, float alpha) {
    store_quat(rtm::quat_slerp(rtm::quat_set(ax, ay, az, aw), rtm::quat_set(bx, by, bz, bw), alpha), g_out_f32);
}
EXPORT void cpp_quat_rotation_log(float x, float y, float z, float w) {
    store_quat(rtm::quat_rotation_log(rtm::quat_set(x, y, z, w)), g_out_f32);
}
EXPORT void cpp_quat_rotation_exp(float x, float y, float z, float w) {
    store_quat(rtm::quat_rotation_exp(rtm::quat_set(x, y, z, w)), g_out_f32);
}
EXPORT void cpp_quat_from_euler(float pitch, float yaw, float roll) {
    store_quat(rtm::quat_from_euler(pitch, yaw, roll), g_out_f32);
}
EXPORT double cpp_dquat_log_exp_dropw_err(double pitch, double yaw, double roll) {
    rtm::quatd q = rtm::quat_ensure_positive_w(rtm::quat_from_euler(pitch, yaw, roll));
    rtm::vector4d v = rtm::quat_to_vector(q);
    rtm::quatd q_drop = rtm::quat_from_positive_w(v);
    rtm::quatd q_rt = rtm::quat_rotation_exp(rtm::quat_rotation_log(q_drop));
    double q0[4], q1[4], q2[4];
    rtm::quat_store(q, q0);
    rtm::quat_store(q_rt, q1);
    rtm::quat_store(q_drop, q2);
    double e1 = 0.0, e2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        double d1 = q0[i] - q1[i];
        double d2 = q0[i] - q2[i];
        e1 += d1 * d1;
        e2 += d2 * d2;
    }
    double r1 = std::sqrt(e1), r2 = std::sqrt(e2);
    return r1 > r2 ? r1 : r2;
}
EXPORT void cpp_vector_pack_half(float x, float y, float z, float w) {
    rtm::vector_pack_half(rtm::vector_set(x, y, z, w), g_out_u16);
}
EXPORT void cpp_vector_unpack_half(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3) {
    uint16_t tmp[4] = { (uint16_t)h0, (uint16_t)h1, (uint16_t)h2, (uint16_t)h3 };
    rtm::vector_store(rtm::vector_unpack_half(tmp), g_out_f32);
}

// 3. Vq (vqf / vqd)
EXPORT void cpp_vq_ops(float tx, float ty, float tz, float qx, float qy, float qz, float qw, float px, float py, float pz) {
    rtm::vqf vq = rtm::vq_set(rtm::quat_normalize(rtm::quat_set(qx, qy, qz, qw)), rtm::vector_set(tx, ty, tz));
    rtm::vector4f p = rtm::vector_set(px, py, pz);
    rtm::vector4f pw = rtm::vq_mul_point3(p, vq);
    rtm::vqf inv = rtm::vq_inverse(vq);
    rtm::vector4f pb = rtm::vq_mul_point3(pw, inv);
    store_vec3(pw, g_out_f32 + 0);
    store_vec3(pb, g_out_f32 + 3);
}

// 4. Vqs (vqsf / vqsd)
EXPORT void cpp_vqs_ops(float tx, float ty, float tz, float qx, float qy, float qz, float qw, float sc, float px, float py, float pz) {
    rtm::vqsf a = rtm::vqs_set(rtm::quat_normalize(rtm::quat_set(qx, qy, qz, qw)), rtm::vector_set(tx, ty, tz), sc);
    rtm::vqsf b = rtm::vqs_set(rtm::quat_identity(), rtm::vector_set(10.0f, 0.0f, 0.0f), 8.0f);
    rtm::vector4f p = rtm::vector_set(px, py, pz);
    rtm::vector4f pw = rtm::vqs_mul_point3(p, a);
    rtm::vqsf inv = rtm::vqs_inverse(a);
    rtm::vector4f pb = rtm::vqs_mul_point3(pw, inv);
    rtm::vqsf sl = rtm::vqs_slerp(a, b, 0.5f);
    rtm::vqsf lr = rtm::vqs_lerp(a, b, 0.5f);
    rtm::vqsf zero_inv = rtm::vqs_inverse(rtm::vqs_set(rtm::quat_identity(), rtm::vector_zero(), 0.0f), 1.0f, 1.0e-6f);
    store_vec3(pw, g_out_f32 + 0);
    store_vec3(pb, g_out_f32 + 3);
    g_out_f32[6] = (float)rtm::vqs_get_scale(sl);
    g_out_f32[7] = (float)rtm::vqs_get_scale(lr);
    g_out_f32[8] = (float)rtm::vqs_get_scale(zero_inv);
}

// 5. Vqv / Qvv (vqvf / vqvd)
EXPORT void cpp_vqv_ops(float tx, float ty, float tz, float rx, float ry, float rz, float sx, float sy, float sz, float px, float py, float pz) {
    rtm::quatf rot = quat_from_glam_xyz(rx, ry, rz);
    rtm::vqvf bone = rtm::vqv_set(rot, rtm::vector_set(tx, ty, tz), rtm::vector_set(sx, sy, sz));
    rtm::vector4f p = rtm::vector_set(px, py, pz);
    rtm::vector4f pw = rtm::vqv_mul_point3(p, bone);
    rtm::vector4f pb = rtm::vqv_inverse_mul_point3(pw, bone);
    store_vec3(pw, g_out_f32 + 0);
    store_vec3(pb, g_out_f32 + 3);

    // Negative-scale mirror parent composition: rtm row-vector vqv_mul(local, parent) == moonwake parent * local!
    rtm::vqvf mirror_parent = rtm::vqv_set(quat_from_glam_xyz(0.2f, 0.5f, -0.3f), rtm::vector_set(1.0f, 2.0f, 3.0f), rtm::vector_set(-1.0f, 1.0f, 1.0f));
    rtm::vqvf comb = rtm::vqv_mul(bone, mirror_parent);
    store_quat(comb.rotation, g_out_f32 + 6);
    store_vec3(comb.translation, g_out_f32 + 10);
    store_vec3(comb.scale, g_out_f32 + 13);

    // vqv_slerp scale eerp check
    rtm::vqvf s_end = rtm::vqv_set(rot, rtm::vector_set(tx, ty, tz), rtm::vector_set(8.0f, 2.0f, 12.0f));
    rtm::vqvf sl = rtm::vqv_slerp(bone, s_end, 0.5f);
    store_vec3(sl.scale, g_out_f32 + 16);
}

// 6. Vqm (vqmf / vqmd) from 3x4 affine matrix in g_in_f32[0..12]
EXPORT void cpp_vqm_from_affine_and_ops(float px, float py, float pz) {
    rtm::matrix3x4f m = rtm::matrix_set(
        rtm::vector_set(g_in_f32[0], g_in_f32[1], g_in_f32[2], 0.0f),
        rtm::vector_set(g_in_f32[3], g_in_f32[4], g_in_f32[5], 0.0f),
        rtm::vector_set(g_in_f32[6], g_in_f32[7], g_in_f32[8], 0.0f),
        rtm::vector_set(g_in_f32[9], g_in_f32[10], g_in_f32[11], 1.0f)
    );
    rtm::vqmf vm = rtm::vqm_from_matrix(m);
    // Raw 64-byte Pod layout dump (16 x u32)
    std::memcpy(g_out_u32, &vm, 64);
    g_out_u32[16] = rtm::rtm_impl::vqm_has_identity_scale_shear(vm) ? 1U : 0U;

    store_quat(rtm::vqm_get_rotation(vm), g_out_f32 + 0);
    store_vec3(rtm::vqm_get_translation(vm), g_out_f32 + 4);
    rtm::matrix3x3f ms = rtm::vqm_get_scale_shear(vm);
    store_vec3(ms.x_axis, g_out_f32 + 7);
    store_vec3(ms.y_axis, g_out_f32 + 10);
    store_vec3(ms.z_axis, g_out_f32 + 13);

    rtm::vector4f p = rtm::vector_set(px, py, pz);
    rtm::vector4f fwd = rtm::vqm_mul_point3(p, vm);
    store_vec3(fwd, g_out_f32 + 16);

    // Safe inverse (matching det threshold 1e-6)
    float det =
        rtm::vector_get_x(ms.x_axis) * (rtm::vector_get_y(ms.y_axis) * rtm::vector_get_z(ms.z_axis) - rtm::vector_get_z(ms.y_axis) * rtm::vector_get_y(ms.z_axis)) -
        rtm::vector_get_x(ms.y_axis) * (rtm::vector_get_y(ms.x_axis) * rtm::vector_get_z(ms.z_axis) - rtm::vector_get_z(ms.x_axis) * rtm::vector_get_y(ms.z_axis)) +
        rtm::vector_get_x(ms.z_axis) * (rtm::vector_get_y(ms.x_axis) * rtm::vector_get_z(ms.y_axis) - rtm::vector_get_z(ms.x_axis) * rtm::vector_get_y(ms.y_axis));
    rtm::vqmf inv_vm = (std::fabs(det) > 1.0e-6f)
        ? rtm::vqm_inverse(vm)
        : rtm::vqm_inverse(vm, rtm::vector_set(1.0f), 1.0e-6f);
    rtm::vector4f back = rtm::vqm_mul_point3(fwd, inv_vm);
    store_vec3(back, g_out_f32 + 19);

    // Composition with rigid parent (rtm row-vector vqm_mul(local=vm, parent=rigid))
    rtm::vqmf rigid = rtm::vqm_set(quat_from_glam_xyz(0.2f, -0.4f, 0.6f), rtm::vector_set(1.0f, 2.0f, 3.0f), rtm::vector_set(1.0f));
    rtm::vqmf comb = rtm::vqm_mul(vm, rigid);
    rtm::vector4f p_comb = rtm::vqm_mul_point3(p, comb);
    store_vec3(p_comb, g_out_f32 + 22);
}

// 7. Camera LH utilities
EXPORT void cpp_camera_lh(float ex, float ey, float ez, float tx, float ty, float tz, float fov_y, float aspect, float w, float h, float near_d, float far_d) {
    rtm::matrix3x4f view = rtm::view_look_at(rtm::vector_set(ex, ey, ez), rtm::vector_set(tx, ty, tz), rtm::vector_set(0.0f, 1.0f, 0.0f));
    rtm::matrix4x4f persp = rtm::proj_perspective_fov(fov_y, aspect, near_d, far_d);
    rtm::matrix4x4f ortho = rtm::proj_orthographic(w, h, near_d, far_d);
    store_mat3x4_as_mat4(view, g_out_f32 + 0);
    store_mat4(persp, g_out_f32 + 16);
    store_mat4(ortho, g_out_f32 + 32);
}

// 8. Full 5-Bone Articulated Rig Forward Kinematics & Drop-W + f16 Quantization in Original C++ RTM
static inline void pack_unpack_vec3_f16(const rtm::vector4f& v, rtm::vector4f& out) {
    uint16_t h[4];
    rtm::vector_pack_half(v, h);
    h[3] = 0;
    out = rtm::vector_unpack_half(h);
}

EXPORT void cpp_evaluate_rig(float time, uint32_t transform_mode, float arm_scale_y, float shear_xy, uint32_t mirror_x) {
    const float tau = 6.28318530717958647692f;
    float phase = time * tau;
    float s1, c1, s2, c2;
    rtm::scalar_sincos(phase, s1, c1);
    rtm::scalar_sincos(phase * 2.0f, s2, c2);

    const float lengths[6] = { 0.0f, 0.85f, 1.05f, 1.0f, 0.9f, 0.65f };
    float root_sx = mirror_x ? -1.0f : 1.0f;

    float rot_angles[5][3] = {
        { 0.0f, s1 * 0.45f, 0.0f },
        { s1 * 0.18f, 0.0f, c1 * 0.14f },
        { c1 * 0.28f, s2 * 0.22f, s1 * 0.2f },
        { 0.35f + s1 * 0.65f, c1 * 0.35f, -0.45f + c2 * 0.25f },
        { 0.45f + c1 * 0.55f, 0.0f, s2 * 0.35f },
    };

    float local_scales[5][3] = {
        { root_sx, 1.0f, 1.0f },
        { 1.0f, 1.0f, 1.0f },
        { 1.0f, 0.95f + 0.1f * (0.5f + 0.5f * s1), 1.0f },
        { 1.0f, arm_scale_y, 1.0f },
        { 1.0f, 1.0f, 1.0f },
    };

    rtm::vqvf local_qvvs[5];
    rtm::vqvf quant_qvvs[5];

    for (int i = 0; i < 5; ++i) {
        rtm::vector4f trans = rtm::vector_set(0.0f, lengths[i], 0.0f);
        rtm::quatf rot_a = quat_from_glam_xyz(rot_angles[i][0] * 0.5f, rot_angles[i][1] * 0.5f, rot_angles[i][2] * 0.5f);
        rtm::quatf rot_b = quat_from_glam_xyz(rot_angles[i][0], rot_angles[i][1], rot_angles[i][2]);
        rtm::quatf rot = rtm::quat_normalize(rtm::quat_slerp(rot_a, rot_b, 1.0f));

        rtm::vector4f sc;
        if (transform_mode == 0) {
            sc = rtm::vector_set(1.0f, 1.0f, 1.0f);
        } else if (transform_mode == 1) {
            float ay = std::fabs(local_scales[i][1]);
            if (ay < 0.2f) ay = 0.2f;
            float u = rtm::scalar_eerp(1.0f, ay, 1.0f);
            sc = rtm::vector_set(u, u, u);
        } else {
            sc = rtm::vector_set(local_scales[i][0], local_scales[i][1], local_scales[i][2]);
        }
        local_qvvs[i] = rtm::vqv_set(rot, trans, sc);

        // Drop-W + IEEE f16 quantization in original C++ rtm
        rtm::quatf pos_q = rtm::quat_ensure_positive_w(rot);
        rtm::vector4f dw_f16;
        pack_unpack_vec3_f16(rtm::quat_to_vector(pos_q), dw_f16);
        rtm::quatf q_dec = rtm::quat_normalize(rtm::quat_from_positive_w(dw_f16));
        rtm::vector4f t_dec, s_dec;
        pack_unpack_vec3_f16(trans, t_dec);
        pack_unpack_vec3_f16(sc, s_dec);
        quant_qvvs[i] = rtm::vqv_set(q_dec, t_dec, s_dec);
    }

    rtm::vector4f exact_pts[6];
    rtm::vector4f quant_pts[6];
    rtm::matrix4x4f exact_mats[5];

    if (transform_mode == 3) {
        rtm::vqmf w_e = rtm::vqm_identity();
        rtm::vqmf w_q = rtm::vqm_identity();
        for (int i = 0; i < 5; ++i) {
            rtm::matrix3x3f m = rtm::matrix_set(
                rtm::vector_set(rtm::vector_get_x(local_qvvs[i].scale), 0.0f, 0.0f),
                rtm::vector_set((i == 3 && std::fabs(shear_xy) > 1.0e-6f) ? shear_xy : 0.0f, rtm::vector_get_y(local_qvvs[i].scale), 0.0f),
                rtm::vector_set(0.0f, 0.0f, rtm::vector_get_z(local_qvvs[i].scale))
            );
            rtm::vector4f sh_q;
            pack_unpack_vec3_f16(rtm::vector_set(shear_xy, 0.0f, 0.0f), sh_q);
            rtm::matrix3x3f mq = rtm::matrix_set(
                rtm::vector_set(rtm::vector_get_x(quant_qvvs[i].scale), 0.0f, 0.0f),
                rtm::vector_set((i == 3 && std::fabs(shear_xy) > 1.0e-6f) ? (float)rtm::vector_get_x(sh_q) : 0.0f, rtm::vector_get_y(quant_qvvs[i].scale), 0.0f),
                rtm::vector_set(0.0f, 0.0f, rtm::vector_get_z(quant_qvvs[i].scale))
            );
            rtm::vqmf le = rtm::vqm_set(local_qvvs[i].rotation, local_qvvs[i].translation, m);
            rtm::vqmf lq = rtm::vqm_set(quant_qvvs[i].rotation, quant_qvvs[i].translation, mq);
            // rtm row-vector composition: world = vqm_mul(local, parent_world)
            w_e = rtm::vqm_mul(le, w_e);
            w_q = rtm::vqm_mul(lq, w_q);
            exact_mats[i] = rtm::matrix_cast(rtm::matrix_from_vqm(w_e));
            exact_pts[i] = rtm::vqm_get_translation(w_e);
            quant_pts[i] = rtm::vqm_get_translation(w_q);
        }
        rtm::vector4f tip = rtm::vector_set(0.0f, lengths[5], 0.0f);
        exact_pts[5] = rtm::vqm_mul_point3(tip, w_e);
        quant_pts[5] = rtm::vqm_mul_point3(tip, w_q);
    } else if (transform_mode == 1) {
        rtm::vqsf w_e = rtm::vqs_identity();
        rtm::vqsf w_q = rtm::vqs_identity();
        for (int i = 0; i < 5; ++i) {
            rtm::vqsf le = rtm::vqs_set(local_qvvs[i].rotation, local_qvvs[i].translation, rtm::vector_get_y(local_qvvs[i].scale));
            rtm::vqsf lq = rtm::vqs_set(quant_qvvs[i].rotation, quant_qvvs[i].translation, rtm::vector_get_y(quant_qvvs[i].scale));
            w_e = rtm::vqs_mul(le, w_e);
            w_q = rtm::vqs_mul(lq, w_q);
            exact_mats[i] = rtm::matrix_cast(rtm::matrix_from_vqs(w_e));
            exact_pts[i] = rtm::vqs_get_translation(w_e);
            quant_pts[i] = rtm::vqs_get_translation(w_q);
        }
        rtm::vector4f tip = rtm::vector_set(0.0f, lengths[5], 0.0f);
        exact_pts[5] = rtm::vqs_mul_point3(tip, w_e);
        quant_pts[5] = rtm::vqs_mul_point3(tip, w_q);
    } else {
        rtm::vqvf w_e = rtm::vqv_identity();
        rtm::vqvf w_q = rtm::vqv_identity();
        for (int i = 0; i < 5; ++i) {
            w_e = rtm::vqv_mul(local_qvvs[i], w_e);
            w_q = rtm::vqv_mul(quant_qvvs[i], w_q);
            exact_mats[i] = rtm::matrix_cast(rtm::matrix_from_vqv(w_e));
            exact_pts[i] = w_e.translation;
            quant_pts[i] = w_q.translation;
        }
        rtm::vector4f tip = rtm::vector_set(0.0f, lengths[5], 0.0f);
        exact_pts[5] = rtm::vqv_mul_point3(tip, w_e);
        quant_pts[5] = rtm::vqv_mul_point3(tip, w_q);
    }

    for (int i = 0; i < 6; ++i) store_vec3(exact_pts[i], g_out_f32 + i * 3);
    for (int i = 0; i < 6; ++i) store_vec3(quant_pts[i], g_out_f32 + 18 + i * 3);
    for (int i = 0; i < 5; ++i) store_mat4(exact_mats[i], g_out_f32 + 36 + i * 16);
}

// ============================================================================
// 9. Lockstep Million-Op Stress & Deep 64-Bone Hierarchy Kernels in Original C++ RTM
// ============================================================================

static constexpr uint32_t MAX_STRESS_BATCH = 8192;
static float g_stress_batch_out[MAX_STRESS_BATCH * 16];

EXPORT float* rtm_stress_batch_ptr() { return g_stress_batch_out; }

static inline uint64_t cpp_stress_xorshift64s(uint64_t& state) {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline float cpp_stress_rand_f32(uint64_t& state, float lo, float hi) {
    uint32_t u = (uint32_t)(cpp_stress_xorshift64s(state) >> 40);
    float t = (float)u / 16777215.0f;
    return lo + (hi - lo) * t;
}

EXPORT uint32_t cpp_run_lockstep_stress_batch(uint32_t count, uint32_t seed_lo, uint32_t seed_hi) {
    using namespace rtm;
    if (count > MAX_STRESS_BATCH) count = MAX_STRESS_BATCH;
    uint64_t seed = ((uint64_t)seed_hi << 32) | (uint64_t)seed_lo;
    if (seed == 0) seed = 0xC0FFEE123456789BULL;

    for (uint32_t i = 0; i < count; ++i) {
        float pitch = cpp_stress_rand_f32(seed, -3.14159f, 3.14159f);
        float yaw   = cpp_stress_rand_f32(seed, -3.14159f, 3.14159f);
        float roll  = cpp_stress_rand_f32(seed, -3.14159f, 3.14159f);
        float alpha = cpp_stress_rand_f32(seed, 0.0f, 1.0f);

        quatf q1, q2;
        switch (i & 15U) {
            case 0:
                q1 = quat_ensure_positive_w(quat_set(1.0f, 0.0f, 0.0f, -0.0f));
                q2 = quat_from_euler(pitch, yaw, roll);
                break;
            case 1: {
                quatf tiny = quat_normalize(quat_set(1.0e-7f, -2.0e-7f, 1.5e-7f, 1.0f));
                q1 = quat_ensure_positive_w(tiny);
                q2 = quat_identity();
                break;
            }
            case 2: {
                quatf qa = quat_ensure_positive_w(quat_from_euler(pitch, yaw, roll));
                q1 = qa;
                q2 = quat_neg(qa);
                break;
            }
            default:
                q1 = quat_ensure_positive_w(quat_from_euler(pitch, yaw, roll));
                q2 = quat_from_euler(-yaw * 0.7f, roll * 0.5f, -pitch * 0.9f);
                break;
        }

        quatf qs = quat_slerp(q1, q2, alpha);
        quatf ql = quat_rotation_exp(quat_rotation_log(q1));
        quatf q_drop = quat_from_positive_w(quat_to_vector(q1));

        vector4f f16_in = ((i & 15U) == 3U)
            ? vector_set(70000.0f, -70000.0f, -0.0f, 1.0e-6f)
            : vector_set(pitch * 100.0f, yaw * 0.001f, (float)quat_get_x(qs), (float)quat_get_w(qs));
        uint16_t h[4];
        vector_pack_half(f16_in, h);
        uint32_t h_lo = (uint32_t)h[0] | ((uint32_t)h[1] << 16);
        uint32_t h_hi = (uint32_t)h[2] | ((uint32_t)h[3] << 16);
        float h_lo_f, h_hi_f;
        std::memcpy(&h_lo_f, &h_lo, 4);
        std::memcpy(&h_hi_f, &h_hi, 4);

        float s0 = cpp_stress_rand_f32(seed, -3.0f, 4.0f);
        float s1 = cpp_stress_rand_f32(seed, -3.0f, 4.0f);
        if ((i & 15U) == 4U || std::fabs(s0) < 0.05f) s0 = 0.0f;
        vqsf va = vqs_set(q1, vector_set(pitch, yaw, roll), s0);
        vqsf vb = vqs_set(q2, vector_set(roll, -pitch, yaw), s1);
        vqsf vsl = vqs_slerp(va, vb, alpha);
        vector4f pv = vqs_mul_point3(vector_set(1.25f, -0.75f, 2.0f), vsl);

        float sx_raw = cpp_stress_rand_f32(seed, 0.35f, 2.5f);
        float sy     = cpp_stress_rand_f32(seed, 0.35f, 2.5f);
        float sz_raw = cpp_stress_rand_f32(seed, 0.35f, 2.5f);
        float sx = (i & 1U) ? -sx_raw : sx_raw;
        float sz = (i & 2U) ? -sz_raw : sz_raw;
        vqvf qa_v = vqv_set(q1, vector_set(1.5f, -2.0f, 0.5f), vector_set(sx, sy, sz));
        vqvf qb_v = vqv_set(q2, vector_set(-0.5f, 1.25f, -1.75f), vector_set(1.2f, -0.8f, 1.5f));
        vqvf qc_v = vqv_mul(qa_v, qb_v); // local=qa_v, parent=qb_v
        vector4f pw = vqv_mul_point3(vector_set(0.5f, -1.5f, 2.25f), qc_v);
        vector4f pb = vqv_inverse_mul_point3(pw, qc_v);

        float m01 = cpp_stress_rand_f32(seed, -0.45f, 0.45f);
        float m02 = cpp_stress_rand_f32(seed, -0.45f, 0.45f);
        float m10 = cpp_stress_rand_f32(seed, -0.45f, 0.45f);
        float m12 = cpp_stress_rand_f32(seed, -0.45f, 0.45f);
        float m20 = cpp_stress_rand_f32(seed, -0.45f, 0.45f);
        float m21 = cpp_stress_rand_f32(seed, -0.45f, 0.45f);

        matrix3x4f ma = ((i & 31U) == 5U)
            ? matrix_set(
                vector_set(0.0f, 2.0f, 0.0f, 0.0f),
                vector_set(0.0f, -4.0f, 0.0f, 0.0f),
                vector_set(0.0f, 1.0f, 0.0f, 0.0f),
                vector_set(pitch, yaw, roll, 1.0f))
            : matrix_set(
                vector_set(sx, m01, m02, 0.0f),
                vector_set(m10, sy, m12, 0.0f),
                vector_set(m20, m21, sz, 0.0f),
                vector_set(pitch, yaw, roll, 1.0f));
        vqmf vma = vqm_from_matrix(ma);
        vqmf vmb = vqm_set(q2, vector_set(1.0f, -1.0f, 2.0f), vector_set(1.0f));
        vqmf vmc = vqm_mul(vma, vmb);
        vqmf vmsl = vqm_slerp(vmc, vmb, alpha * 0.5f);
        vector4f pm = vqm_mul_point3(vector_set(0.75f, -1.25f, 0.5f), vmsl);

        bool finite_ok = quat_is_finite(qs) && quat_is_finite(ql) && quat_is_finite(q_drop)
            && vector_is_finite3(pv) && vector_is_finite3(pb) && vector_is_finite3(pm);

        float* dst = g_stress_batch_out + i * 16;
        dst[0] = (float)quat_get_x(qs) + (float)quat_get_x(ql) * 0.25f;
        dst[1] = (float)quat_get_y(qs) + (float)quat_get_y(ql) * 0.25f;
        dst[2] = (float)quat_get_z(qs) + (float)quat_get_z(q_drop) * 0.25f;
        dst[3] = (float)quat_get_w(qs) + (float)quat_get_w(ql) * 0.25f;
        store_vec3(pv, dst + 4);
        store_vec3(pb, dst + 7);
        store_vec3(pm, dst + 10);
        dst[13] = h_lo_f;
        dst[14] = h_hi_f;
        dst[15] = finite_ok ? 1.0f : 0.0f;
    }
    return count;
}

EXPORT void cpp_benchmark_pure_stress(uint32_t iterations, uint32_t seed_lo, uint32_t seed_hi) {
    using namespace rtm;
    uint64_t seed = ((uint64_t)seed_hi << 32) | (uint64_t)seed_lo;
    if (seed == 0) seed = 0xC0FFEE123456789BULL;
    double acc = 0.0;
    uint64_t finite_cnt = 0;

    for (uint32_t i = 0; i < iterations; ++i) {
        float p = cpp_stress_rand_f32(seed, -3.14159f, 3.14159f);
        float y = cpp_stress_rand_f32(seed, -3.14159f, 3.14159f);
        float r = cpp_stress_rand_f32(seed, -3.14159f, 3.14159f);
        float a = cpp_stress_rand_f32(seed, 0.0f, 1.0f);

        quatf q1 = quat_ensure_positive_w(quat_from_euler(p, y, r));
        quatf q2 = quat_from_euler(-y * 0.7f, r * 0.5f, -p * 0.9f);
        quatf qs = quat_slerp(q1, q2, a);
        uint16_t h[4];
        vector_pack_half(quat_to_vector(qs), h);
        vector4f uq = vector_unpack_half(h);

        float s0 = ((i & 7U) == 0U) ? -1.5f : 1.75f;
        vqsf va = vqs_set(q1, vector_set(p, y, r), s0);
        vqsf vb = vqs_set(q2, vector_set(r, -p, y), 2.25f);
        vector4f pv = vqs_mul_point3(uq, vqs_slerp(va, vb, a));

        vqvf qa_v = vqv_set(q1, vector_set(1.5f, -2.0f, 0.5f), vector_set(s0, 0.8f, 1.4f));
        vqvf qb_v = vqv_set(q2, vector_set(-0.5f, 1.25f, -1.75f), vector_set(1.2f, -0.8f, 1.5f));
        vqvf qc = vqv_mul(qa_v, qb_v);
        vector4f pb = vqv_inverse_mul_point3(vqv_mul_point3(pv, qc), qc);

        matrix3x4f ma = matrix_set(
            vector_set(s0, 0.2f, -0.15f, 0.0f),
            vector_set(-0.25f, 1.3f, 0.1f, 0.0f),
            vector_set(0.1f, -0.2f, 1.6f, 0.0f),
            vector_set(p, y, r, 1.0f));
        vqmf vm = vqm_from_matrix(ma);
        vector4f pm = vqm_mul_point3(pb, vm);
        if (vector_is_finite3(pm)) {
            finite_cnt += 1;
            acc += (double)((float)vector_get_x(pm) + (float)vector_get_y(pm) + (float)vector_get_z(pm));
        }
    }

    // 64-bone deep sheared Vqm chain in original C++ rtm!
    vqmf chain32 = vqm_identity();
    vqmd chain64 = vqm_identity();
    for (int b = 0; b < 64; ++b) {
        float ang = (float)b * 0.09f;
        quatf q32 = quat_normalize(quat_from_euler(ang * 0.3f, -ang * 0.5f, ang * 0.2f));
        matrix3x3f m32 = matrix_set(
            vector_set(1.005f, 0.0f, 0.0f),
            vector_set(0.015f * std::sin(ang), 0.995f, 0.0f),
            vector_set(0.0f, 0.0f, 1.002f));
        vqmf loc32 = vqm_set(q32, vector_set(0.08f, 0.18f, -0.04f), m32);
        chain32 = vqm_mul(loc32, chain32);

        double ang64 = (double)b * 0.09;
        quatd q64 = quat_normalize(quat_from_euler(ang64 * 0.3, -ang64 * 0.5, ang64 * 0.2));
        matrix3x3d m64 = matrix_set(
            vector_set(1.005, 0.0, 0.0),
            vector_set(0.015 * std::sin(ang64), 0.995, 0.0),
            vector_set(0.0, 0.0, 1.002));
        vqmd loc64 = vqm_set(q64, vector_set(0.08, 0.18, -0.04), m64);
        chain64 = vqm_mul(loc64, chain64);
    }
    vector4d probe = vector_set(1.25, -0.75, 0.5);
    vector4d w64 = vqm_mul_point3(probe, chain64);
    vector4d b64 = vqm_mul_point3(w64, vqm_inverse(chain64));
    double dx = (double)vector_get_x(b64) - 1.25;
    double dy = (double)vector_get_y(b64) + 0.75;
    double dz = (double)vector_get_z(b64) - 0.5;
    double inv64_err = std::sqrt(dx * dx + dy * dy + dz * dz);

    vector4f w32 = vqm_mul_point3(vector_set(1.25f, -0.75f, 0.5f), chain32);
    g_out_f64[0] = acc;
    g_out_f64[1] = (double)finite_cnt;
    g_out_f64[2] = inv64_err;
    g_out_f64[3] = (double)vector_get_x(w32);
    g_out_f64[4] = (double)vector_get_y(w32);
    g_out_f64[5] = (double)vector_get_z(w32);
}
