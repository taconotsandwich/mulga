#ifndef MULGA_FFI_H
#define MULGA_FFI_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { float x, y, z, w; } MgVec4f;
typedef struct { double x, y, z, w; } MgVec4d;
typedef struct { float x, y, z, w; } MgQuatf;
typedef struct { double x, y, z, w; } MgQuatd;

typedef struct { MgQuatf rotation; MgVec4f translation; } MgVqf;
typedef struct { MgQuatd rotation; MgVec4d translation; } MgVqd;

typedef struct { MgQuatf rotation; MgVec4f translation_scale; } MgVqsf;
typedef struct { MgQuatd rotation; MgVec4d translation_scale; } MgVqsd;

typedef struct { MgQuatf rotation; MgVec4f translation; MgVec4f scale; } MgVqvf;
typedef struct { MgQuatd rotation; MgVec4d translation; MgVec4d scale; } MgVqvd;

typedef struct {
    MgQuatf rotation;
    MgVec4f translation_m22;
    MgVec4f x_axis_m20;
    MgVec4f y_axis_m21;
} MgVqmf;

typedef struct {
    MgQuatd rotation;
    MgVec4d translation_m22;
    MgVec4d x_axis_m20;
    MgVec4d y_axis_m21;
} MgVqmd;

typedef struct { MgVec4f x_axis, y_axis, z_axis; } MgMat3x3f;
typedef struct { MgVec4d x_axis, y_axis, z_axis; } MgMat3x3d;

typedef struct { MgVec4f x_axis, y_axis, z_axis, w_axis; } MgMat3x4f;
typedef struct { MgVec4d x_axis, y_axis, z_axis, w_axis; } MgMat3x4d;

typedef struct { MgVec4f x_axis, y_axis, z_axis, w_axis; } MgMat4x4f;
typedef struct { MgVec4d x_axis, y_axis, z_axis, w_axis; } MgMat4x4d;

// Scalar & Angle C bindings
float  mg_scalarf_eerp(float start, float end, float alpha);
double mg_scalard_eerp(double start, double end, double alpha);
float  mg_scalarf_round_symmetric(float v);
double mg_scalard_round_symmetric(double v);
float  mg_scalarf_sqrt_reciprocal(float v);
double mg_scalard_sqrt_reciprocal(double v);
void   mg_scalarf_sincos(float rad, float* out_sin, float* out_cos);
void   mg_scalard_sincos(double rad, double* out_sin, double* out_cos);
float  mg_scalarf_mul_add(float a, float b, float c);
double mg_scalard_mul_add(double a, double b, double c);
float  mg_scalarf_neg_mul_sub(float a, float b, float minuend);
double mg_scalard_neg_mul_sub(double a, double b, double minuend);
float  mg_scalarf_deg_to_rad(float deg);
float  mg_scalarf_rad_to_deg(float rad);
double mg_scalard_deg_to_rad(double deg);
double mg_scalard_rad_to_deg(double rad);

// Packing & Quaternion C bindings
MgQuatf mg_quatf_ensure_positive_w(MgQuatf q);
MgQuatd mg_quatd_ensure_positive_w(MgQuatd q);
MgQuatf mg_quatf_from_positive_w(MgVec4f v);
MgQuatd mg_quatd_from_positive_w(MgVec4d v);
void    mg_vector_pack_half(MgVec4f input, uint16_t* out4);
MgVec4f mg_vector_unpack_half(const uint16_t* in4);
uint32_t mg_quatf_pack_smallest3_u32(MgQuatf q);
MgQuatf  mg_quatf_unpack_smallest3_u32(uint32_t packed);

MgQuatf mg_quatf_mul(MgQuatf lhs, MgQuatf rhs);
MgQuatd mg_quatd_mul(MgQuatd lhs, MgQuatd rhs);
MgVec4f mg_quatf_mul_vector3(MgVec4f v, MgQuatf q);
MgVec4d mg_quatd_mul_vector3(MgVec4d v, MgQuatd q);
MgQuatf mg_quatf_conjugate(MgQuatf q);
MgQuatd mg_quatd_conjugate(MgQuatd q);
MgQuatf mg_quatf_normalize(MgQuatf q);
MgQuatd mg_quatd_normalize(MgQuatd q);
MgQuatf mg_quatf_lerp(MgQuatf start, MgQuatf end, float alpha);
MgQuatd mg_quatd_lerp(MgQuatd start, MgQuatd end, double alpha);
MgQuatf mg_quatf_slerp(MgQuatf start, MgQuatf end, float alpha);
MgQuatd mg_quatd_slerp(MgQuatd start, MgQuatd end, double alpha);
MgQuatf mg_quatf_rotation_log(MgQuatf q);
MgQuatd mg_quatd_rotation_log(MgQuatd q);
MgQuatf mg_quatf_rotation_exp(MgQuatf q);
MgQuatd mg_quatd_rotation_exp(MgQuatd q);
MgQuatf mg_quatf_from_euler(float pitch, float yaw, float roll);
MgQuatd mg_quatd_from_euler(double pitch, double yaw, double roll);

// VQ (Rigid SE(3)) C bindings (RTM row-vector convention: mul(local, parent))
MgVqf     mg_vqf_cast_from_d(MgVqd input);
MgVqd     mg_vqd_cast_from_f(MgVqf input);
MgVqf     mg_vqf_from_mat3x3(MgMat3x3f m);
MgVqd     mg_vqd_from_mat3x3(MgMat3x3d m);
MgVqf     mg_vqf_from_mat3x4(MgMat3x4f m);
MgVqd     mg_vqd_from_mat3x4(MgMat3x4d m);
MgMat3x4f mg_vqf_to_mat3x4(MgVqf vq);
MgMat3x4d mg_vqd_to_mat3x4(MgVqd vq);
MgVqf     mg_vqf_mul(MgVqf lhs_local, MgVqf rhs_parent);
MgVqd     mg_vqd_mul(MgVqd lhs_local, MgVqd rhs_parent);
MgVec4f   mg_vqf_mul_point3(MgVec4f pt, MgVqf vq);
MgVec4d   mg_vqd_mul_point3(MgVec4d pt, MgVqd vq);
MgVqf     mg_vqf_inverse(MgVqf input);
MgVqd     mg_vqd_inverse(MgVqd input);
MgVqf     mg_vqf_normalize(MgVqf input);
MgVqd     mg_vqd_normalize(MgVqd input);
MgVqf     mg_vqf_lerp(MgVqf start, MgVqf end, float alpha);
MgVqd     mg_vqd_lerp(MgVqd start, MgVqd end, double alpha);
MgVqf     mg_vqf_slerp(MgVqf start, MgVqf end, float alpha);
MgVqd     mg_vqd_slerp(MgVqd start, MgVqd end, double alpha);
bool      mg_vqf_is_finite(MgVqf input);
bool      mg_vqd_is_finite(MgVqd input);

// VQS (Similarity Group) C bindings
MgVqsf    mg_vqsf_cast_from_d(MgVqsd input);
MgVqsd    mg_vqsd_cast_from_f(MgVqsf input);
MgVqsf    mg_vqsf_from_mat3x3(MgMat3x3f m);
MgVqsd    mg_vqsd_from_mat3x3(MgMat3x3d m);
MgVqsf    mg_vqsf_from_mat3x4(MgMat3x4f m);
MgVqsd    mg_vqsd_from_mat3x4(MgMat3x4d m);
MgMat3x4f mg_vqsf_to_mat3x4(MgVqsf vqs);
MgMat3x4d mg_vqsd_to_mat3x4(MgVqsd vqs);
MgVqsf    mg_vqsf_mul(MgVqsf lhs_local, MgVqsf rhs_parent);
MgVqsd    mg_vqsd_mul(MgVqsd lhs_local, MgVqsd rhs_parent);
MgVqsf    mg_vqsf_mul_no_scale(MgVqsf lhs_local, MgVqsf rhs_parent);
MgVqsd    mg_vqsd_mul_no_scale(MgVqsd lhs_local, MgVqsd rhs_parent);
MgVec4f   mg_vqsf_mul_point3(MgVec4f pt, MgVqsf vqs);
MgVec4d   mg_vqsd_mul_point3(MgVec4d pt, MgVqsd vqs);
MgVec4f   mg_vqsf_mul_point3_no_scale(MgVec4f pt, MgVqsf vqs);
MgVec4d   mg_vqsd_mul_point3_no_scale(MgVec4d pt, MgVqsd vqs);
MgVqsf    mg_vqsf_inverse(MgVqsf input);
MgVqsd    mg_vqsd_inverse(MgVqsd input);
MgVqsf    mg_vqsf_inverse_fallback(MgVqsf input, float fallback_scale, float threshold);
MgVqsd    mg_vqsd_inverse_fallback(MgVqsd input, double fallback_scale, double threshold);
MgVqsf    mg_vqsf_inverse_no_scale(MgVqsf input);
MgVqsd    mg_vqsd_inverse_no_scale(MgVqsd input);
MgVqsf    mg_vqsf_normalize(MgVqsf input);
MgVqsd    mg_vqsd_normalize(MgVqsd input);
MgVqsf    mg_vqsf_lerp(MgVqsf start, MgVqsf end, float alpha);
MgVqsd    mg_vqsd_lerp(MgVqsd start, MgVqsd end, double alpha);
MgVqsf    mg_vqsf_lerp_no_scale(MgVqsf start, MgVqsf end, float alpha);
MgVqsd    mg_vqsd_lerp_no_scale(MgVqsd start, MgVqsd end, double alpha);
MgVqsf    mg_vqsf_slerp(MgVqsf start, MgVqsf end, float alpha);
MgVqsd    mg_vqsd_slerp(MgVqsd start, MgVqsd end, double alpha);
MgVqsf    mg_vqsf_slerp_no_scale(MgVqsf start, MgVqsf end, float alpha);
MgVqsd    mg_vqsd_slerp_no_scale(MgVqsd start, MgVqsd end, double alpha);
bool      mg_vqsf_is_finite(MgVqsf input);
bool      mg_vqsd_is_finite(MgVqsd input);

// VQV / QVV (Non-Uniform Scale) C bindings
MgVqvf    mg_vqvf_cast_from_d(MgVqvd input);
MgVqvd    mg_vqvd_cast_from_f(MgVqvf input);
MgVqvf    mg_vqvf_from_mat3x3(MgMat3x3f m);
MgVqvd    mg_vqvd_from_mat3x3(MgMat3x3d m);
MgVqvf    mg_vqvf_from_mat3x4(MgMat3x4f m);
MgVqvd    mg_vqvd_from_mat3x4(MgMat3x4d m);
MgMat3x4f mg_vqvf_to_mat3x4(MgVqvf vqv);
MgMat3x4d mg_vqvd_to_mat3x4(MgVqvd vqv);
MgVqvf    mg_vqvf_mul(MgVqvf lhs_local, MgVqvf rhs_parent);
MgVqvd    mg_vqvd_mul(MgVqvd lhs_local, MgVqvd rhs_parent);
MgVqvf    mg_vqvf_mul_no_scale(MgVqvf lhs_local, MgVqvf rhs_parent);
MgVqvd    mg_vqvd_mul_no_scale(MgVqvd lhs_local, MgVqvd rhs_parent);
MgVec4f   mg_vqvf_mul_point3(MgVec4f pt, MgVqvf vqv);
MgVec4d   mg_vqvd_mul_point3(MgVec4d pt, MgVqvd vqv);
MgVec4f   mg_vqvf_mul_point3_no_scale(MgVec4f pt, MgVqvf vqv);
MgVec4d   mg_vqvd_mul_point3_no_scale(MgVec4d pt, MgVqvd vqv);
MgVec4f   mg_vqvf_inverse_mul_point3(MgVec4f pt, MgVqvf vqv);
MgVec4d   mg_vqvd_inverse_mul_point3(MgVec4d pt, MgVqvd vqv);
MgVec4f   mg_vqvf_inverse_mul_point3_fallback(MgVec4f pt, MgVqvf vqv, MgVec4f fallback_scale, float threshold);
MgVec4d   mg_vqvd_inverse_mul_point3_fallback(MgVec4d pt, MgVqvd vqv, MgVec4d fallback_scale, double threshold);
MgVqvf    mg_vqvf_mul_inverse(MgVqvf lhs_local, MgVqvf rhs_parent);
MgVqvd    mg_vqvd_mul_inverse(MgVqvd lhs_local, MgVqvd rhs_parent);
MgVqvf    mg_vqvf_mul_inverse_fallback(MgVqvf lhs_local, MgVqvf rhs_parent, MgVec4f fallback_scale, float threshold);
MgVqvd    mg_vqvd_mul_inverse_fallback(MgVqvd lhs_local, MgVqvd rhs_parent, MgVec4d fallback_scale, double threshold);
MgVqvf    mg_vqvf_inverse_mul(MgVqvf lhs, MgVqvf rhs);
MgVqvd    mg_vqvd_inverse_mul(MgVqvd lhs, MgVqvd rhs);
MgVqvf    mg_vqvf_inverse_mul_fallback(MgVqvf lhs, MgVqvf rhs, MgVec4f fallback_scale, float threshold);
MgVqvd    mg_vqvd_inverse_mul_fallback(MgVqvd lhs, MgVqvd rhs, MgVec4d fallback_scale, double threshold);
MgVqvf    mg_vqvf_inverse(MgVqvf input);
MgVqvd    mg_vqvd_inverse(MgVqvd input);
MgVqvf    mg_vqvf_inverse_fallback(MgVqvf input, MgVec4f fallback_scale, float threshold);
MgVqvd    mg_vqvd_inverse_fallback(MgVqvd input, MgVec4d fallback_scale, double threshold);
MgVqvf    mg_vqvf_inverse_no_scale(MgVqvf input);
MgVqvd    mg_vqvd_inverse_no_scale(MgVqvd input);
MgVqvf    mg_vqvf_normalize(MgVqvf input);
MgVqvd    mg_vqvd_normalize(MgVqvd input);
MgVqvf    mg_vqvf_lerp(MgVqvf start, MgVqvf end, float alpha);
MgVqvd    mg_vqvd_lerp(MgVqvd start, MgVqvd end, double alpha);
MgVqvf    mg_vqvf_lerp_no_scale(MgVqvf start, MgVqvf end, float alpha);
MgVqvd    mg_vqvd_lerp_no_scale(MgVqvd start, MgVqvd end, double alpha);
MgVqvf    mg_vqvf_slerp(MgVqvf start, MgVqvf end, float alpha);
MgVqvd    mg_vqvd_slerp(MgVqvd start, MgVqvd end, double alpha);
MgVqvf    mg_vqvf_slerp_no_scale(MgVqvf start, MgVqvf end, float alpha);
MgVqvd    mg_vqvd_slerp_no_scale(MgVqvd start, MgVqvd end, double alpha);
bool      mg_vqvf_is_finite(MgVqvf input);
bool      mg_vqvd_is_finite(MgVqvd input);

// VQM (4-Register Scale/Shear Affine Group) C bindings
MgVqmf    mg_vqmf_identity(void);
MgVqmd    mg_vqmd_identity(void);
MgVqmf    mg_vqmf_cast_from_d(MgVqmd input);
MgVqmd    mg_vqmd_cast_from_f(MgVqmf input);
MgVqmf    mg_vqmf_set_scale(MgQuatf rot, MgVec4f trans, MgVec4f scale);
MgVqmd    mg_vqmd_set_scale(MgQuatd rot, MgVec4d trans, MgVec4d scale);
MgVqmf    mg_vqmf_set_mat3x3(MgQuatf rot, MgVec4f trans, MgMat3x3f scale_shear);
MgVqmd    mg_vqmd_set_mat3x3(MgQuatd rot, MgVec4d trans, MgMat3x3d scale_shear);
MgVqmf    mg_vqmf_from_mat3x3(MgMat3x3f m);
MgVqmd    mg_vqmd_from_mat3x3(MgMat3x3d m);
MgVqmf    mg_vqmf_from_mat3x4(MgMat3x4f m);
MgVqmd    mg_vqmd_from_mat3x4(MgMat3x4d m);
MgMat3x4f mg_vqmf_to_mat3x4(MgVqmf vqm);
MgMat3x4d mg_vqmd_to_mat3x4(MgVqmd vqm);
bool      mg_vqmf_has_identity_scale_shear(MgVqmf vqm);
bool      mg_vqmd_has_identity_scale_shear(MgVqmd vqm);
MgQuatf   mg_vqmf_get_rotation(MgVqmf vqm);
MgQuatd   mg_vqmd_get_rotation(MgVqmd vqm);
MgVqmf    mg_vqmf_set_rotation(MgVqmf vqm, MgQuatf rot);
MgVqmd    mg_vqmd_set_rotation(MgVqmd vqm, MgQuatd rot);
MgVec4f   mg_vqmf_get_translation(MgVqmf vqm);
MgVec4d   mg_vqmd_get_translation(MgVqmd vqm);
MgVqmf    mg_vqmf_set_translation(MgVqmf vqm, MgVec4f trans);
MgVqmd    mg_vqmd_set_translation(MgVqmd vqm, MgVec4d trans);
MgVec4f   mg_vqmf_get_scale(MgVqmf vqm);
MgVec4d   mg_vqmd_get_scale(MgVqmd vqm);
MgVqmf    mg_vqmf_with_scale(MgVqmf vqm, MgVec4f scale);
MgVqmd    mg_vqmd_with_scale(MgVqmd vqm, MgVec4d scale);
MgMat3x3f mg_vqmf_get_scale_shear(MgVqmf vqm);
MgMat3x3d mg_vqmd_get_scale_shear(MgVqmd vqm);
MgVqmf    mg_vqmf_with_scale_shear(MgVqmf vqm, MgMat3x3f scale_shear);
MgVqmd    mg_vqmd_with_scale_shear(MgVqmd vqm, MgMat3x3d scale_shear);
MgVqmf    mg_vqmf_add(MgVqmf lhs, MgVqmf rhs);
MgVqmd    mg_vqmd_add(MgVqmd lhs, MgVqmd rhs);
MgVqmf    mg_vqmf_mul(MgVqmf lhs_local, MgVqmf rhs_parent);
MgVqmd    mg_vqmd_mul(MgVqmd lhs_local, MgVqmd rhs_parent);
MgVqmf    mg_vqmf_mul_scalar(MgVqmf vqm, float scalar);
MgVqmd    mg_vqmd_mul_scalar(MgVqmd vqm, double scalar);
MgVec4f   mg_vqmf_mul_point3(MgVec4f pt, MgVqmf vqm);
MgVec4d   mg_vqmd_mul_point3(MgVec4d pt, MgVqmd vqm);
MgVec4f   mg_vqmf_mul_vector3(MgVec4f vec, MgVqmf vqm);
MgVec4d   mg_vqmd_mul_vector3(MgVec4d vec, MgVqmd vqm);
MgVqmf    mg_vqmf_inverse(MgVqmf input);
MgVqmd    mg_vqmd_inverse(MgVqmd input);
MgVqmf    mg_vqmf_inverse_fallback(MgVqmf input, MgVec4f fallback_scale, float threshold);
MgVqmd    mg_vqmd_inverse_fallback(MgVqmd input, MgVec4d fallback_scale, double threshold);
MgVqmf    mg_vqmf_normalize(MgVqmf input);
MgVqmd    mg_vqmd_normalize(MgVqmd input);
MgVqmf    mg_vqmf_lerp(MgVqmf start, MgVqmf end, float alpha);
MgVqmd    mg_vqmd_lerp(MgVqmd start, MgVqmd end, double alpha);
MgVqmf    mg_vqmf_slerp(MgVqmf start, MgVqmf end, float alpha);
MgVqmd    mg_vqmd_slerp(MgVqmd start, MgVqmd end, double alpha);
bool      mg_vqmf_is_finite(MgVqmf input);
bool      mg_vqmd_is_finite(MgVqmd input);

// Camera Utils C bindings (f32 & f64)
MgMat3x4f mg_cameraf_matrix_look_to(MgVec4f pos, MgVec4f dir, MgVec4f up);
MgMat3x4d mg_camerad_matrix_look_to(MgVec4d pos, MgVec4d dir, MgVec4d up);
MgMat3x4f mg_cameraf_matrix_look_at(MgVec4f pos, MgVec4f target, MgVec4f up);
MgMat3x4d mg_camerad_matrix_look_at(MgVec4d pos, MgVec4d target, MgVec4d up);
MgMat3x4f mg_cameraf_view_look_to(MgVec4f pos, MgVec4f dir, MgVec4f up);
MgMat3x4d mg_camerad_view_look_to(MgVec4d pos, MgVec4d dir, MgVec4d up);
MgMat3x4f mg_cameraf_view_look_at(MgVec4f pos, MgVec4f target, MgVec4f up);
MgMat3x4d mg_camerad_view_look_at(MgVec4d pos, MgVec4d target, MgVec4d up);
MgMat4x4f mg_cameraf_proj_perspective(float width, float height, float near_d, float far_d);
MgMat4x4d mg_camerad_proj_perspective(double width, double height, double near_d, double far_d);
MgMat4x4f mg_cameraf_proj_perspective_fov(float fov_y, float aspect, float near_d, float far_d);
MgMat4x4d mg_camerad_proj_perspective_fov(double fov_y, double aspect, double near_d, double far_d);
MgMat4x4f mg_cameraf_proj_orthographic(float width, float height, float near_d, float far_d);
MgMat4x4d mg_camerad_proj_orthographic(double width, double height, double near_d, double far_d);

#ifdef __cplusplus
}
#endif

#endif // MULGA_FFI_H
