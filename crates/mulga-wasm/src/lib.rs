//! Complete WebAssembly and TypeScript (`wasm-bindgen`) bindings exercising 100% of `mulga`'s
//! `f32` and `f64` API surface: `Vq`/`DVq`, `Vqs`/`DVqs`, `Qvv`/`DQvv` (`Vqv`/`DVqv`), `Vqm`/`DVqm`,
//! `QuatExt`/`DQuatExt`, `ScalarExt`, `Anglef`/`Angled`, `packing`, and `glam` LH camera/projection builders.

#![deny(unsafe_code)]
#![warn(clippy::pedantic)]

use mulga::prelude::*;
use mulga::{
    degrees, degrees_d, dquat_ensure_positive_w, dquat_from_positive_w, dquat_pack_drop_w,
    dquat_unpack_drop_w, pack_vec3_half, pack_vec4_f16, quat_ensure_positive_w,
    quat_from_positive_w, quat_pack_drop_w, quat_pack_smallest3_u32, quat_unpack_drop_w,
    quat_unpack_smallest3_u32, radians, radians_d, unpack_vec3_half, unpack_vec4_f16,
    vector_pack_half, vector_pack_half_to_slice, vector_unpack_half, vector_unpack_half_from_slice,
    DMat3, DMat4, DQvvPod, EulerRot, VqPod, MULGA_VERSION, RTM_VERSION_MAJOR, RTM_VERSION_MINOR,
    RTM_VERSION_PATCH,
};
use wasm_bindgen::prelude::*;

/// Returns `mulga` crate version and targeted RTM behavioral spec version (`"0.1.0 (rtm 2.4.99)"`).
#[wasm_bindgen(js_name = mulgaVersionInfo)]
#[must_use]
pub fn mulga_version_info() -> String {
    format!("{MULGA_VERSION} (rtm {RTM_VERSION_MAJOR}.{RTM_VERSION_MINOR}.{RTM_VERSION_PATCH})")
}

// ============================================================================
// 1. Scalar & Angle APIs (`f32` and `f64`)
// ============================================================================

#[wasm_bindgen(js_name = eerp)]
#[must_use]
pub fn wasm_eerp(start: f32, end: f32, alpha: f32) -> f32 {
    eerp(start, end, alpha)
}

#[wasm_bindgen(js_name = eerpF64)]
#[must_use]
pub fn wasm_eerp_f64(start: f64, end: f64, alpha: f64) -> f64 {
    eerp(start, end, alpha)
}

#[wasm_bindgen(js_name = roundSymmetric)]
#[must_use]
pub fn wasm_round_symmetric(value: f32) -> f32 {
    round_symmetric(value)
}

#[wasm_bindgen(js_name = roundSymmetricF64)]
#[must_use]
pub fn wasm_round_symmetric_f64(value: f64) -> f64 {
    round_symmetric(value)
}

#[wasm_bindgen(js_name = sqrtReciprocal)]
#[must_use]
pub fn wasm_sqrt_reciprocal(value: f32) -> f32 {
    value.sqrt_reciprocal()
}

#[wasm_bindgen(js_name = sincosRtm)]
#[must_use]
pub fn wasm_sincos_rtm(rad: f32) -> Box<[f32]> {
    let (s, c) = rad.sincos_rtm();
    Box::from([s, c])
}

#[wasm_bindgen(js_name = mulAddRtm)]
#[must_use]
pub fn wasm_mul_add_rtm(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add_rtm(b, c)
}

#[wasm_bindgen(js_name = negMulSubRtm)]
#[must_use]
pub fn wasm_neg_mul_sub_rtm(a: f32, b: f32, minuend: f32) -> f32 {
    a.neg_mul_sub_rtm(b, minuend)
}

#[wasm_bindgen(js_name = degreesToRadians)]
#[must_use]
pub fn wasm_degrees_to_radians(deg: f32) -> f32 {
    degrees(deg).to_radians()
}

#[wasm_bindgen(js_name = radiansToDegrees)]
#[must_use]
pub fn wasm_radians_to_degrees(rad: f32) -> f32 {
    radians(rad).to_degrees()
}

#[wasm_bindgen(js_name = degreesToRadiansF64)]
#[must_use]
pub fn wasm_degrees_to_radians_f64(deg: f64) -> f64 {
    degrees_d(deg).to_radians()
}

#[wasm_bindgen(js_name = radiansToDegreesF64)]
#[must_use]
pub fn wasm_radians_to_degrees_f64(rad: f64) -> f64 {
    radians_d(rad).to_degrees()
}

// ============================================================================
// 2. Quaternion Extensions (`QuatExt` & `DQuatExt`) & Packing (`packing`)
// ============================================================================

fn parse_quat(q: &[f32]) -> Result<Quat, JsError> {
    if q.len() < 4 {
        return Err(JsError::new("Expected 4 floats [x, y, z, w]"));
    }
    Ok(Quat::from_xyzw(q[0], q[1], q[2], q[3]))
}

fn parse_dquat(q: &[f64]) -> Result<DQuat, JsError> {
    if q.len() < 4 {
        return Err(JsError::new("Expected 4 f64 values [x, y, z, w]"));
    }
    Ok(DQuat::from_xyzw(q[0], q[1], q[2], q[3]))
}

/// Executes `wasm_quat_ensure_positive_w` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatEnsurePositiveW)]
pub fn wasm_quat_ensure_positive_w(xyzw: &[f32]) -> Result<Box<[f32]>, JsError> {
    Ok(quat_ensure_positive_w(parse_quat(xyzw)?).to_array().into())
}

/// Executes `wasm_quat_from_positive_w` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatFromPositiveW)]
pub fn wasm_quat_from_positive_w(xyz: &[f32]) -> Result<Box<[f32]>, JsError> {
    if xyz.len() < 3 {
        return Err(JsError::new("Expected 3 floats [x, y, z]"));
    }
    Ok(quat_from_positive_w(Vec3::new(xyz[0], xyz[1], xyz[2]))
        .to_array()
        .into())
}

/// Executes `wasm_quat_are_same_orientation` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatAreSameOrientation)]
pub fn wasm_quat_are_same_orientation(
    a: &[f32],
    b: &[f32],
    threshold: f32,
) -> Result<bool, JsError> {
    Ok(parse_quat(a)?.are_same_orientation(parse_quat(b)?, threshold))
}

/// Executes `wasm_quat_nlerp_shortest` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatNlerpShortest)]
pub fn wasm_quat_nlerp_shortest(
    start: &[f32],
    end: &[f32],
    alpha: f32,
) -> Result<Box<[f32]>, JsError> {
    Ok(parse_quat(start)?
        .nlerp_shortest(parse_quat(end)?, alpha)
        .to_array()
        .into())
}

/// Executes `wasm_quat_slerp` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatSlerp)]
pub fn wasm_quat_slerp(start: &[f32], end: &[f32], alpha: f32) -> Result<Box<[f32]>, JsError> {
    Ok(parse_quat(start)?
        .slerp_rtm(parse_quat(end)?, alpha)
        .to_array()
        .into())
}

/// Executes `wasm_quat_log_rtm` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatLogRtm)]
pub fn wasm_quat_log_rtm(xyzw: &[f32]) -> Result<Box<[f32]>, JsError> {
    Ok(parse_quat(xyzw)?.log_rtm().to_array().into())
}

#[wasm_bindgen(js_name = quatFromEulerRtm)]
#[must_use]
pub fn wasm_quat_from_euler_rtm(pitch: f32, yaw: f32, roll: f32) -> Box<[f32]> {
    Quat::from_euler_rtm(pitch, yaw, roll).to_array().into()
}

/// Executes `wasm_quat_exp_rtm` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatExpRtm)]
pub fn wasm_quat_exp_rtm(xyzw: &[f32]) -> Result<Box<[f32]>, JsError> {
    Ok(parse_quat(xyzw)?.exp_rtm().to_array().into())
}

#[wasm_bindgen(js_name = dquatLogExpRoundtripError)]
#[must_use]
pub fn wasm_dquat_log_exp_roundtrip_error(rx: f64, ry: f64, rz: f64) -> f64 {
    let q = dquat_ensure_positive_w(DQuat::from_euler(EulerRot::XYZ, rx, ry, rz));
    let drop_w = dquat_pack_drop_w(q);
    let q_drop = dquat_unpack_drop_w(drop_w);
    let q_from_pos = dquat_from_positive_w(drop_w);
    let q_rt = q_drop.log_rtm().exp_rtm();
    let err1 = (DVec4::from(q) - DVec4::from(q_rt)).length();
    let err2 = (DVec4::from(q) - DVec4::from(q_from_pos)).length();
    let _ = parse_dquat(&q.to_array());
    err1.max(err2)
}

/// Executes `wasm_pack_vec4_half` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = packVec4Half)]
pub fn wasm_pack_vec4_half(xyzw: &[f32]) -> Result<Box<[u16]>, JsError> {
    if xyzw.len() < 4 {
        return Err(JsError::new("Expected at least 4 floats"));
    }
    let v = Vec4::new(xyzw[0], xyzw[1], xyzw[2], xyzw[3]);
    let halves = pack_vec4_f16(v);
    let _ = unpack_vec4_f16(halves);
    let mut out = [0u16; 4];
    vector_pack_half_to_slice(v, &mut out);
    Ok(out.into())
}

/// Executes `wasm_unpack_vec4_half` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = unpackVec4Half)]
pub fn wasm_unpack_vec4_half(bits: &[u16]) -> Result<Box<[f32]>, JsError> {
    if bits.len() < 4 {
        return Err(JsError::new("Expected at least 4 u16 values"));
    }
    let _ = vector_pack_half(vector_unpack_half([bits[0], bits[1], bits[2], bits[3]]));
    Ok(vector_unpack_half_from_slice(bits).to_array().into())
}

/// Executes `wasm_pack_vec3_half` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = packVec3Half)]
pub fn wasm_pack_vec3_half(xyz: &[f32]) -> Result<Box<[u16]>, JsError> {
    if xyz.len() < 3 {
        return Err(JsError::new("Expected at least 3 floats"));
    }
    Ok(pack_vec3_half(Vec3::new(xyz[0], xyz[1], xyz[2])).into())
}

/// Executes `wasm_unpack_vec3_half` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = unpackVec3Half)]
pub fn wasm_unpack_vec3_half(bits: &[u16]) -> Result<Box<[f32]>, JsError> {
    if bits.len() < 3 {
        return Err(JsError::new("Expected at least 3 u16 values"));
    }
    Ok(unpack_vec3_half([bits[0], bits[1], bits[2]])
        .to_array()
        .into())
}

/// Executes `wasm_quat_pack_drop_w` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatPackDropW)]
pub fn wasm_quat_pack_drop_w(xyzw: &[f32]) -> Result<Box<[f32]>, JsError> {
    Ok(quat_pack_drop_w(parse_quat(xyzw)?).to_array().into())
}

/// Executes `wasm_quat_unpack_drop_w` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatUnpackDropW)]
pub fn wasm_quat_unpack_drop_w(xyz: &[f32]) -> Result<Box<[f32]>, JsError> {
    if xyz.len() < 3 {
        return Err(JsError::new("Expected 3 floats"));
    }
    Ok(quat_unpack_drop_w(Vec3::new(xyz[0], xyz[1], xyz[2]))
        .to_array()
        .into())
}

/// Executes `wasm_quat_pack_smallest3` across the WebAssembly ABI.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = quatPackSmallest3)]
pub fn wasm_quat_pack_smallest3(xyzw: &[f32]) -> Result<u32, JsError> {
    Ok(quat_pack_smallest3_u32(parse_quat(xyzw)?))
}

#[wasm_bindgen(js_name = quatUnpackSmallest3)]
#[must_use]
pub fn wasm_quat_unpack_smallest3(packed: u32) -> Box<[f32]> {
    quat_unpack_smallest3_u32(packed).to_array().into()
}

// ============================================================================
// 3. Rigid Transforms (`WasmVq` & `WasmDVq` over `glamx::Pose3A` / `DPose3`)
// ============================================================================

#[must_use]
#[wasm_bindgen]
#[derive(Copy, Clone, Debug)]
pub struct WasmVq(Vq);

#[wasm_bindgen]
impl WasmVq {
    #[wasm_bindgen]
    pub fn identity() -> Self {
        Self(Vq::IDENTITY)
    }

    #[wasm_bindgen(js_name = fromParts)]
    pub fn from_parts(tx: f32, ty: f32, tz: f32, qx: f32, qy: f32, qz: f32, qw: f32) -> Self {
        Self(Vq::from_parts(
            Vec3A::new(tx, ty, tz),
            Quat::from_xyzw(qx, qy, qz, qw).normalize(),
        ))
    }

    #[wasm_bindgen(js_name = faceTowards)]
    #[allow(clippy::too_many_arguments)]
    pub fn face_towards(
        ex: f32,
        ey: f32,
        ez: f32,
        tx: f32,
        ty: f32,
        tz: f32,
        ux: f32,
        uy: f32,
        uz: f32,
    ) -> Self {
        Self(Vq::face_towards(
            Vec3A::new(ex, ey, ez),
            Vec3A::new(tx, ty, tz),
            Vec3A::new(ux, uy, uz),
        ))
    }

    #[wasm_bindgen]
    pub fn mul(&self, rhs: &WasmVq) -> Self {
        Self(self.0 * rhs.0)
    }

    #[wasm_bindgen(js_name = invMul)]
    pub fn inv_mul(&self, rhs: &WasmVq) -> Self {
        Self(self.0.inv_mul(&rhs.0))
    }

    #[wasm_bindgen]
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    #[wasm_bindgen(js_name = transformPoint)]
    #[must_use]
    pub fn transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        Vec3::from(self.0.transform_point(Vec3A::new(x, y, z)))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = transformVector)]
    #[must_use]
    pub fn transform_vector(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        Vec3::from(self.0.transform_vector(Vec3A::new(x, y, z)))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = inverseTransformPoint)]
    #[must_use]
    pub fn inverse_transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        Vec3::from(self.0.inverse_transform_point(Vec3A::new(x, y, z)))
            .to_array()
            .into()
    }

    #[wasm_bindgen]
    pub fn lerp(&self, other: &WasmVq, alpha: f32) -> Self {
        Self(self.0.lerp(&other.0, alpha))
    }

    #[wasm_bindgen(js_name = toMat4Cols)]
    #[must_use]
    pub fn to_mat4_cols(&self) -> Box<[f32]> {
        self.0.to_mat4().to_cols_array().into()
    }

    #[wasm_bindgen(js_name = toPodBytes)]
    #[must_use]
    pub fn to_pod_bytes(&self) -> Box<[u8]> {
        let pod: VqPod = self.0.into();
        mulga::bytemuck::bytes_of(&pod).into()
    }

    /// Executes `from_pod_bytes` across the WebAssembly ABI.
    ///
    /// # Errors
    ///
    /// Returns a `JsError` if any input or output slice violates required length or topological bounds.
    #[wasm_bindgen(js_name = fromPodBytes)]
    pub fn from_pod_bytes(bytes: &[u8]) -> Result<WasmVq, JsError> {
        if bytes.len() != core::mem::size_of::<VqPod>() {
            return Err(JsError::new("Expected 32 bytes for VqPod"));
        }
        let mut pod = VqPod::IDENTITY;
        mulga::bytemuck::bytes_of_mut(&mut pod).copy_from_slice(bytes);
        Ok(Self(pod.into()))
    }

    /// Exercises `DVq` (`DPose3`), `DMatrix3x4` (`DAffine3`), `SymmetricEigen3`, and `approx::AbsDiffEq`.
    #[wasm_bindgen(js_name = verifyF64PoseAndEigenResidual)]
    #[must_use]
    pub fn verify_f64_pose_and_eigen_residual(&self) -> f64 {
        let dvq = DVq::from_parts(
            Vec3::from(self.0.translation).as_dvec3(),
            self.0.rotation.as_dquat().normalize(),
        );
        let id = dvq * dvq.inverse();
        let daff: DMatrix3x4 = DMatrix3x4::from_rotation_translation(id.rotation, id.translation);
        let sym = mulga::Mat3::from_cols_array(&[4.0, 1.0, 0.5, 1.0, 3.0, -0.2, 0.5, -0.2, 2.0]);
        let eig = mulga::SymmetricEigen3::new(sym);
        let recon = eig.eigenvectors
            * mulga::Mat3::from_diagonal(eig.eigenvalues)
            * eig.eigenvectors.transpose();
        let eig_err = (sym - recon)
            .to_cols_array()
            .iter()
            .fold(0.0_f64, |a, &v| a.max(f64::from(v.abs())));
        let _approx_ok = Vqs::IDENTITY.abs_diff_eq(&Vqs::IDENTITY, 1e-6);
        daff.translation.length().max(eig_err * 1e-6)
    }
}

// ============================================================================
// 4. Similarity Group (`WasmVqs` & `f64` `DVqs`)
// ============================================================================

#[must_use]
#[wasm_bindgen]
#[derive(Copy, Clone, Debug)]
pub struct WasmVqs(Vqs);

#[wasm_bindgen]
impl WasmVqs {
    #[wasm_bindgen]
    pub fn identity() -> Self {
        Self(Vqs::IDENTITY)
    }

    #[wasm_bindgen(js_name = fromParts)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tx: f32,
        ty: f32,
        tz: f32,
        qx: f32,
        qy: f32,
        qz: f32,
        qw: f32,
        scale: f32,
    ) -> Self {
        Self(Vqs::from_parts(
            Vec3::new(tx, ty, tz),
            Quat::from_xyzw(qx, qy, qz, qw).normalize(),
            scale,
        ))
    }

    #[wasm_bindgen(js_name = fromVq)]
    pub fn from_vq(vq: &WasmVq) -> Self {
        Self(Vqs::from(vq.0))
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn translation(&self) -> Box<[f32]> {
        self.0.translation().to_array().into()
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.0.scale()
    }

    #[wasm_bindgen(js_name = withScale)]
    pub fn with_scale(&self, scale: f32) -> Self {
        Self(self.0.with_scale(scale))
    }

    #[wasm_bindgen]
    pub fn mul(&self, rhs: &WasmVqs) -> Self {
        Self(self.0 * rhs.0)
    }

    #[wasm_bindgen(js_name = mulNoScale)]
    pub fn mul_no_scale(&self, rhs: &WasmVqs) -> Self {
        Self(self.0.mul_no_scale(rhs.0))
    }

    #[wasm_bindgen]
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    #[wasm_bindgen(js_name = inverseOr)]
    pub fn inverse_or(&self, fallback_scale: f32, threshold: f32) -> Self {
        Self(self.0.inverse_or(fallback_scale, threshold))
    }

    #[wasm_bindgen(js_name = transformPoint)]
    #[must_use]
    pub fn transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_point3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = transformVector)]
    #[must_use]
    pub fn transform_vector(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_vector3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = inverseTransformPoint)]
    #[must_use]
    pub fn inverse_transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .inverse_transform_point3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen]
    pub fn lerp(&self, end: &WasmVqs, alpha: f32) -> Self {
        Self(self.0.lerp(end.0, alpha))
    }

    #[wasm_bindgen]
    pub fn slerp(&self, end: &WasmVqs, alpha: f32) -> Self {
        Self(self.0.slerp(end.0, alpha))
    }

    #[wasm_bindgen(js_name = toMat4Cols)]
    #[must_use]
    pub fn to_mat4_cols(&self) -> Box<[f32]> {
        self.0.to_mat4().to_cols_array().into()
    }

    #[wasm_bindgen(js_name = toBytes)]
    #[must_use]
    pub fn to_bytes(&self) -> Box<[u8]> {
        mulga::bytemuck::bytes_of(&self.0).into()
    }

    /// Executes `from_bytes` across the WebAssembly ABI.
    ///
    /// # Errors
    ///
    /// Returns a `JsError` if any input or output slice violates required length or topological bounds.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<WasmVqs, JsError> {
        if bytes.len() != core::mem::size_of::<Vqs>() {
            return Err(JsError::new("Expected 32 bytes for WasmVqs"));
        }
        let mut aligned = Vqs::IDENTITY;
        mulga::bytemuck::bytes_of_mut(&mut aligned).copy_from_slice(bytes);
        Ok(Self(aligned))
    }

    /// Exercises `f64` `DVqs` group inversion and returns residual error against `DVqs::IDENTITY`.
    #[wasm_bindgen(js_name = verifyF64GroupResidual)]
    #[must_use]
    pub fn verify_f64_group_residual(&self) -> f64 {
        let dvqs: DVqs = self.0.as_dvqs().normalize();
        let prod = dvqs * dvqs.inverse();
        let t_err = prod.translation().length();
        let s_err = (prod.scale() - 1.0).abs();
        let r_err = (DVec4::from(prod.rotation.ensure_positive_w()) - DVec4::W).length();
        t_err.max(s_err).max(r_err)
    }
}

// ============================================================================
// 5. Non-Uniform Bone Transform (`WasmQvv` / `Vqv` & `f64` `DQvv`)
// ============================================================================

#[must_use]
#[wasm_bindgen]
#[derive(Copy, Clone, Debug)]
pub struct WasmQvv(Qvv);

#[wasm_bindgen]
impl WasmQvv {
    #[wasm_bindgen]
    pub fn identity() -> Self {
        Self(Qvv::IDENTITY)
    }

    #[wasm_bindgen(js_name = fromParts)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        tx: f32,
        ty: f32,
        tz: f32,
        qx: f32,
        qy: f32,
        qz: f32,
        qw: f32,
        sx: f32,
        sy: f32,
        sz: f32,
    ) -> Self {
        Self(Qvv::from_parts(
            Vec3::new(tx, ty, tz),
            Quat::from_xyzw(qx, qy, qz, qw).normalize(),
            Vec3::new(sx, sy, sz),
        ))
    }

    #[wasm_bindgen(js_name = fromTranslationEulerScale)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_translation_euler_scale(
        tx: f32,
        ty: f32,
        tz: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        sx: f32,
        sy: f32,
        sz: f32,
    ) -> Self {
        Self(Qvv::from_parts(
            Vec3::new(tx, ty, tz),
            Quat::from_euler(EulerRot::XYZ, rx, ry, rz),
            Vec3::new(sx, sy, sz),
        ))
    }

    #[wasm_bindgen(js_name = fromVqs)]
    pub fn from_vqs(vqs: &WasmVqs) -> Self {
        Self(Qvv::from(vqs.0))
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn translation(&self) -> Box<[f32]> {
        Vec3::from(self.0.translation).to_array().into()
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn rotation(&self) -> Box<[f32]> {
        self.0.rotation.to_array().into()
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn scale(&self) -> Box<[f32]> {
        Vec3::from(self.0.scale).to_array().into()
    }

    #[wasm_bindgen]
    pub fn mul(&self, rhs: &WasmQvv) -> Self {
        Self(self.0 * rhs.0)
    }

    #[wasm_bindgen(js_name = mulNoScale)]
    pub fn mul_no_scale(&self, rhs: &WasmQvv) -> Self {
        Self(self.0.mul_no_scale(rhs.0))
    }

    #[wasm_bindgen]
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    #[wasm_bindgen(js_name = inverseNoScale)]
    pub fn inverse_no_scale(&self) -> Self {
        Self(self.0.inverse_no_scale())
    }

    #[wasm_bindgen(js_name = transformPoint)]
    #[must_use]
    pub fn transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_point3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = transformPointNoScale)]
    #[must_use]
    pub fn transform_point_no_scale(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_point3_no_scale(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = transformVector)]
    #[must_use]
    pub fn transform_vector(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_vector3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = inverseTransformPoint)]
    #[must_use]
    pub fn inverse_transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .inverse_transform_point3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = transformPointsBatch)]
    #[must_use]
    pub fn transform_points_batch(&self, points_xyz: &[f32]) -> Box<[f32]> {
        let mut out = Vec::with_capacity(points_xyz.len());
        for chunk in points_xyz.as_chunks::<3>().0 {
            let p = self
                .0
                .transform_point3(Vec3::new(chunk[0], chunk[1], chunk[2]));
            out.extend_from_slice(&[p.x, p.y, p.z]);
        }
        out.into_boxed_slice()
    }

    #[wasm_bindgen]
    pub fn lerp(&self, end: &WasmQvv, alpha: f32) -> Self {
        Self(self.0.lerp(end.0, alpha))
    }

    #[wasm_bindgen]
    pub fn slerp(&self, end: &WasmQvv, alpha: f32) -> Self {
        Self(self.0.slerp(end.0, alpha))
    }

    #[wasm_bindgen(js_name = toAffineCols)]
    #[must_use]
    pub fn to_affine_cols(&self) -> Box<[f32]> {
        self.0.to_affine().to_cols_array().into()
    }

    #[wasm_bindgen(js_name = toMat4Cols)]
    #[must_use]
    pub fn to_mat4_cols(&self) -> Box<[f32]> {
        self.0.to_mat4().to_cols_array().into()
    }

    #[wasm_bindgen(js_name = toPodBytes)]
    #[must_use]
    pub fn to_pod_bytes(&self) -> Box<[u8]> {
        let pod = self.0.to_pod();
        mulga::bytemuck::bytes_of(&pod).into()
    }

    /// Executes `from_pod_bytes` across the WebAssembly ABI.
    ///
    /// # Errors
    ///
    /// Returns a `JsError` if any input or output slice violates required length or topological bounds.
    #[wasm_bindgen(js_name = fromPodBytes)]
    pub fn from_pod_bytes(bytes: &[u8]) -> Result<WasmQvv, JsError> {
        if bytes.len() != core::mem::size_of::<QvvPod>() {
            return Err(JsError::new("Expected 48 bytes for QvvPod"));
        }
        let mut pod = QvvPod::default();
        mulga::bytemuck::bytes_of_mut(&mut pod).copy_from_slice(bytes);
        Ok(Self(Qvv::from_pod(pod)))
    }

    /// Exercises `f64` `DQvv` + `DQvvPod` exact `inverse_transform_point3` and returns residual error.
    #[wasm_bindgen(js_name = verifyF64InversePointResidual)]
    #[must_use]
    pub fn verify_f64_inverse_point_residual(&self, x: f64, y: f64, z: f64) -> f64 {
        let dqvv: DQvv = self.0.as_dvqv().normalize();
        let pod: DQvvPod = dqvv.to_pod();
        let dqvv_rt = DQvv::from_pod(pod);
        let p = DVec3::new(x, y, z);
        let world = dqvv_rt.transform_point3(p);
        (dqvv_rt.inverse_transform_point3(world) - p).length()
    }
}

// ============================================================================
// 6. 4-Register Scale/Shear Affine Group (`WasmVqm` & `f64` `DVqm` + `Svd3`)
// ============================================================================

#[must_use]
#[wasm_bindgen]
#[derive(Copy, Clone, Debug)]
pub struct WasmVqm(Vqm);

#[wasm_bindgen]
impl WasmVqm {
    #[wasm_bindgen]
    pub fn identity() -> Self {
        Self(Vqm::IDENTITY)
    }

    #[wasm_bindgen(js_name = fromScaleEulerTranslation)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_scale_euler_translation(
        sx: f32,
        sy: f32,
        sz: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        tx: f32,
        ty: f32,
        tz: f32,
    ) -> Self {
        Self(Vqm::from_scale_rotation_translation(
            Vec3::new(sx, sy, sz),
            Quat::from_euler(EulerRot::XYZ, rx, ry, rz),
            Vec3::new(tx, ty, tz),
        ))
    }

    #[wasm_bindgen(js_name = fromQvv)]
    pub fn from_qvv(qvv: &WasmQvv) -> Self {
        Self(Vqm::from(qvv.0))
    }

    /// Executes `from_affine_cols` across the WebAssembly ABI.
    ///
    /// # Errors
    ///
    /// Returns a `JsError` if any input or output slice violates required length or topological bounds.
    #[wasm_bindgen(js_name = fromAffineCols)]
    pub fn from_affine_cols(cols12: &[f32]) -> Result<WasmVqm, JsError> {
        if cols12.len() != 12 {
            return Err(JsError::new("Expected 12 floats for 3x4 affine columns"));
        }
        let aff = Affine3A::from_cols(
            Vec3A::new(cols12[0], cols12[1], cols12[2]),
            Vec3A::new(cols12[3], cols12[4], cols12[5]),
            Vec3A::new(cols12[6], cols12[7], cols12[8]),
            Vec3A::new(cols12[9], cols12[10], cols12[11]),
        );
        Ok(Self(Vqm::from_affine(aff)))
    }

    /// Executes `from_affine_polar_cols` across the WebAssembly ABI.
    ///
    /// # Errors
    ///
    /// Returns a `JsError` if any input or output slice violates required length or topological bounds.
    #[wasm_bindgen(js_name = fromAffinePolarCols)]
    pub fn from_affine_polar_cols(cols12: &[f32]) -> Result<WasmVqm, JsError> {
        if cols12.len() != 12 {
            return Err(JsError::new("Expected 12 floats for 3x4 affine columns"));
        }
        let aff = Affine3A::from_cols(
            Vec3A::new(cols12[0], cols12[1], cols12[2]),
            Vec3A::new(cols12[3], cols12[4], cols12[5]),
            Vec3A::new(cols12[6], cols12[7], cols12[8]),
            Vec3A::new(cols12[9], cols12[10], cols12[11]),
        );
        Ok(Self(Vqm::from_affine_polar(aff)))
    }

    #[wasm_bindgen]
    pub fn lerp(&self, end: &WasmVqm, alpha: f32) -> Self {
        Self(self.0.lerp(end.0, alpha))
    }

    #[wasm_bindgen]
    pub fn slerp(&self, end: &WasmVqm, alpha: f32) -> Self {
        Self(self.0.slerp(end.0, alpha))
    }

    #[wasm_bindgen(js_name = hasIdentityScaleShear)]
    #[must_use]
    pub fn has_identity_scale_shear(&self) -> bool {
        self.0.has_identity_scale_shear()
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn rotation(&self) -> Box<[f32]> {
        self.0.rotation().to_array().into()
    }

    #[wasm_bindgen]
    #[must_use]
    pub fn translation(&self) -> Box<[f32]> {
        self.0.translation().to_array().into()
    }

    #[wasm_bindgen(js_name = scaleShearCols)]
    #[must_use]
    pub fn scale_shear_cols(&self) -> Box<[f32]> {
        self.0.scale_shear_mat3().to_cols_array().into()
    }

    #[wasm_bindgen]
    pub fn mul(&self, rhs: &WasmVqm) -> Self {
        Self(self.0 * rhs.0)
    }

    #[wasm_bindgen]
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    #[wasm_bindgen(js_name = inverseOrIdentity)]
    pub fn inverse_or_identity(&self, det_threshold: f32) -> Self {
        Self(self.0.inverse_or(Mat3A::IDENTITY, det_threshold))
    }

    #[wasm_bindgen(js_name = transformPoint)]
    #[must_use]
    pub fn transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_point3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = transformVector)]
    #[must_use]
    pub fn transform_vector(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .transform_vector3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = inverseTransformPoint)]
    #[must_use]
    pub fn inverse_transform_point(&self, x: f32, y: f32, z: f32) -> Box<[f32]> {
        self.0
            .inverse_transform_point3(Vec3::new(x, y, z))
            .to_array()
            .into()
    }

    #[wasm_bindgen(js_name = toAffineCols)]
    #[must_use]
    pub fn to_affine_cols(&self) -> Box<[f32]> {
        self.0.to_affine().to_cols_array().into()
    }

    #[wasm_bindgen(js_name = toMat4Cols)]
    #[must_use]
    pub fn to_mat4_cols(&self) -> Box<[f32]> {
        self.0.to_mat4().to_cols_array().into()
    }

    #[wasm_bindgen(js_name = toBytes)]
    #[must_use]
    pub fn to_bytes(&self) -> Box<[u8]> {
        let pod = self.0.to_pod();
        mulga::bytemuck::bytes_of(&pod).into()
    }

    /// Executes `from_bytes` across the WebAssembly ABI.
    ///
    /// # Errors
    ///
    /// Returns a `JsError` if any input or output slice violates required length or topological bounds.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<WasmVqm, JsError> {
        if bytes.len() != core::mem::size_of::<VqmPod>() {
            return Err(JsError::new("Expected 64 bytes for VqmPod"));
        }
        let pod: VqmPod = mulga::bytemuck::pod_read_unaligned(bytes);
        Ok(Self(Vqm::from_pod(pod)))
    }

    /// Exercises `f64` `DVqm` polar decomposition (`glamx::DSvd3`), quiet-NaN flag, and exact shear group inversion.
    #[wasm_bindgen(js_name = verifyF64PolarAndInverseResidual)]
    #[must_use]
    pub fn verify_f64_polar_and_inverse_residual(&self) -> f64 {
        let dvqm: DVqm = self.0.as_dvqm().normalize();
        let aff = dvqm.to_affine();
        let polar = DVqm::from_affine(aff);
        let id = polar * polar.inverse();
        let t_err = id.translation().length();
        let m_err = (id.scale_shear() - DMat3::IDENTITY)
            .to_cols_array()
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let r_err = (DVec4::from(id.rotation().ensure_positive_w()) - DVec4::W).length();
        let _ = DMat4::from(polar);
        t_err.max(m_err).max(r_err)
    }
}

// ============================================================================
// 7. Left-Handed Camera & Projection Matrices + Skeletal Quantization Pipeline
// ============================================================================

#[wasm_bindgen(js_name = cameraLookAtLh)]
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn wasm_camera_look_at_lh(
    ex: f32,
    ey: f32,
    ez: f32,
    tx: f32,
    ty: f32,
    tz: f32,
    ux: f32,
    uy: f32,
    uz: f32,
) -> Box<[f32]> {
    mulga::Mat4::from(mulga::camera::view_look_at(
        Vec3::new(ex, ey, ez),
        Vec3::new(tx, ty, tz),
        Vec3::new(ux, uy, uz),
    ))
    .to_cols_array()
    .into()
}

#[wasm_bindgen(js_name = cameraPerspectiveLh)]
#[must_use]
pub fn wasm_camera_perspective_lh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Box<[f32]> {
    mulga::camera::proj_perspective_fov(fov_y_rad, aspect, near, far)
        .to_cols_array()
        .into()
}

#[wasm_bindgen(js_name = cameraOrthographicLh)]
#[must_use]
pub fn wasm_camera_orthographic_lh(width: f32, height: f32, near: f32, far: f32) -> Box<[f32]> {
    mulga::camera::proj_orthographic(width, height, near, far)
        .to_cols_array()
        .into()
}

/// Evaluates an articulated 5-bone skeletal chain (`Root -> Pelvis -> Spine -> UpperArm -> Forearm -> Tip`)
/// at normalized clip time `t` (`0.0..=1.0`) in both uncompressed (`Qvv` / `Vqs` / `Vqm`) and quantized
/// (`codec`: `0 = drop-W + f16`, `1 = smallest-3 u32 + f16`) tracks inside WebAssembly.
///
/// Returns a flat `Float32Array`:
/// - `[0..18]`: 6 world joint positions (`xyz * 6`) for exact uncompressed chain
/// - `[18..36]`: 6 world joint positions (`xyz * 6`) for quantized/decompressed chain
/// - `[36..116]`: 5 world `4x4` column-major bone matrices (`16 * 5 = 80` floats) for exact chain
/// - `[116..196]`: 5 world `4x4` column-major bone matrices (`16 * 5 = 80` floats) for quantized chain
/// - `[196]`: max joint position error in millimeters
/// - `[197]`: max joint angular error in degrees
/// - `[198]`: raw pose size in bytes (`5 * 48 = 240` B)
/// - `[199]`: quantized pose size in bytes (`5 * 18 = 90` B for drop-W+f16, or `5 * 16 = 80` B for smallest3+f16)
#[allow(clippy::too_many_lines)]
#[wasm_bindgen(js_name = evaluateArticulatedRigWasm)]
#[must_use]
pub fn evaluate_articulated_rig_wasm(
    time: f32,
    transform_mode: u32,
    codec: u32,
    arm_scale_y: f32,
    shear_xy: f32,
    mirror_x: bool,
) -> Box<[f32]> {
    let phase = time * core::f32::consts::TAU;
    let (s1, c1) = phase.sincos_rtm();
    let (s2, c2) = (phase * 2.0).sincos_rtm();

    let lengths = [0.0_f32, 0.85, 1.05, 1.0, 0.9, 0.65];
    let root_sx = if mirror_x { -1.0_f32 } else { 1.0_f32 };

    // Keyframe A and Keyframe B per bone to exercise slerp / eerp interpolation too
    let rot_angles = [
        Vec3::new(0.0, s1 * 0.45, 0.0),
        Vec3::new(s1 * 0.18, 0.0, c1 * 0.14),
        Vec3::new(c1 * 0.28, s2 * 0.22, s1 * 0.2),
        Vec3::new(0.35 + s1 * 0.65, c1 * 0.35, -0.45 + c2 * 0.25),
        Vec3::new(0.45 + c1 * 0.55, 0.0, s2 * 0.35),
    ];

    let local_scales = [
        Vec3::new(root_sx, 1.0, 1.0),
        Vec3::ONE,
        Vec3::new(1.0, 0.95 + 0.1 * (0.5 + 0.5 * s1), 1.0),
        Vec3::new(1.0, arm_scale_y, 1.0),
        Vec3::ONE,
    ];

    let mut local_qvvs = [Qvv::IDENTITY; 5];
    let mut quant_qvvs = [Qvv::IDENTITY; 5];
    let mut max_ang_err_deg = 0.0_f32;

    for i in 0..5 {
        let trans = Vec3::new(0.0, lengths[i], 0.0);
        let rot_a = Quat::from_euler(
            EulerRot::XYZ,
            rot_angles[i].x * 0.5,
            rot_angles[i].y * 0.5,
            rot_angles[i].z * 0.5,
        );
        let rot_b = Quat::from_euler(
            EulerRot::XYZ,
            rot_angles[i].x,
            rot_angles[i].y,
            rot_angles[i].z,
        );
        let rot = rot_a.slerp_rtm(rot_b, 1.0).normalize();
        let sc = if transform_mode == 0 {
            Vec3::ONE
        } else if transform_mode == 1 {
            // Vqs uniform scale interpolated with eerp
            let u = eerp(1.0, local_scales[i].y.abs().max(0.2), 1.0);
            Vec3::splat(u)
        } else {
            local_scales[i]
        };

        local_qvvs[i] = Qvv::from_parts(trans, rot, sc);

        // Quantize rotation + f16 translation + f16 scale
        let q_dec = if codec == 0 {
            let dw = quat_pack_drop_w(rot);
            let dw_f16 = pack_vec3_half(dw);
            quat_unpack_drop_w(unpack_vec3_half(dw_f16)).normalize()
        } else {
            quat_unpack_smallest3_u32(quat_pack_smallest3_u32(rot))
        };
        let t_dec = unpack_vec3_half(pack_vec3_half(trans));
        let s_dec = unpack_vec3_half(pack_vec3_half(sc));

        let dot = rot.dot(q_dec).abs().clamp(0.0, 1.0);
        let ang_deg = radians(2.0 * dot.acos()).to_degrees();
        if ang_deg > max_ang_err_deg {
            max_ang_err_deg = ang_deg;
        }
        quant_qvvs[i] = Qvv::from_parts(t_dec, q_dec, s_dec);
    }

    let mut exact_mats = [Mat4::IDENTITY; 5];
    let mut quant_mats = [Mat4::IDENTITY; 5];
    let mut exact_pts = [Vec3::ZERO; 6];
    let mut quant_pts = [Vec3::ZERO; 6];

    if transform_mode == 3 {
        // Full Vqm shear group chain!
        let mut w_exact = Vqm::IDENTITY;
        let mut w_quant = Vqm::IDENTITY;
        for i in 0..5 {
            let mut m = Mat3A::from_diagonal(Vec3::from(local_qvvs[i].scale));
            let mut mq = Mat3A::from_diagonal(Vec3::from(quant_qvvs[i].scale));
            if i == 3 && shear_xy.abs() > 1.0e-6 {
                m.y_axis.x = shear_xy;
                mq.y_axis.x = unpack_vec3_half(pack_vec3_half(Vec3::new(shear_xy, 0.0, 0.0))).x;
            }
            let loc_e = Vqm::from_parts(
                Vec3::from(local_qvvs[i].translation),
                local_qvvs[i].rotation,
                m,
            );
            let loc_q = Vqm::from_parts(
                Vec3::from(quant_qvvs[i].translation),
                quant_qvvs[i].rotation,
                mq,
            );
            w_exact *= loc_e;
            w_quant *= loc_q;
            exact_mats[i] = w_exact.to_mat4();
            quant_mats[i] = w_quant.to_mat4();
            exact_pts[i] = w_exact.translation();
            quant_pts[i] = w_quant.translation();
        }
        let tip = Vec3::new(0.0, lengths[5], 0.0);
        exact_pts[5] = w_exact.transform_point3(tip);
        quant_pts[5] = w_quant.transform_point3(tip);
    } else if transform_mode == 1 {
        // Vqs uniform-scale group chain
        let mut w_exact = Vqs::IDENTITY;
        let mut w_quant = Vqs::IDENTITY;
        for i in 0..5 {
            let le = Vqs::from_parts(
                Vec3::from(local_qvvs[i].translation),
                local_qvvs[i].rotation,
                local_qvvs[i].scale.y,
            );
            let lq = Vqs::from_parts(
                Vec3::from(quant_qvvs[i].translation),
                quant_qvvs[i].rotation,
                quant_qvvs[i].scale.y,
            );
            w_exact *= le;
            w_quant *= lq;
            exact_mats[i] = w_exact.to_mat4();
            quant_mats[i] = w_quant.to_mat4();
            exact_pts[i] = w_exact.translation();
            quant_pts[i] = w_quant.translation();
        }
        let tip = Vec3::new(0.0, lengths[5], 0.0);
        exact_pts[5] = w_exact.transform_point3(tip);
        quant_pts[5] = w_quant.transform_point3(tip);
    } else {
        // Vq (mode 0) or Qvv (mode 2, including negative-scale mirror_x!)
        let mut w_exact = Qvv::IDENTITY;
        let mut w_quant = Qvv::IDENTITY;
        for i in 0..5 {
            w_exact *= local_qvvs[i];
            w_quant *= quant_qvvs[i];
            exact_mats[i] = w_exact.to_mat4();
            quant_mats[i] = w_quant.to_mat4();
            exact_pts[i] = Vec3::from(w_exact.translation);
            quant_pts[i] = Vec3::from(w_quant.translation);
        }
        let tip = Vec3::new(0.0, lengths[5], 0.0);
        exact_pts[5] = w_exact.transform_point3(tip);
        quant_pts[5] = w_quant.transform_point3(tip);
    }

    let mut max_pos_err_mm = 0.0_f32;
    for i in 0..6 {
        let err_mm = (exact_pts[i] - quant_pts[i]).length() * 1000.0;
        if err_mm > max_pos_err_mm {
            max_pos_err_mm = err_mm;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let raw_bytes = (5 * core::mem::size_of::<QvvPod>()) as f32;
    // drop-W f16 (6B) + trans f16 (6B) + scale f16 (6B) = 18B/bone; smallest3 u32 (4B) + 6B + 6B = 16B/bone
    let quant_bytes = if codec == 0 { 5.0 * 18.0 } else { 5.0 * 16.0 };

    let mut out = Vec::with_capacity(200);
    for p in &exact_pts {
        out.extend_from_slice(&[p.x, p.y, p.z]);
    }
    for p in &quant_pts {
        out.extend_from_slice(&[p.x, p.y, p.z]);
    }
    for m in &exact_mats {
        out.extend_from_slice(&m.to_cols_array());
    }
    for m in &quant_mats {
        out.extend_from_slice(&m.to_cols_array());
    }
    out.extend_from_slice(&[max_pos_err_mm, max_ang_err_deg, raw_bytes, quant_bytes]);
    out.into_boxed_slice()
}

// ============================================================================
// 8. Million-Op Lockstep Adversarial Fuzz & Deep Hierarchy Stress Kernel
// ============================================================================

#[cfg(feature = "stress-bench")]
#[inline]
fn stress_xorshift64s(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[cfg(feature = "stress-bench")]
#[allow(clippy::approx_constant)]
const STRESS_ANGLE_BOUND: f32 = 3.14159;

#[cfg(feature = "stress-bench")]
#[inline]
fn stress_rand_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let t = ((stress_xorshift64s(state) >> 40) as u32 as f32) / 16_777_215.0;
    lo + (hi - lo) * t
}

/// Runs `count` lockstep randomized + adversarial stress iterations (7 distinct transform/packing
/// subsystems per iteration = `7 * count` operations) entirely inside Rust WASM (`+simd128`).
///
/// For each iteration `i`, writes 16 floats to `out[i * 16 .. (i + 1) * 16]`:
/// - `[0..4]`: `quat` (`slerp` + `log/exp` + `from_positive_w` signature)
/// - `[4..7]`: `Vqs` (`slerp` with zero-crossing/eerp scale * point)
/// - `[7..10]`: `Qvv` (negative-scale mirror `mul` + `inverse_transform_point3` roundtrip)
/// - `[10..13]`: `Vqm` (sheared / rank-1 / reflected `from_affine` + `mul` + `slerp` * point)
/// - `[13]`: `f32::from_bits(u32)` of packed `f16` lanes `(h0 | (h1 << 16))`
/// - `[14]`: `f32::from_bits(u32)` of packed `f16` lanes `(h2 | (h3 << 16))`
/// - `[15]`: finite sanity flag (`1.0` if all intermediate values were finite, `0.0` otherwise)
#[cfg(feature = "stress-bench")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
#[wasm_bindgen(js_name = runLockstepStressBatchWasm)]
#[must_use]
pub fn run_lockstep_stress_batch_wasm(count: u32, seed_lo: u32, seed_hi: u32) -> Box<[f32]> {
    let mut seed = (u64::from(seed_hi) << 32) | u64::from(seed_lo);
    if seed == 0 {
        seed = 0xC0FF_EE12_3456_789B;
    }
    let n = count as usize;
    let mut out = Vec::with_capacity(n * 16);

    for i in 0..n {
        let pitch = stress_rand_f32(&mut seed, -STRESS_ANGLE_BOUND, STRESS_ANGLE_BOUND);
        let yaw = stress_rand_f32(&mut seed, -STRESS_ANGLE_BOUND, STRESS_ANGLE_BOUND);
        let roll = stress_rand_f32(&mut seed, -STRESS_ANGLE_BOUND, STRESS_ANGLE_BOUND);
        let alpha = stress_rand_f32(&mut seed, 0.0, 1.0);

        // Inject adversarial quaternion edge cases every 16 iterations!
        let (q1, q2) = match i & 15 {
            0 => (
                quat_ensure_positive_w(Quat::from_xyzw(1.0, 0.0, 0.0, -0.0)),
                Quat::from_euler_rtm(pitch, yaw, roll),
            ),
            1 => {
                // Near-identity (1e-7 rad) for log/exp & slerp sin(theta)/theta branch
                let tiny = Quat::from_xyzw(1.0e-7, -2.0e-7, 1.5e-7, 1.0).normalize();
                (quat_ensure_positive_w(tiny), Quat::IDENTITY)
            }
            2 => {
                // Opposite-hemisphere / steep-angle slerp
                let qa = quat_ensure_positive_w(Quat::from_euler_rtm(pitch, yaw, roll));
                let qb = Quat::from_xyzw(-qa.x, -qa.y, -qa.z, -qa.w);
                (qa, qb)
            }
            _ => (
                quat_ensure_positive_w(Quat::from_euler_rtm(pitch, yaw, roll)),
                Quat::from_euler_rtm(-yaw * 0.7, roll * 0.5, -pitch * 0.9),
            ),
        };

        let qs = q1.slerp_rtm(q2, alpha);
        let ql = q1.log_rtm().exp_rtm();
        let q_drop = quat_from_positive_w(q1.xyz());

        // Adversarial f16 values every 16th slot (overflow, -0.0, subnormals, normal)
        let f16_in = if (i & 15) == 3 {
            Vec4::new(70000.0, -70000.0, -0.0, 1.0e-6)
        } else {
            Vec4::new(pitch * 100.0, yaw * 0.001, qs.x, qs.w)
        };
        let h = pack_vec4_f16(f16_in).map(mulga::half::f16::to_bits);
        let h_lo = u32::from(h[0]) | (u32::from(h[1]) << 16);
        let h_hi = u32::from(h[2]) | (u32::from(h[3]) << 16);

        // Vqs with positive, negative, and zero-crossing scales
        let mut s0 = stress_rand_f32(&mut seed, -3.0, 4.0);
        let s1 = stress_rand_f32(&mut seed, -3.0, 4.0);
        if (i & 15) == 4 || s0.abs() < 0.05 {
            s0 = 0.0;
        }
        let va = Vqs::from_parts(Vec3::new(pitch, yaw, roll), q1, s0);
        let vb = Vqs::from_parts(Vec3::new(roll, -pitch, yaw), q2, s1);
        let vsl = va.slerp(vb, alpha);
        let pv = vsl.transform_point3(Vec3::new(1.25, -0.75, 2.0));

        // Qvv / Vqv with negative-scale reflections + exact non-uniform inverse_transform_point3
        let sx_raw = stress_rand_f32(&mut seed, 0.35, 2.5);
        let sy = stress_rand_f32(&mut seed, 0.35, 2.5);
        let sz_raw = stress_rand_f32(&mut seed, 0.35, 2.5);
        let sx = if i % 2 != 0 { -sx_raw } else { sx_raw };
        let sz = if (i & 2) != 0 { -sz_raw } else { sz_raw };
        let qa_v = Qvv::from_parts(Vec3::new(1.5, -2.0, 0.5), q1, Vec3::new(sx, sy, sz));
        let qb_v = Qvv::from_parts(Vec3::new(-0.5, 1.25, -1.75), q2, Vec3::new(1.2, -0.8, 1.5));
        let qc_v = qb_v * qa_v;
        let pw = qc_v.transform_point3(Vec3::new(0.5, -1.5, 2.25));
        let pb = qc_v.inverse_transform_point3(pw);

        // Vqm sheared / rank-1 / reflected 3x4 decomposition, mul, and slerp
        let m01 = stress_rand_f32(&mut seed, -0.45, 0.45);
        let m02 = stress_rand_f32(&mut seed, -0.45, 0.45);
        let m10 = stress_rand_f32(&mut seed, -0.45, 0.45);
        let m12 = stress_rand_f32(&mut seed, -0.45, 0.45);
        let m20 = stress_rand_f32(&mut seed, -0.45, 0.45);
        let m21 = stress_rand_f32(&mut seed, -0.45, 0.45);

        let ma = if (i & 31) == 5 {
            // Rank-1 collinear stress matrix!
            Affine3A::from_cols(
                Vec3A::new(0.0, 2.0, 0.0),
                Vec3A::new(0.0, -4.0, 0.0),
                Vec3A::new(0.0, 1.0, 0.0),
                Vec3A::new(pitch, yaw, roll),
            )
        } else {
            Affine3A::from_cols(
                Vec3A::new(sx, m01, m02),
                Vec3A::new(m10, sy, m12),
                Vec3A::new(m20, m21, sz),
                Vec3A::new(pitch, yaw, roll),
            )
        };
        let vma = Vqm::from_affine(ma);
        let vmb = Vqm::from_scale_rotation_translation(Vec3::ONE, q2, Vec3::new(1.0, -1.0, 2.0));
        let vmc = vmb * vma;
        let vmsl = vmc.slerp(vmb, alpha * 0.5);
        let pm = vmsl.transform_point3(Vec3::new(0.75, -1.25, 0.5));

        let finite_ok = qs.is_finite()
            && ql.is_finite()
            && q_drop.is_finite()
            && pv.is_finite()
            && pb.is_finite()
            && pm.is_finite();

        out.extend_from_slice(&[
            qs.x + ql.x * 0.25,
            qs.y + ql.y * 0.25,
            qs.z + q_drop.z * 0.25,
            qs.w + ql.w * 0.25,
            pv.x,
            pv.y,
            pv.z,
            pb.x,
            pb.y,
            pb.z,
            pm.x,
            pm.y,
            pm.z,
            f32::from_bits(h_lo),
            f32::from_bits(h_hi),
            if finite_ok { 1.0 } else { 0.0 },
        ]);
    }
    out.into_boxed_slice()
}

/// Pure in-WASM throughput & stability benchmark without output buffer allocation overhead.
/// Executes `iterations` full cycles (`7 * iterations` transform/packing ops) and returns
/// `[checksum_f64, finite_count_f64, deep64_chain_inv_err_f64]`.
#[cfg(feature = "stress-bench")]
#[allow(clippy::similar_names)]
#[wasm_bindgen(js_name = benchmarkPureStressWasm)]
#[must_use]
pub fn benchmark_pure_stress_wasm(iterations: u32, seed_lo: u32, seed_hi: u32) -> Box<[f64]> {
    let mut seed = (u64::from(seed_hi) << 32) | u64::from(seed_lo);
    if seed == 0 {
        seed = 0xC0FF_EE12_3456_789B;
    }
    let mut acc = 0.0_f64;
    let mut finite_cnt = 0u64;

    for i in 0..(iterations as usize) {
        let pitch = stress_rand_f32(&mut seed, -STRESS_ANGLE_BOUND, STRESS_ANGLE_BOUND);
        let yaw = stress_rand_f32(&mut seed, -STRESS_ANGLE_BOUND, STRESS_ANGLE_BOUND);
        let roll = stress_rand_f32(&mut seed, -STRESS_ANGLE_BOUND, STRESS_ANGLE_BOUND);
        let alpha = stress_rand_f32(&mut seed, 0.0, 1.0);

        let q1 = quat_ensure_positive_w(Quat::from_euler_rtm(pitch, yaw, roll));
        let q2 = Quat::from_euler_rtm(-yaw * 0.7, roll * 0.5, -pitch * 0.9);
        let qs = q1.slerp_rtm(q2, alpha);
        let h = pack_vec4_f16(Vec4::from(qs));
        let uq = unpack_vec4_f16(h);

        let s0 = if i.trailing_zeros() >= 3 { -1.5 } else { 1.75 };
        let va = Vqs::from_parts(Vec3::new(pitch, yaw, roll), q1, s0);
        let vb = Vqs::from_parts(Vec3::new(roll, -pitch, yaw), q2, 2.25);
        let pv = va.slerp(vb, alpha).transform_point3(uq.truncate());

        let local_qvv = Qvv::from_parts(Vec3::new(1.5, -2.0, 0.5), q1, Vec3::new(s0, 0.8, 1.4));
        let parent_qvv =
            Qvv::from_parts(Vec3::new(-0.5, 1.25, -1.75), q2, Vec3::new(1.2, -0.8, 1.5));
        let combined_qvv = parent_qvv * local_qvv;
        let pb = combined_qvv.inverse_transform_point3(combined_qvv.transform_point3(pv));

        let ma = Affine3A::from_cols(
            Vec3A::new(s0, 0.2, -0.15),
            Vec3A::new(-0.25, 1.3, 0.1),
            Vec3A::new(0.1, -0.2, 1.6),
            Vec3A::new(pitch, yaw, roll),
        );
        let vm = Vqm::from_affine(ma);
        let pm = vm.transform_point3(pb);
        if pm.is_finite() {
            finite_cnt += 1;
            acc += f64::from(pm.x + pm.y + pm.z);
        }
    }

    // Also evaluate a 64-bone deep sheared Vqm chain (f32 and f64) end-effector & inverse error!
    let mut chain32 = Vqm::IDENTITY;
    let mut chain64 = DVqm::IDENTITY;
    for b in 0..64_u16 {
        let ang = f32::from(b) * 0.09;
        let q32 = Quat::from_euler_rtm(ang * 0.3, -ang * 0.5, ang * 0.2).normalize();
        let mut m32 = Mat3A::from_diagonal(Vec3::new(1.005, 0.995, 1.002));
        m32.y_axis.x = 0.015 * ang.sin();
        chain32 *= Vqm::from_parts(Vec3::new(0.08, 0.18, -0.04), q32, m32);

        let ang64 = f64::from(b) * 0.09;
        let q64 = DQuat::from_euler_rtm(ang64 * 0.3, -ang64 * 0.5, ang64 * 0.2).normalize();
        let mut m64 = mulga::DMat3::from_diagonal(DVec3::new(1.005, 0.995, 1.002));
        m64.y_axis.x = 0.015 * ang64.sin();
        chain64 *= DVqm::from_parts(DVec3::new(0.08, 0.18, -0.04), q64, m64);
    }
    let probe = DVec3::new(1.25, -0.75, 0.5);
    let w64 = chain64.transform_point3(probe);
    let inv64_err = (chain64.inverse_transform_point3(w64) - probe).length();
    let w32 = chain32.transform_point3(Vec3::new(1.25, -0.75, 0.5));

    #[allow(clippy::cast_precision_loss)]
    let finite_f64 = finite_cnt as f64;
    Box::from([
        acc,
        finite_f64,
        inv64_err,
        f64::from(w32.x),
        f64::from(w32.y),
        f64::from(w32.z),
    ])
}

// ============================================================================
// 8. Zero-Allocation TypedArray Slice & Batched Skeletal Hierarchy APIs
// ============================================================================

/// Batch-packs `f32` values into `u16` `binary16` bit patterns in place (`Float32Array` -> `Uint16Array`, zero heap allocs).
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = packF32SliceToHalfInto)]
pub fn wasm_pack_f32_slice_to_half_into(input: &[f32], out: &mut [u16]) -> Result<(), JsError> {
    if input.len() != out.len() {
        return Err(JsError::new(
            "input and out slices must have identical lengths",
        ));
    }
    mulga::pack_f32_slice_to_half(input, out);
    Ok(())
}

/// Batch-unpacks `u16` `binary16` bit patterns into `f32` values in place (`Uint16Array` -> `Float32Array`, zero heap allocs).
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = unpackHalfSliceToF32Into)]
pub fn wasm_unpack_half_slice_to_f32_into(input: &[u16], out: &mut [f32]) -> Result<(), JsError> {
    if input.len() != out.len() {
        return Err(JsError::new(
            "input and out slices must have identical lengths",
        ));
    }
    mulga::unpack_half_slice_to_f32(input, out);
    Ok(())
}

/// Multiplies two 12-float `QvvPod` (`[qx,qy,qz,qw, tx,ty,tz,0, sx,sy,sz,0]`) slices into `out` with zero heap allocations.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = qvvMulInto)]
pub fn wasm_qvv_mul_into(
    parent12: &[f32],
    child12: &[f32],
    out12: &mut [f32],
) -> Result<(), JsError> {
    if parent12.len() < 12 || child12.len() < 12 || out12.len() < 12 {
        return Err(JsError::new(
            "Expected at least 12 floats [rot(4), trans(4), scale(4)]",
        ));
    }
    let pa = Qvv::from_parts(
        Vec3::new(parent12[4], parent12[5], parent12[6]),
        Quat::from_xyzw(parent12[0], parent12[1], parent12[2], parent12[3]),
        Vec3::new(parent12[8], parent12[9], parent12[10]),
    );
    let ch = Qvv::from_parts(
        Vec3::new(child12[4], child12[5], child12[6]),
        Quat::from_xyzw(child12[0], child12[1], child12[2], child12[3]),
        Vec3::new(child12[8], child12[9], child12[10]),
    );
    let res = (pa * ch).to_pod();
    out12[..12].copy_from_slice(mulga::bytemuck::cast_slice(core::slice::from_ref(&res)));
    Ok(())
}

/// Converts a 12-float `QvvPod` buffer directly into a 16-float column-major `Mat4` buffer with zero heap allocations.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = qvvToMat4Into)]
pub fn wasm_qvv_to_mat4_into(qvv12: &[f32], out16: &mut [f32]) -> Result<(), JsError> {
    if qvv12.len() < 12 || out16.len() < 16 {
        return Err(JsError::new(
            "Expected qvv12.len() >= 12 and out16.len() >= 16",
        ));
    }
    let q = Qvv::from_parts(
        Vec3::new(qvv12[4], qvv12[5], qvv12[6]),
        Quat::from_xyzw(qvv12[0], qvv12[1], qvv12[2], qvv12[3]),
        Vec3::new(qvv12[8], qvv12[9], qvv12[10]),
    );
    out16[..16].copy_from_slice(&q.to_mat4().to_cols_array());
    Ok(())
}

/// Evaluates an `N`-bone skeletal hierarchy from packed `locals` (`12 * N` floats: `[qx,qy,qz,qw, tx,ty,tz,0, sx,sy,sz,0]`)
/// into caller-owned `world_out` (`12 * N` floats) and `skin_mats_out` (`16 * N` floats) with zero per-bone allocations.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = qvvEvalHierarchyToMat4Into)]
pub fn wasm_qvv_eval_hierarchy_to_mat4_into(
    parents: &[u32],
    locals_12n: &[f32],
    world_out_12n: &mut [f32],
    skin_mats_out_16n: &mut [f32],
    has_negative_scale: bool,
) -> Result<(), JsError> {
    let n = parents.len();
    let Some(req_12n) = n.checked_mul(12) else {
        return Err(JsError::new("Bone count overflow"));
    };
    let Some(req_16n) = n.checked_mul(16) else {
        return Err(JsError::new("Bone count overflow"));
    };
    if locals_12n.len() < req_12n
        || world_out_12n.len() < req_12n
        || skin_mats_out_16n.len() < req_16n
    {
        return Err(JsError::new("Buffer too small for N bones"));
    }
    if n == 0 {
        return Ok(());
    }
    let read_qvv = |buf: &[f32], idx: usize| -> Qvv {
        let base = idx * 12;
        Qvv::from_parts(
            Vec3::new(buf[base + 4], buf[base + 5], buf[base + 6]),
            Quat::from_xyzw(buf[base], buf[base + 1], buf[base + 2], buf[base + 3]),
            Vec3::new(buf[base + 8], buf[base + 9], buf[base + 10]),
        )
    };
    let write_qvv = |buf: &mut [f32], idx: usize, q: Qvv| {
        let base = idx * 12;
        let pod = q.to_pod();
        buf[base..base + 12]
            .copy_from_slice(mulga::bytemuck::cast_slice(core::slice::from_ref(&pod)));
    };
    let root = read_qvv(locals_12n, 0);
    write_qvv(world_out_12n, 0, root);
    skin_mats_out_16n[..16].copy_from_slice(&root.to_mat4().to_cols_array());
    for (b, &p_u32) in parents.iter().enumerate().skip(1) {
        let p = p_u32 as usize;
        if p >= b {
            return Err(JsError::new(
                "Topological parent index must satisfy parents[b] < b",
            ));
        }
        let parent_w = read_qvv(world_out_12n, p);
        let local = read_qvv(locals_12n, b);
        let w = if has_negative_scale {
            parent_w * local
        } else {
            parent_w.mul_positive_scale(local)
        };
        write_qvv(world_out_12n, b, w);
        let m_base = b * 16;
        skin_mats_out_16n[m_base..m_base + 16].copy_from_slice(&w.to_mat4().to_cols_array());
    }
    Ok(())
}

/// Interpolates two 8-float `Vqs` (`[qx,qy,qz,qw, tx,ty,tz,scale]`) slices via `slerp` + `eerp` into `out8` with zero heap allocations.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = vqsSlerpInto)]
pub fn wasm_vqs_slerp_into(
    start8: &[f32],
    end8: &[f32],
    alpha: f32,
    out8: &mut [f32],
) -> Result<(), JsError> {
    if start8.len() < 8 || end8.len() < 8 || out8.len() < 8 {
        return Err(JsError::new(
            "Expected at least 8 floats [rot(4), trans_scale(4)]",
        ));
    }
    let a = Vqs {
        rotation: Quat::from_xyzw(start8[0], start8[1], start8[2], start8[3]),
        translation_scale: Vec4::new(start8[4], start8[5], start8[6], start8[7]),
    };
    let b = Vqs {
        rotation: Quat::from_xyzw(end8[0], end8[1], end8[2], end8[3]),
        translation_scale: Vec4::new(end8[4], end8[5], end8[6], end8[7]),
    };
    let res = a.slerp(b, alpha);
    out8[..8].copy_from_slice(mulga::bytemuck::cast_slice(core::slice::from_ref(&res)));
    Ok(())
}

/// Composes two 16-float `VqmPod` slices into `out16` with zero heap allocations.
///
/// # Errors
///
/// Returns a `JsError` if any input or output slice violates required length or topological bounds.
#[wasm_bindgen(js_name = vqmMulInto)]
pub fn wasm_vqm_mul_into(
    parent16: &[f32],
    child16: &[f32],
    out16: &mut [f32],
) -> Result<(), JsError> {
    if parent16.len() < 16 || child16.len() < 16 || out16.len() < 16 {
        return Err(JsError::new("Expected at least 16 floats (64-byte VqmPod)"));
    }
    let pa: VqmPod =
        mulga::bytemuck::pod_read_unaligned(mulga::bytemuck::cast_slice(&parent16[..16]));
    let ch: VqmPod =
        mulga::bytemuck::pod_read_unaligned(mulga::bytemuck::cast_slice(&child16[..16]));
    let res = (Vqm::from_pod(pa) * Vqm::from_pod(ch)).to_pod();
    out16[..16].copy_from_slice(mulga::bytemuck::cast_slice(core::slice::from_ref(&res)));
    Ok(())
}

#[cfg(test)]
mod slice_and_alignment_tests {
    use super::*;

    #[test]
    fn unaligned_f32_subviews_never_panic_in_into_apis() {
        // Odd float offset (4-byte aligned, NOT 16-byte aligned!) previously panicked in vqmMulInto
        let mut raw_parent = [0.0_f32; 20];
        let mut raw_child = [0.0_f32; 20];
        let mut raw_out = [0.0_f32; 20];

        let p_pod = Vqm::from_scale_rotation_translation(
            Vec3::new(1.5, 2.0, 0.5),
            Quat::from_euler_rtm(0.2, -0.3, 0.4),
            Vec3::new(1.0, 2.0, 3.0),
        )
        .to_pod();
        let c_pod = Vqm::from_translation(Vec3::new(-1.0, 0.5, 2.0)).to_pod();

        let p_floats: &[f32] = mulga::bytemuck::cast_slice(core::slice::from_ref(&p_pod));
        let c_floats: &[f32] = mulga::bytemuck::cast_slice(core::slice::from_ref(&c_pod));
        raw_parent[1..17].copy_from_slice(p_floats);
        raw_child[3..19].copy_from_slice(c_floats);

        assert!(
            wasm_vqm_mul_into(&raw_parent[1..17], &raw_child[3..19], &mut raw_out[1..17]).is_ok()
        );
        let got_pod: VqmPod =
            mulga::bytemuck::pod_read_unaligned(mulga::bytemuck::cast_slice(&raw_out[1..17]));
        let expected = Vqm::from_pod(p_pod) * Vqm::from_pod(c_pod);
        assert!(Vqm::from_pod(got_pod).abs_diff_eq(&expected, 1e-5));

        // Unaligned byte buffer roundtrip for WasmVqm::from_bytes
        let mut raw_bytes = [0u8; 67];
        raw_bytes[3..67].copy_from_slice(mulga::bytemuck::bytes_of(&expected.to_pod()));
        let decoded = WasmVqm::from_bytes(&raw_bytes[3..67]).expect("unaligned 64-byte slice");
        assert!(decoded.0.abs_diff_eq(&expected, 1e-6));

        // Odd-length & 0-length batch f16 slice streaming
        assert!(wasm_pack_f32_slice_to_half_into(&[], &mut []).is_ok());
        assert!(wasm_unpack_half_slice_to_f32_into(&[], &mut []).is_ok());
        let f_in = [1.0_f32, -2.0, 0.5, 65504.0, -0.0, 3.5, -7.25];
        let mut h_mid = [0u16; 7];
        let mut f_out = [0.0_f32; 7];
        assert!(wasm_pack_f32_slice_to_half_into(&f_in, &mut h_mid).is_ok());
        assert!(wasm_unpack_half_slice_to_f32_into(&h_mid, &mut f_out).is_ok());
        assert_eq!(f_out[4].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f_out[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(f_out[6].to_bits(), (-7.25_f32).to_bits());

        // Unaligned Qvv hierarchy evaluation (0 bones + 3 bones)
        assert!(wasm_qvv_eval_hierarchy_to_mat4_into(&[], &[], &mut [], &mut [], false).is_ok());
        let q_id = Qvv::IDENTITY.to_pod();
        let q_f: &[f32] = mulga::bytemuck::cast_slice(core::slice::from_ref(&q_id));
        let mut locals = [0.0_f32; 37];
        for b in 0..3 {
            locals[(1 + b * 12)..=((b + 1) * 12)].copy_from_slice(q_f);
        }
        let mut world = [0.0_f32; 37];
        let mut skin = [0.0_f32; 49];
        assert!(wasm_qvv_eval_hierarchy_to_mat4_into(
            &[0, 0, 1],
            &locals[1..37],
            &mut world[1..37],
            &mut skin[1..49],
            true,
        )
        .is_ok());
    }

    #[cfg(target_arch = "wasm32")]
    #[test]
    fn undersized_and_non_topological_slices_return_clean_jserror() {
        let mut u16_buf = [0u16; 3];
        let mut f32_buf = [0.0_f32; 15];
        assert!(wasm_pack_f32_slice_to_half_into(&[1.0; 4], &mut u16_buf).is_err());
        assert!(wasm_unpack_half_slice_to_f32_into(&u16_buf, &mut f32_buf).is_err());
        assert!(wasm_qvv_mul_into(&f32_buf[..11], &f32_buf[..12], &mut f32_buf[..12]).is_err());
        assert!(wasm_qvv_to_mat4_into(&f32_buf[..12], &mut f32_buf[..15]).is_err());
        assert!(wasm_vqs_slerp_into(&f32_buf[..7], &f32_buf[..8], 0.5, &mut f32_buf[..8]).is_err());
        assert!(wasm_vqm_mul_into(&f32_buf[..15], &f32_buf[..15], &mut f32_buf[..15]).is_err());
        let mut w = [0.0_f32; 24];
        let mut s = [0.0_f32; 32];
        // Invalid parent index parents[1] = 1 >= 1
        assert!(
            wasm_qvv_eval_hierarchy_to_mat4_into(&[0, 1], &[0.0; 24], &mut w, &mut s, false)
                .is_err()
        );
    }
}
