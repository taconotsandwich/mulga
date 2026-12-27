#pragma once

////////////////////////////////////////////////////////////////////////////////
// The MIT License (MIT)
//
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
////////////////////////////////////////////////////////////////////////////////

#include "rtm/math.h"
#include "rtm/scalard.h"
#include "rtm/vector4d.h"
#include "rtm/version.h"
#include "rtm/impl/mg_bridge.h"
#include "rtm/impl/compiler_utils.h"
#include "rtm/impl/memory_utils.h"
#include "rtm/impl/quat_common.h"

#include <limits>

RTM_IMPL_FILE_PRAGMA_PUSH

namespace rtm
{
	RTM_IMPL_VERSION_NAMESPACE_BEGIN

	//////////////////////////////////////////////////////////////////////////
	/// \name Setters, getters, and casts
	/// \{
	//////////////////////////////////////////////////////////////////////////



	/// Loads an unaligned quaternion from memory.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_load(const double* input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_loadu_pd(input);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ _mm_loadu_pd(input), _mm_loadu_pd(input + 2) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_v128_load(input), wasm_v128_load(input + 2) };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vld1q_f64(input), vld1q_f64(input + 2) };
#else
		return quat_set(input[0], input[1], input[2], input[3]);
#endif
	}

	/// Loads an unaligned quat from memory.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_load(const float4d* input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_loadu_pd(&input->x);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ _mm_loadu_pd(&input->x), _mm_loadu_pd(&input->z) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_v128_load(&input->x), wasm_v128_load(&input->z) };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vld1q_f64(&input->x), vld1q_f64(&input->z) };
#else
		return quat_set(input->x, input->y, input->z, input->w);
#endif
	}

	/// Casts a vector4 to a quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL vector_to_quat(vector4d_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return input;
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ input.xy, input.zw };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ input.xy, input.zw };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ input.xy, input.zw };
#else
		return quatd{ input.x, input.y, input.z, input.w };
#endif
	}

	/// Casts a quaternion float32 variant to a float64 variant.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_cast(quatf_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_cvtps_pd(input);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ _mm_cvtps_pd(input), _mm_cvtps_pd(_mm_shuffle_ps(input, input, _MM_SHUFFLE(3, 2, 3, 2))) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_f64x2_promote_low_f32x4(input), wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(input, input, 2, 3, 2, 3)) };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vcvt_f64_f32(vget_low_f32(input)), vcvt_high_f64_f32(input) };
#elif defined(RTM_NEON_INTRINSICS)
		return quatd{ double(vgetq_lane_f32(input, 0)), double(vgetq_lane_f32(input, 1)), double(vgetq_lane_f32(input, 2)), double(vgetq_lane_f32(input, 3)) };
#else
		return quatd{ double(input.x), double(input.y), double(input.z), double(input.w) };
#endif
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_get_x
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
#if defined(RTM_AVX_TYPES)
				return _mm_cvtsd_f64(_mm256_castpd256_pd128(input));
#elif defined(RTM_SSE2_INTRINSICS)
				return _mm_cvtsd_f64(input.xy);
#elif defined(RTM_WASM128_INTRINSICS)
				return wasm_f64x2_extract_lane(input.xy, 0);
#elif defined(RTM_NEON64_INTRINSICS)
				return vgetq_lane_f64(input.xy, 0);
#else
				return input.x;
#endif
			}

			quatd input;
		};
	}

	/// Returns the quaternion [x] component (vector part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE constexpr rtm_impl::quatd_quat_get_x RTM_SIMD_CALL quat_get_x(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_get_x{ input };
	}

	/// Returns the quaternion [x] component (vector part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE scalard RTM_SIMD_CALL quat_get_x_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return scalard{ _mm256_castpd256_pd128(input) };
#elif defined(RTM_SSE2_INTRINSICS)
		return scalard{ input.xy };
#else
		return quat_get_x(input);
#endif
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_get_y
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
#if defined(RTM_AVX_TYPES)
				const __m128d xy = _mm256_castpd256_pd128(input);
				return _mm_cvtsd_f64(_mm_shuffle_pd(xy, xy, _MM_SHUFFLE2(0, 1)));
#elif defined(RTM_SSE2_INTRINSICS)
				return _mm_cvtsd_f64(_mm_shuffle_pd(input.xy, input.xy, _MM_SHUFFLE2(0, 1)));
#elif defined(RTM_WASM128_INTRINSICS)
				return wasm_f64x2_extract_lane(input.xy, 1);
#elif defined(RTM_NEON64_INTRINSICS)
				return vgetq_lane_f64(input.xy, 1);
#else
				return input.y;
#endif
			}

			quatd input;
		};
	}

	/// Returns the quaternion [y] component (vector part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE constexpr rtm_impl::quatd_quat_get_y RTM_SIMD_CALL quat_get_y(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_get_y{ input };
	}

	/// Returns the quaternion [y] component (vector part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE scalard RTM_SIMD_CALL quat_get_y_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		const __m128d xy = _mm256_castpd256_pd128(input);
		return scalard{ _mm_shuffle_pd(xy, xy, _MM_SHUFFLE2(0, 1)) };
#elif defined(RTM_SSE2_INTRINSICS)
		return scalard{ _mm_shuffle_pd(input.xy, input.xy, _MM_SHUFFLE2(0, 1)) };
#else
		return quat_get_y(input);
#endif
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_get_z
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
#if defined(RTM_AVX_TYPES)
				return _mm_cvtsd_f64(_mm256_extractf128_pd(input, 1));
#elif defined(RTM_SSE2_INTRINSICS)
				return _mm_cvtsd_f64(input.zw);
#elif defined(RTM_WASM128_INTRINSICS)
				return wasm_f64x2_extract_lane(input.zw, 0);
#elif defined(RTM_NEON64_INTRINSICS)
				return vgetq_lane_f64(input.zw, 0);
#else
				return input.z;
#endif
			}

			quatd input;
		};
	}

	/// Returns the quaternion [z] component (vector part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE constexpr rtm_impl::quatd_quat_get_z RTM_SIMD_CALL quat_get_z(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_get_z{ input };
	}

	/// Returns the quaternion [z] component (vector part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE scalard RTM_SIMD_CALL quat_get_z_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return scalard{ _mm256_extractf128_pd(input, 1) };
#elif defined(RTM_SSE2_INTRINSICS)
		return scalard{ input.zw };
#else
		return quat_get_z(input);
#endif
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_get_w
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
#if defined(RTM_AVX_TYPES)
				const __m128d zw = _mm256_extractf128_pd(input, 1);
				return _mm_cvtsd_f64(_mm_shuffle_pd(zw, zw, _MM_SHUFFLE2(0, 1)));
#elif defined(RTM_SSE2_INTRINSICS)
				return _mm_cvtsd_f64(_mm_shuffle_pd(input.zw, input.zw, _MM_SHUFFLE2(0, 1)));
#elif defined(RTM_WASM128_INTRINSICS)
				return wasm_f64x2_extract_lane(input.zw, 1);
#elif defined(RTM_NEON64_INTRINSICS)
				return vgetq_lane_f64(input.zw, 1);
#else
				return input.w;
#endif
			}

			quatd input;
		};
	}

	/// Returns the quaternion [w] component (scalar part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE constexpr rtm_impl::quatd_quat_get_w RTM_SIMD_CALL quat_get_w(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_get_w{ input };
	}

	/// Returns the quaternion [w] component (scalar part).
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE scalard RTM_SIMD_CALL quat_get_w_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		const __m128d zw = _mm256_extractf128_pd(input, 1);
		return scalard{ _mm_shuffle_pd(zw, zw, _MM_SHUFFLE2(0, 1)) };
#elif defined(RTM_SSE2_INTRINSICS)
		return scalard{ _mm_shuffle_pd(input.zw, input.zw, _MM_SHUFFLE2(0, 1)) };
#else
		return quat_get_w(input);
#endif
	}

	/// Sets the quaternion [x] component (vector part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_x(quatd_arg0 input, double lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_x(input, lane_value);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ _mm_move_sd(input.xy, _mm_set_sd(lane_value)), input.zw };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_f64x2_replace_lane(input.xy, 0, lane_value), input.zw };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vsetq_lane_f64(lane_value, input.xy, 0), input.zw };
#else
		return quatd{ lane_value, input.y, input.z, input.w };
#endif
	}

#if defined(RTM_SSE2_INTRINSICS)
	/// Sets the quaternion [x] component (vector part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_x(quatd_arg0 input, scalard_arg2 lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_x(input, lane_value);
#else
		return quatd{ _mm_move_sd(input.xy, lane_value.value), input.zw };
#endif
	}
#endif

	/// Sets the quaternion [y] component (vector part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_y(quatd_arg0 input, double lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_y(input, lane_value);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ _mm_shuffle_pd(input.xy, _mm_set_sd(lane_value), _MM_SHUFFLE2(0, 0)), input.zw };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_f64x2_replace_lane(input.xy, 1, lane_value), input.zw };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vsetq_lane_f64(lane_value, input.xy, 1), input.zw };
#else
		return quatd{ input.x, lane_value, input.z, input.w };
#endif
	}

#if defined(RTM_SSE2_INTRINSICS)
	/// Sets the quaternion [y] component (vector part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_y(quatd_arg0 input, scalard_arg2 lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_y(input, lane_value);
#else
		return quatd{ _mm_shuffle_pd(input.xy, lane_value.value, _MM_SHUFFLE2(0, 0)), input.zw };
#endif
	}
#endif

	/// Sets the quaternion [z] component (vector part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_z(quatd_arg0 input, double lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_z(input, lane_value);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ input.xy, _mm_move_sd(input.zw, _mm_set_sd(lane_value)) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ input.xy, wasm_f64x2_replace_lane(input.zw, 0, lane_value) };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ input.xy, vsetq_lane_f64(lane_value, input.zw, 0) };
#else
		return quatd{ input.x, input.y, lane_value, input.w };
#endif
	}

#if defined(RTM_SSE2_INTRINSICS)
	/// Sets the quaternion [z] component (vector part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_z(quatd_arg0 input, scalard_arg2 lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_z(input, lane_value);
#else
		return quatd{ input.xy, _mm_move_sd(input.zw, lane_value.value) };
#endif
	}
#endif

	/// Sets the quaternion [w] component (scalar part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_w(quatd_arg0 input, double lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_w(input, lane_value);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ input.xy, _mm_shuffle_pd(input.zw, _mm_set_sd(lane_value), _MM_SHUFFLE2(0, 0)) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ input.xy, wasm_f64x2_replace_lane(input.zw, 1, lane_value) };
#elif defined(RTM_NEON64_INTRINSICS)
		// Do not use vsetq_lane_f64 here. In some functions that call quat_set_w, MSVC 19.44 for arm64
		// stops with an internal compiler error (C1001). The two forms give the same instruction.
		return quatd{ input.xy, vcombine_f64(vget_low_f64(input.zw), vdup_n_f64(lane_value)) };
#else
		return quatd{ input.x, input.y, input.z, lane_value };
#endif
	}

#if defined(RTM_SSE2_INTRINSICS)
	/// Sets the quaternion [w] component (scalar part) and returns the new value.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_set_w(quatd_arg0 input, scalard_arg2 lane_value) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_set_w(input, lane_value);
#else
		return quatd{ input.xy, _mm_shuffle_pd(input.zw, lane_value.value, _MM_SHUFFLE2(0, 0)) };
#endif
	}
#endif

	/// Writes a quaternion to unaligned memory.
	RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE void RTM_SIMD_CALL quat_store(quatd_arg0 input, double* output) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		_mm256_storeu_pd(output, input);
#elif defined(RTM_SSE2_INTRINSICS)
		_mm_storeu_pd(output, input.xy);
		_mm_storeu_pd(output + 2, input.zw);
#elif defined(RTM_WASM128_INTRINSICS)
		wasm_v128_store(output, input.xy);
		wasm_v128_store(output + 2, input.zw);
#elif defined(RTM_NEON64_INTRINSICS)
		vst1q_f64(output, input.xy);
		vst1q_f64(output + 2, input.zw);
#else
		output[0] = quat_get_x(input);
		output[1] = quat_get_y(input);
		output[2] = quat_get_z(input);
		output[3] = quat_get_w(input);
#endif
	}

	/// Writes a quaternion to unaligned memory.
	RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE void RTM_SIMD_CALL quat_store(quatd_arg0 input, float4d* output) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		_mm256_storeu_pd(&output->x, input);
#elif defined(RTM_SSE2_INTRINSICS)
		_mm_storeu_pd(&output->x, input.xy);
		_mm_storeu_pd(&output->z, input.zw);
#elif defined(RTM_WASM128_INTRINSICS)
		wasm_v128_store(&output->x, input.xy);
		wasm_v128_store(&output->z, input.zw);
#elif defined(RTM_NEON64_INTRINSICS)
		vst1q_f64(&output->x, input.xy);
		vst1q_f64(&output->z, input.zw);
#else
		output->x = quat_get_x(input);
		output->y = quat_get_y(input);
		output->z = quat_get_z(input);
		output->w = quat_get_w(input);
#endif
	}

	/// \}



	//////////////////////////////////////////////////////////////////////////
	/// \name Arithmetic
	/// \{
	//////////////////////////////////////////////////////////////////////////



	/// Returns the quaternion conjugate.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_conjugate(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_conjugate(mg_shim::mg_cast<MgQuatd>(input)));
	}

	/// Adds two quaternions.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_add(quatd_arg0 lhs, quatd_arg1 rhs) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_add_pd(lhs, rhs);
#elif defined(RTM_SSE2_INTRINSICS)
		return quatd{ _mm_add_pd(lhs.xy, rhs.xy), _mm_add_pd(lhs.zw, rhs.zw) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_f64x2_add(lhs.xy, rhs.xy), wasm_f64x2_add(lhs.zw, rhs.zw) };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vaddq_f64(lhs.xy, rhs.xy), vaddq_f64(lhs.zw, rhs.zw) };
#else
		return quat_set(quat_get_x(lhs) + quat_get_x(rhs), quat_get_y(lhs) + quat_get_y(rhs), quat_get_z(lhs) + quat_get_z(rhs), quat_get_w(lhs) + quat_get_w(rhs));
#endif
	}

	/// Multiplies two quaternions.
	/// Note that due to floating point rounding, the result might not be perfectly normalized.
	/// Multiplication order is as follow: local_to_world = quat_mul(local_to_object, object_to_world)
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_mul(quatd_arg0 lhs, quatd_arg1 rhs) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_mul(mg_shim::mg_cast<MgQuatd>(lhs), mg_shim::mg_cast<MgQuatd>(rhs)));
	}

	/// Multiplies a quaternion with a scalar.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_mul(quatd_arg0 quat, double scalar) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_mul_pd(quat, _mm256_set1_pd(scalar));
#elif defined(RTM_SSE2_INTRINSICS)
		const __m128d scalar_v = _mm_set1_pd(scalar);
		return quatd{ _mm_mul_pd(quat.xy, scalar_v), _mm_mul_pd(quat.zw, scalar_v) };
#elif defined(RTM_WASM128_INTRINSICS)
		const v128_t scalar_v = wasm_f64x2_splat(scalar);
		return quatd{ wasm_f64x2_mul(quat.xy, scalar_v), wasm_f64x2_mul(quat.zw, scalar_v) };
#elif defined(RTM_NEON64_INTRINSICS)
		const float64x2_t scalar_v = vdupq_n_f64(scalar);
		return quatd{ vmulq_f64(quat.xy, scalar_v), vmulq_f64(quat.zw, scalar_v) };
#else
		return quat_set(quat_get_x(quat) * scalar, quat_get_y(quat) * scalar, quat_get_z(quat) * scalar, quat_get_w(quat) * scalar);
#endif
	}

#if defined(RTM_SSE2_INTRINSICS)
	/// Multiplies a quaternion with a scalar.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_mul(quatd_arg0 quat, scalard_arg1 scalar) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_mul_pd(quat, vector_set(scalar));
#else
		const __m128d scalar_xx = _mm_shuffle_pd(scalar.value, scalar.value, _MM_SHUFFLE2(0, 0));
		return quatd{ _mm_mul_pd(quat.xy, scalar_xx), _mm_mul_pd(quat.zw, scalar_xx) };
#endif
	}
#endif

	/// Multiplies a quaternion and a 3D vector, rotating it.
	/// Multiplication order is as follow: world_position = quat_mul_vector3(local_vector, local_to_world)
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline vector4d RTM_SIMD_CALL quat_mul_vector3(vector4d_arg0 vector, quatd_arg1 rotation) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<vector4d>(mg_quatd_mul_vector3(mg_shim::mg_cast<MgVec4d>(vector), mg_shim::mg_cast<MgQuatd>(rotation)));
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_dot
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK inline RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
#if defined(RTM_AVX_TYPES)
				return vector_dot(lhs, rhs);
#elif defined(RTM_SSE2_INTRINSICS)
				const __m128d x2_y2 = _mm_mul_pd(lhs.xy, rhs.xy);
				const __m128d z2_w2 = _mm_mul_pd(lhs.zw, rhs.zw);
				const __m128d x2z2_y2w2 = _mm_add_pd(x2_y2, z2_w2);
				const __m128d y2w2 = _mm_shuffle_pd(x2z2_y2w2, x2z2_y2w2, _MM_SHUFFLE2(1, 1));
				const __m128d x2y2z2w2 = _mm_add_pd(x2z2_y2w2, y2w2);
				return _mm_cvtsd_f64(x2y2z2w2);
#elif defined(RTM_WASM128_INTRINSICS)
				const v128_t x2_y2 = wasm_f64x2_mul(lhs.xy, rhs.xy);
				const v128_t z2_w2 = wasm_f64x2_mul(lhs.zw, rhs.zw);
				const v128_t x2z2_y2w2 = wasm_f64x2_add(x2_y2, z2_w2);
				return wasm_f64x2_extract_lane(x2z2_y2w2, 0) + wasm_f64x2_extract_lane(x2z2_y2w2, 1);
#elif defined(RTM_NEON64_INTRINSICS)
				const float64x2_t x2_y2 = vmulq_f64(lhs.xy, rhs.xy);
				const float64x2_t z2_w2 = vmulq_f64(lhs.zw, rhs.zw);
				const float64x2_t x2z2_y2w2 = vaddq_f64(x2_y2, z2_w2);
				return vgetq_lane_f64(x2z2_y2w2, 0) + vgetq_lane_f64(x2z2_y2w2, 1);
#else
				const scalard lhs_x = quat_get_x_as_scalar(lhs);
				const scalard lhs_y = quat_get_y_as_scalar(lhs);
				const scalard lhs_z = quat_get_z_as_scalar(lhs);
				const scalard lhs_w = quat_get_w_as_scalar(lhs);
				const scalard rhs_x = quat_get_x_as_scalar(rhs);
				const scalard rhs_y = quat_get_y_as_scalar(rhs);
				const scalard rhs_z = quat_get_z_as_scalar(rhs);
				const scalard rhs_w = quat_get_w_as_scalar(rhs);
				const scalard xx = scalar_mul(lhs_x, rhs_x);
				const scalard yy = scalar_mul(lhs_y, rhs_y);
				const scalard zz = scalar_mul(lhs_z, rhs_z);
				const scalard ww = scalar_mul(lhs_w, rhs_w);
				return scalar_cast(scalar_add(scalar_add(xx, yy), scalar_add(zz, ww)));
#endif
			}

			quatd lhs;
			quatd rhs;
		};
	}

	/// Quaternion dot product: lhs . rhs
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK constexpr rtm_impl::quatd_quat_dot RTM_SIMD_CALL quat_dot(quatd_arg0 lhs, quatd_arg1 rhs) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_dot{ lhs, rhs };
	}

	/// Quaternion dot product: lhs . rhs
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline scalard RTM_SIMD_CALL quat_dot_as_scalar(quatd_arg0 lhs, quatd_arg1 rhs) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_dot_as_scalar(lhs, rhs);
#elif defined(RTM_SSE2_INTRINSICS)
		const __m128d x2_y2 = _mm_mul_pd(lhs.xy, rhs.xy);
		const __m128d z2_w2 = _mm_mul_pd(lhs.zw, rhs.zw);
		const __m128d x2z2_y2w2 = _mm_add_pd(x2_y2, z2_w2);
		const __m128d y2w2 = _mm_shuffle_pd(x2z2_y2w2, x2z2_y2w2, _MM_SHUFFLE2(1, 1));
		const __m128d x2y2z2w2 = _mm_add_pd(x2z2_y2w2, y2w2);
		return scalard{ x2y2z2w2 };
#elif defined(RTM_WASM128_INTRINSICS)
		const v128_t x2_y2 = wasm_f64x2_mul(lhs.xy, rhs.xy);
		const v128_t z2_w2 = wasm_f64x2_mul(lhs.zw, rhs.zw);
		const v128_t x2z2_y2w2 = wasm_f64x2_add(x2_y2, z2_w2);
		return wasm_f64x2_extract_lane(x2z2_y2w2, 0) + wasm_f64x2_extract_lane(x2z2_y2w2, 1);
#elif defined(RTM_NEON64_INTRINSICS)
		const float64x2_t x2_y2 = vmulq_f64(lhs.xy, rhs.xy);
		const float64x2_t z2_w2 = vmulq_f64(lhs.zw, rhs.zw);
		const float64x2_t x2z2_y2w2 = vaddq_f64(x2_y2, z2_w2);
		return vgetq_lane_f64(x2z2_y2w2, 0) + vgetq_lane_f64(x2z2_y2w2, 1);
#else
		const scalard lhs_x = quat_get_x_as_scalar(lhs);
		const scalard lhs_y = quat_get_y_as_scalar(lhs);
		const scalard lhs_z = quat_get_z_as_scalar(lhs);
		const scalard lhs_w = quat_get_w_as_scalar(lhs);
		const scalard rhs_x = quat_get_x_as_scalar(rhs);
		const scalard rhs_y = quat_get_y_as_scalar(rhs);
		const scalard rhs_z = quat_get_z_as_scalar(rhs);
		const scalard rhs_w = quat_get_w_as_scalar(rhs);
		const scalard xx = scalar_mul(lhs_x, rhs_x);
		const scalard yy = scalar_mul(lhs_y, rhs_y);
		const scalard zz = scalar_mul(lhs_z, rhs_z);
		const scalard ww = scalar_mul(lhs_w, rhs_w);
		return scalar_add(scalar_add(xx, yy), scalar_add(zz, ww));
#endif
	}

	/// Returns the squared length/norm of the quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK constexpr rtm_impl::quatd_quat_dot RTM_SIMD_CALL quat_length_squared(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_dot{ input, input };
	}

	/// Returns the squared length/norm of the quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline scalard RTM_SIMD_CALL quat_length_squared_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return quat_dot_as_scalar(input, input);
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_length
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
				const scalard len_sq = quat_length_squared_as_scalar(input);
				return scalar_cast(scalar_sqrt(len_sq));
			}

			quatd input;
		};
	}

	/// Returns the length/norm of the quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE constexpr rtm_impl::quatd_quat_length RTM_SIMD_CALL quat_length(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_length{ input };
	}

	/// Returns the length/norm of the quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE scalard RTM_SIMD_CALL quat_length_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
		const scalard len_sq = quat_length_squared_as_scalar(input);
		return scalar_sqrt(len_sq);
	}

	namespace rtm_impl
	{
		// This is a helper struct to allow a single consistent API between
		// various vector types when the semantics are identical but the return
		// type differs. Implicit coercion is used to return the desired value
		// at the call site.
		struct quatd_quat_length_reciprocal
		{
			RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE RTM_SIMD_CALL operator double() const RTM_NO_EXCEPT
			{
				const scalard len_sq = quat_length_squared_as_scalar(input);
				return scalar_cast(scalar_sqrt_reciprocal(len_sq));
			}

			quatd input;
		};
	}

	/// Returns the reciprocal length/norm of the quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE constexpr rtm_impl::quatd_quat_length_reciprocal RTM_SIMD_CALL quat_length_reciprocal(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return rtm_impl::quatd_quat_length_reciprocal{ input };
	}

	/// Returns the reciprocal length/norm of the quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE scalard RTM_SIMD_CALL quat_length_reciprocal_as_scalar(quatd_arg0 input) RTM_NO_EXCEPT
	{
		const scalard len_sq = quat_length_squared_as_scalar(input);
		return scalar_sqrt_reciprocal(len_sq);
	}

	/// Returns a normalized quaternion.
	/// Note that if the input quaternion is invalid (pure zero or with NaN/Inf),
	/// the result is undefined.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_normalize(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_normalize(mg_shim::mg_cast<MgQuatd>(input)));
	}

	/// Returns a normalized quaternion using a deterministic algorithm.
	/// This ensures that for a given input, the output will be identical on all
	/// platforms that implement IEEE-754. This can be slower than `quat_normalize`.
	/// Note that if the input quaternion is invalid (pure zero or with NaN/Inf),
	/// the result is undefined.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_normalize_deterministic(quatd_arg0 input) RTM_NO_EXCEPT
	{
		vector4d inputv = quat_to_vector(input);

		// Multiply once and retrieve floats, can't use scalarf because we need to use volatile
		// volatile will force a roundtrip to memory and should prevent re-ordering as well as
		// other optimizations such as FMA.
		vector4d input_sq = vector_mul(inputv, inputv);
		volatile double x_sq = vector_get_x(input_sq);
		volatile double y_sq = vector_get_y(input_sq);
		volatile double z_sq = vector_get_z(input_sq);
		volatile double w_sq = vector_get_w(input_sq);
		volatile double sum_xy_sq = x_sq + y_sq;
		volatile double sum_zw_sq = z_sq + w_sq;
		double len_sq = sum_xy_sq + sum_zw_sq;

		// We add volatile to ensure rsqrt or similar isn't used
		volatile double len = scalar_sqrt(len_sq);
		return vector_to_quat(vector_div(inputv, vector_set(len)));
	}

	/// Returns the linear interpolation between start and end for a given alpha value.
	/// The formula used is: ((1.0 - alpha) * start) + (alpha * end).
	/// Interpolation is stable and will return 'start' when 'alpha' is 0.0 and 'end' when it is 1.0.
	/// This is the same instruction count when FMA is present but it might be slightly slower
	/// due to the extra multiplication compared to: start + (alpha * (end - start)).
	/// Note that if 'start' and 'end' are on the opposite ends of the hypersphere, 'end' is negated
	/// before we interpolate. As such, when 'alpha' is 1.0, either 'end' or its negated equivalent
	/// is returned. Furthermore, if 'start' and 'end' aren't exactly normalized, the result might
	/// not match exactly when 'alpha' is 0.0 or 1.0 because we normalize the resulting quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_lerp(quatd_arg0 start, quatd_arg1 end, double alpha) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_lerp(mg_shim::mg_cast<MgQuatd>(start), mg_shim::mg_cast<MgQuatd>(end), alpha));
	}

#if defined(RTM_SSE2_INTRINSICS)
	/// Returns the linear interpolation between start and end for a given alpha value.
	/// The formula used is: ((1.0 - alpha) * start) + (alpha * end).
	/// Interpolation is stable and will return 'start' when 'alpha' is 0.0 and 'end' when it is 1.0.
	/// This is the same instruction count when FMA is present but it might be slightly slower
	/// due to the extra multiplication compared to: start + (alpha * (end - start)).
	/// Note that if 'start' and 'end' are on the opposite ends of the hypersphere, 'end' is negated
	/// before we interpolate. As such, when 'alpha' is 1.0, either 'end' or its negated equivalent
	/// is returned. Furthermore, if 'start' and 'end' aren't exactly normalized, the result might
	/// not match exactly when 'alpha' is 0.0 or 1.0 because we normalize the resulting quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_lerp(quatd_arg0 start, quatd_arg1 end, scalard_arg4 alpha) RTM_NO_EXCEPT
	{
		// To ensure we take the shortest path, we apply a bias if the dot product is negative
		vector4d start_vector = quat_to_vector(start);
		vector4d end_vector = quat_to_vector(end);
		double dot = vector_dot(start_vector, end_vector);
		double bias = dot >= 0.0 ? 1.0 : -1.0;
		// ((1.0 - alpha) * start) + (alpha * (end * bias)) == (start - alpha * start) + (alpha * (end * bias))
		vector4d alpha_v = vector_set(alpha);
		vector4d value = vector_mul_add(vector_mul(end_vector, bias), alpha_v, vector_neg_mul_sub(start_vector, alpha_v, start_vector));
		return quat_normalize(vector_to_quat(value));
	}
#endif

#if defined(RTM_SSE2_INTRINSICS)
	/// Returns the spherical interpolation between start and end for a given alpha value.
	/// If the angle between the two inputs is near zero, the function uses the weights (1.0 - alpha) and alpha.
	/// See: https://www.euclideanspace.com/maths/algebra/realNormedAlgebra/quaternions/slerp/index.htm
	/// Perhaps try this someday: http://number-none.com/product/Understanding%20Slerp,%20Then%20Not%20Using%20It/
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_slerp(quatd_arg0 start, quatd_arg1 end, scalard_arg4 alpha) RTM_NO_EXCEPT
	{
		vector4d start_v = quat_to_vector(start);
		vector4d end_v = quat_to_vector(end);

		vector4d cos_half_angle_v = vector_dot_as_vector(start_v, end_v);
		mask4d is_angle_negative = vector_less_than(cos_half_angle_v, vector_zero());

		// If the two input quaternions aren't on the same half of the hypersphere, flip one and the angle sign
		end_v = vector_select(is_angle_negative, vector_neg(end_v), end_v);
		cos_half_angle_v = vector_select(is_angle_negative, vector_neg(cos_half_angle_v), cos_half_angle_v);

		// Clamp our half angle cosine
		cos_half_angle_v = vector_clamp(cos_half_angle_v, vector_set(-1.0), vector_set(1.0));

		scalard cos_half_angle = vector_get_x_as_scalar(cos_half_angle_v);
		scalard half_angle = scalar_acos(cos_half_angle);

		// sin^2 = 1 - cos^2 = (1 - cos) * (1 + cos): the second form does not lose precision when the angle is small
		scalard sin_half_angle = scalar_sqrt(scalar_mul(scalar_sub(scalar_set(1.0), cos_half_angle), scalar_add(scalar_set(1.0), cos_half_angle)));
		scalard inv_sin_half_angle = scalar_reciprocal(sin_half_angle);

		scalard start_contribution_angle = scalar_mul(scalar_sub(scalar_set(1.0), alpha), half_angle);
		scalard end_contribution_angle = scalar_mul(alpha, half_angle);
		vector4d contribution_angles = vector_set(start_contribution_angle, end_contribution_angle, start_contribution_angle, end_contribution_angle);
		vector4d contributions = vector_mul(vector_sin(contribution_angles), inv_sin_half_angle);

		// When the angle is near zero, sin(half_angle) is near zero and the division is not finite (0 / 0) when the
		// two inputs are equal. Then sin(x * half_angle) / sin(half_angle) is approximately x: we use the linear weights.
		const scalard start_weight = scalar_sub(scalar_set(1.0), alpha);
		const vector4d linear_contributions = vector_set(start_weight, alpha, start_weight, alpha);
		const mask4d is_angle_small = vector_less_than(vector_set(sin_half_angle), vector_set(1.0E-8));
		contributions = vector_select(is_angle_small, linear_contributions, contributions);

		vector4d start_contribution = vector_dup_x(contributions);
		vector4d end_contribution = vector_dup_y(contributions);

		vector4d result = vector_add(vector_mul(start_v, start_contribution), vector_mul(end_v, end_contribution));
		return vector_to_quat(result);
	}
#endif

	/// Returns the spherical interpolation between start and end for a given alpha value.
	/// If the angle between the two inputs is near zero, the function uses the weights (1.0 - alpha) and alpha.
	/// See: https://www.euclideanspace.com/maths/algebra/realNormedAlgebra/quaternions/slerp/index.htm
	/// Perhaps try this someday: http://number-none.com/product/Understanding%20Slerp,%20Then%20Not%20Using%20It/
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_slerp(quatd_arg0 start, quatd_arg1 end, double alpha) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_slerp(mg_shim::mg_cast<MgQuatd>(start), mg_shim::mg_cast<MgQuatd>(end), alpha));
	}

	/// Returns a component wise negated quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_neg(quatd_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		constexpr __m256d signs = RTM_VECTOR4D_MAKE(-0.0, -0.0, -0.0, -0.0);
		return _mm256_xor_pd(input, signs);
#elif defined(RTM_SSE2_INTRINSICS)
		constexpr __m128d signs = RTM_VECTOR2D_MAKE(-0.0, -0.0);
		return quatd{ _mm_xor_pd(input.xy, signs), _mm_xor_pd(input.zw, signs) };
#elif defined(RTM_WASM128_INTRINSICS)
		return quatd{ wasm_f64x2_neg(input.xy), wasm_f64x2_neg(input.zw) };
#elif defined(RTM_NEON64_INTRINSICS)
		return quatd{ vnegq_f64(input.xy), vnegq_f64(input.zw) };
#else
		return vector_to_quat(vector_mul(quat_to_vector(input), -1.0));
#endif
	}

	/// Returns the quaternion logarithm for a 3D rotation.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_rotation_log(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_rotation_log(mg_shim::mg_cast<MgQuatd>(input)));
	}

	/// Returns the quaternion exponential for a 3D rotation.
	/// The result might not be fully normalized if the input is near zero.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_rotation_exp(quatd_arg0 input) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_rotation_exp(mg_shim::mg_cast<MgQuatd>(input)));
	}

	/// \}



	//////////////////////////////////////////////////////////////////////////
	/// \name Conversion to/from axis/angle/euler
	/// \{
	//////////////////////////////////////////////////////////////////////////



	/// Returns the rotation axis and rotation angle that make up the input quaternion.
	RTM_DISABLE_SECURITY_COOKIE_CHECK inline void RTM_SIMD_CALL quat_to_axis_angle(quatd_arg0 input, vector4d& out_axis, double& out_angle) RTM_NO_EXCEPT
	{
		constexpr double epsilon = 1.0E-8;
		constexpr double epsilon_squared = epsilon * epsilon;

		const scalard input_w = scalar_clamp(quat_get_w_as_scalar(input), scalar_set(-1.0), scalar_set(1.0));
		out_angle = scalar_cast(scalar_acos(input_w)) * 2.0;

		const double scale_sq = scalar_max(1.0 - quat_get_w(input) * quat_get_w(input), 0.0);
		out_axis = scale_sq >= epsilon_squared ? vector_mul(quat_to_vector(input), vector_set(scalar_sqrt_reciprocal(scale_sq))) : vector_set(1.0, 0.0, 0.0);
	}

	/// Returns the rotation axis part of the input quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline vector4d RTM_SIMD_CALL quat_get_axis(quatd_arg0 input) RTM_NO_EXCEPT
	{
		constexpr double epsilon = 1.0E-8;
		constexpr double epsilon_squared = epsilon * epsilon;

		const double scale_sq = scalar_max(1.0 - quat_get_w(input) * quat_get_w(input), 0.0);
		return scale_sq >= epsilon_squared ? vector_mul(quat_to_vector(input), vector_set(scalar_sqrt_reciprocal(scale_sq))) : vector_set(1.0, 0.0, 0.0);
	}

	/// Returns the rotation angle part of the input quaternion.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline double RTM_SIMD_CALL quat_get_angle(quatd_arg0 input) RTM_NO_EXCEPT
	{
		const scalard input_w = scalar_clamp(quat_get_w_as_scalar(input), scalar_set(-1.0), scalar_set(1.0));
		return scalar_cast(scalar_acos(input_w)) * 2.0;
	}

	/// Creates a quaternion from a rotation axis and a rotation angle.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_from_axis_angle(vector4d_arg0 axis, double angle) RTM_NO_EXCEPT
	{
		vector4d sincos_ = scalar_sincos(0.5 * angle);
		vector4d sin_ = vector_dup_x(sincos_);
		scalard cos_ = vector_get_y_as_scalar(sincos_);

		return vector_to_quat(vector_set_w(vector_mul(sin_, axis), cos_));
	}

	/// Creates a quaternion from Euler Pitch/Yaw/Roll angles.
	/// Pitch is around the -Y axis (right): a positive pitch turns the X axis (forward) onto the Z axis (up).
	/// Yaw is around the Z axis (up): a positive yaw turns the X axis (forward) onto the Y axis (right).
	/// Roll is around the -X axis (forward): a positive roll turns the Y axis (right) onto the -Z axis (down).
	/// The rotation applies the roll first, then the pitch, then the yaw.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline quatd RTM_SIMD_CALL quat_from_euler(double pitch, double yaw, double roll) RTM_NO_EXCEPT
	{
		return mg_shim::mg_cast<quatd>(mg_quatd_from_euler(pitch, yaw, roll));
	}

	/// \}



	//////////////////////////////////////////////////////////////////////////
	/// \name Comparisons and masking
	/// \{
	//////////////////////////////////////////////////////////////////////////



	/// Returns true if the input quaternion does not contain any NaN or Inf, otherwise false.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline bool RTM_SIMD_CALL quat_is_finite(quatd_arg0 input) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_is_finite(input);
#elif defined(RTM_SSE2_INTRINSICS)
		const __m128i abs_mask = _mm_set_epi64x(0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL);
		__m128d abs_input_xy = _mm_and_pd(input.xy, _mm_castsi128_pd(abs_mask));
		__m128d abs_input_zw = _mm_and_pd(input.zw, _mm_castsi128_pd(abs_mask));

		const __m128d infinity = _mm_set1_pd(std::numeric_limits<double>::infinity());
		__m128d is_infinity_xy = _mm_cmpeq_pd(abs_input_xy, infinity);
		__m128d is_infinity_zw = _mm_cmpeq_pd(abs_input_zw, infinity);

		__m128d is_nan_xy = _mm_cmpneq_pd(input.xy, input.xy);
		__m128d is_nan_zw = _mm_cmpneq_pd(input.zw, input.zw);

		__m128d is_not_finite_xy = _mm_or_pd(is_infinity_xy, is_nan_xy);
		__m128d is_not_finite_zw = _mm_or_pd(is_infinity_zw, is_nan_zw);
		__m128d is_not_finite = _mm_or_pd(is_not_finite_xy, is_not_finite_zw);
		return _mm_movemask_pd(is_not_finite) == 0;
#elif defined(RTM_WASM128_INTRINSICS)
		// The absolute value is less than infinity only if the value is finite: NaN and infinity are false
		const v128_t infinity = wasm_f64x2_splat(std::numeric_limits<double>::infinity());
		return rtm_impl::mask4q_all_true(wasm_f64x2_lt(wasm_f64x2_abs(input.xy), infinity), wasm_f64x2_lt(wasm_f64x2_abs(input.zw), infinity));
#elif defined(RTM_NEON64_INTRINSICS)
		// The absolute value is less than infinity only if the value is finite: NaN and infinity are false
		const float64x2_t infinity = vdupq_n_f64(std::numeric_limits<double>::infinity());
		return rtm_impl::mask4q_all_true(vcltq_f64(vabsq_f64(input.xy), infinity), vcltq_f64(vabsq_f64(input.zw), infinity));
#else
		return scalar_is_finite(quat_get_x(input)) && scalar_is_finite(quat_get_y(input)) && scalar_is_finite(quat_get_z(input)) && scalar_is_finite(quat_get_w(input));
#endif
	}

	/// Returns true if the input quaternion is normalized, otherwise false.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE bool RTM_SIMD_CALL quat_is_normalized(quatd_arg0 input, double threshold = 0.00001) RTM_NO_EXCEPT
	{
		double length_squared = quat_length_squared(input);
		return scalar_abs(length_squared - 1.0) <= threshold;
	}

	/// Returns true if the two quaternions are equal component wise, otherwise false.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE bool RTM_SIMD_CALL quat_are_equal(quatd_arg0 lhs, quatd_arg1 rhs) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return vector_all_equal(lhs, rhs);
#elif defined(RTM_SSE2_INTRINSICS)
		__m128d xy_eq_pd = _mm_cmpeq_pd(lhs.xy, rhs.xy);
		__m128d zw_eq_pd = _mm_cmpeq_pd(lhs.zw, rhs.zw);
		return (_mm_movemask_pd(xy_eq_pd) & _mm_movemask_pd(zw_eq_pd)) == 3;
#elif defined(RTM_WASM128_INTRINSICS)
		return rtm_impl::mask4q_all_true(wasm_f64x2_eq(lhs.xy, rhs.xy), wasm_f64x2_eq(lhs.zw, rhs.zw));
#elif defined(RTM_NEON64_INTRINSICS)
		return rtm_impl::mask4q_all_true(vceqq_f64(lhs.xy, rhs.xy), vceqq_f64(lhs.zw, rhs.zw));
#else
		return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z && lhs.w == rhs.w;
#endif
	}

	/// Returns true if the two quaternions are nearly equal component wise, otherwise false.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE bool RTM_SIMD_CALL quat_near_equal(quatd_arg0 lhs, quatd_arg1 rhs, double threshold = 0.00001) RTM_NO_EXCEPT
	{
		return vector_all_near_equal(quat_to_vector(lhs), quat_to_vector(rhs), threshold);
	}

	/// Returns true if the input quaternion is nearly equal to the identity quaternion
	/// by comparing its rotation angle.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK inline bool RTM_SIMD_CALL quat_near_identity(quatd_arg0 input, double threshold_angle = 2.82729655E-7) RTM_NO_EXCEPT
	{
		// Floating point precision limits the smallest rotation that we can represent.
		// The closest double to 1.0 that is not 1.0 itself gives:
		// acos(0.99999999999999989) * 2.0 = 2.98023224E-8 rad
		//
		// The default threshold uses an error threshold of 1.0E-14:
		// acos(1.0 - 1.0E-14) * 2.0 = 2.82729655E-7 rad
		// acos(1.0 - 1.0E-15) * 2.0 = 8.94069672E-8 rad
		//
		// The error threshold of 1.0E-14 is approximately 90 ulps below 1.0.
		// Arithmetic on a quaternion adds a small number of ulps of error to [w].
		// Thus an identity quaternion that is the result of a few operations still passes.
		//
		// A quatd that comes from float32 data has the precision of a float32.
		// To test such a quaternion, use the float32 threshold of 0.00284714461 rad.
		//
		// See the quatf version of quat_near_identity for the other details.
		const scalard input_w = quat_get_w_as_scalar(input);
		const scalard input_abs_w = scalar_min(scalar_abs(input_w), scalar_set(1.0));
		const double positive_w_angle = scalar_acos(scalar_cast(input_abs_w)) * 2.0;
		return positive_w_angle <= threshold_angle;
	}

	/// Per component selection depending on the mask: mask != 0 ? if_true : if_false
	/// Note that if the mask lanes are not all identical, the resulting quaternion
	/// may not be normalized.
	RTM_NO_DISCARD RTM_DISABLE_SECURITY_COOKIE_CHECK RTM_FORCE_INLINE quatd RTM_SIMD_CALL quat_select(mask4d_arg0 mask, quatd_arg1 if_true, quatd_arg2 if_false) RTM_NO_EXCEPT
	{
#if defined(RTM_AVX_TYPES)
		return _mm256_blendv_pd(if_false, if_true, mask);
#elif defined(RTM_SSE2_INTRINSICS)
		__m128d xy = RTM_VECTOR2D_SELECT(mask.xy, if_true.xy, if_false.xy);
		__m128d zw = RTM_VECTOR2D_SELECT(mask.zw, if_true.zw, if_false.zw);
		return quatd{ xy, zw };
#elif defined(RTM_WASM128_INTRINSICS)
		v128_t xy = RTM_VECTOR2D_SELECT(mask.xy, if_true.xy, if_false.xy);
		v128_t zw = RTM_VECTOR2D_SELECT(mask.zw, if_true.zw, if_false.zw);
		return quatd{ xy, zw };
#elif defined(RTM_NEON64_INTRINSICS)
		float64x2_t xy = RTM_VECTOR2D_SELECT(mask.xy, if_true.xy, if_false.xy);
		float64x2_t zw = RTM_VECTOR2D_SELECT(mask.zw, if_true.zw, if_false.zw);
		return quatd{ xy, zw };
#else
		return quatd{ rtm_impl::select(mask.x, if_true.x, if_false.x), rtm_impl::select(mask.y, if_true.y, if_false.y), rtm_impl::select(mask.z, if_true.z, if_false.z), rtm_impl::select(mask.w, if_true.w, if_false.w) };
#endif
	}

	/// \}

	RTM_IMPL_VERSION_NAMESPACE_END
}

RTM_IMPL_FILE_PRAGMA_POP
