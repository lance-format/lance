// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use num_traits::AsPrimitive;
use rand::RngCore;

// Fast random rotation used by the RabitQ "fast" path.
//
// The transform is a composition of:
// 1) random diagonal sign flips (Rademacher variables),
// 2) FWHT-style mixing on a power-of-two window,
// 3) a Kac-style pairwise mixing step for non-power-of-two dimensions.
//
// Background:
// - Hadamard transform: https://en.wikipedia.org/wiki/Hadamard_transform
// - Fast Walsh-Hadamard transform (FWHT):
//   https://en.wikipedia.org/wiki/Fast_Walsh%E2%80%93Hadamard_transform
// - Rademacher random signs:
//   https://en.wikipedia.org/wiki/Rademacher_distribution
// - Kac-walk-based fast dimension reduction (uses fixed-angle pair rotations):
//   https://arxiv.org/abs/2003.10069
// - Givens / plane rotation:
//   https://en.wikipedia.org/wiki/Givens_rotation
const FAST_ROTATION_ROUNDS: usize = 4;

type FwhtFn = unsafe fn(&mut [f32]);
type KacsWalkFn = unsafe fn(&mut [f32]);
type RescaleFn = unsafe fn(&mut [f32], f32);

lance_core::dispatch! {
    static FWHT: Dispatch<FwhtFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::FWHT_AVX512, x86::FWHT_AVX2, FWHT_SCALAR]
        }
        #[cfg(target_arch = "x86")]
        {
            &[x86::FWHT_AVX2, FWHT_SCALAR]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[aarch64::FWHT_NEON, FWHT_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[FWHT_SCALAR]
        }
    };
}

lance_core::dispatch! {
    static KACS_WALK: Dispatch<KacsWalkFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::KACS_WALK_AVX512, x86::KACS_WALK_AVX2, KACS_WALK_SCALAR]
        }
        #[cfg(target_arch = "x86")]
        {
            &[x86::KACS_WALK_AVX2, KACS_WALK_SCALAR]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[aarch64::KACS_WALK_NEON, KACS_WALK_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[KACS_WALK_SCALAR]
        }
    };
}

lance_core::dispatch! {
    static RESCALE: Dispatch<RescaleFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::RESCALE_AVX512, x86::RESCALE_AVX2, RESCALE_SCALAR]
        }
        #[cfg(target_arch = "x86")]
        {
            &[x86::RESCALE_AVX2, RESCALE_SCALAR]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[aarch64::RESCALE_NEON, RESCALE_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[RESCALE_SCALAR]
        }
    };
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(FWHT_SCALAR: FwhtFn)]
    #[inline]
    fn fwht_in_place_scalar(values: &mut [f32]) {
        // In-place FWHT butterfly network.
        // For each stage, pair entries (x, y) and map to (x + y, x - y).
        // Complexity: O(n log n) operations, no extra heap allocation.
        debug_assert!(values.len().is_power_of_two());
        let mut half = 1usize;
        while half < values.len() {
            let step = half * 2;
            for block in values.chunks_exact_mut(step) {
                let (left, right) = block.split_at_mut(half);
                for (x, y) in left.iter_mut().zip(right.iter_mut()) {
                    let lx = *x;
                    let ry = *y;
                    *x = lx + ry;
                    *y = lx - ry;
                }
            }
            half = step;
        }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(KACS_WALK_SCALAR: KacsWalkFn)]
    #[inline]
    fn kacs_walk_scalar(values: &mut [f32]) {
        let half = values.len() / 2;
        let (left, right) = values.split_at_mut(half);
        for (x, y) in left.iter_mut().zip(right.iter_mut()) {
            let lx = *x;
            let ry = *y;
            *x = lx + ry;
            *y = lx - ry;
        }
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(RESCALE_SCALAR: RescaleFn)]
    #[inline]
    fn rescale_scalar(values: &mut [f32], factor: f32) {
        for value in values.iter_mut() {
            *value *= factor;
        }
    }
}

#[inline]
fn fwht_in_place(values: &mut [f32]) {
    // SAFETY: `FWHT.get()` only returns kernels whose host CPU feature requirements are met.
    unsafe { (FWHT.get().as_fn())(values) };
}

/// Applies a random diagonal matrix with +/-1 entries by toggling the f32
/// sign bit: bit `i` of `signs` (LSB first) flips `values[i]`.
type FlipSignsFn = unsafe fn(&mut [f32], &[u8]);

lance_core::dispatch! {
    static FLIP_SIGNS: Dispatch<FlipSignsFn> = {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            &[x86::FLIP_SIGNS_AVX2, FLIP_SIGNS_SCALAR]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[aarch64::FLIP_SIGNS_NEON, FLIP_SIGNS_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[FLIP_SIGNS_SCALAR]
        }
    };
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(FLIP_SIGNS_SCALAR: FlipSignsFn)]
    #[inline]
    fn flip_signs_scalar(values: &mut [f32], signs: &[u8]) {
        for (byte_idx, &mask) in signs.iter().enumerate() {
            let start = byte_idx * 8;
            if start >= values.len() {
                break;
            }
            let end = (start + 8).min(values.len());
            for (bit_idx, value) in values[start..end].iter_mut().enumerate() {
                let sign_mask = (((mask >> bit_idx) & 1) as u32) << 31;
                *value = f32::from_bits(value.to_bits() ^ sign_mask);
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{
        FlipSignsFn, FwhtFn, KacsWalkFn, RescaleFn, flip_signs_scalar, fwht_in_place_scalar,
    };

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) FWHT_AVX2: FwhtFn)]
        pub(super) fn fwht_in_place_avx2(values: &mut [f32]) {
            let len = values.len();
            debug_assert!(len.is_power_of_two());
            if len < 8 {
                fwht_in_place_scalar(values);
                return;
            }
            let ptr = values.as_mut_ptr();

            // Fused in-register stages half = 1, 2, 4 across 8 floats at a time.
            let mut i = 0;
            while i < len {
                // SAFETY: len is a power of two >= 8 and i advances by 8.
                let mut v = unsafe { _mm256_loadu_ps(ptr.add(i)) };

                // Stage half = 1: (x, y) -> (x + y, x - y)
                let evens = _mm256_moveldup_ps(v);
                let odds = _mm256_movehdup_ps(v);
                let addsub = _mm256_addsub_ps(evens, odds);
                v = _mm256_permute_ps(addsub, 0b10_11_00_01);

                // Stage half = 2: pairs of 2 floats
                let lo2 = _mm256_permute_ps(v, 0x44);
                let hi2 = _mm256_permute_ps(v, 0xEE);
                v = _mm256_blend_ps(_mm256_add_ps(lo2, hi2), _mm256_sub_ps(lo2, hi2), 0xCC);

                // Stage half = 4: pairs of 4 floats (128-bit lanes)
                let lo4 = _mm256_permute2f128_ps(v, v, 0x00);
                let hi4 = _mm256_permute2f128_ps(v, v, 0x11);
                v = _mm256_blend_ps(_mm256_add_ps(lo4, hi4), _mm256_sub_ps(lo4, hi4), 0xF0);

                // SAFETY: ptr.add(i) covers the same 8 writable floats loaded above.
                unsafe { _mm256_storeu_ps(ptr.add(i), v) };
                i += 8;
            }

            // Stages half >= 8: direct 8-wide AVX2 butterflies.
            let mut half = 8usize;
            while half < len {
                let step = half * 2;
                let mut base = 0;
                while base < len {
                    let mut j = 0;
                    while j < half {
                        // SAFETY: half is a multiple of 8 and base + step <= len.
                        unsafe {
                            let l_ptr = ptr.add(base + j);
                            let r_ptr = ptr.add(base + half + j);
                            let lv = _mm256_loadu_ps(l_ptr);
                            let rv = _mm256_loadu_ps(r_ptr);
                            _mm256_storeu_ps(l_ptr, _mm256_add_ps(lv, rv));
                            _mm256_storeu_ps(r_ptr, _mm256_sub_ps(lv, rv));
                        }
                        j += 8;
                    }
                    base += step;
                }
                half = step;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) FWHT_AVX512: FwhtFn)]
        pub(super) fn fwht_in_place_avx512(values: &mut [f32]) {
            let len = values.len();
            debug_assert!(len.is_power_of_two());
            if len < 16 {
                fwht_in_place_scalar(values);
                return;
            }
            let ptr = values.as_mut_ptr();

            // Fused in-register stages half = 1, 2, 4, 8 across 16 floats at a time.
            let mut i = 0;
            while i < len {
                // SAFETY: len is a power of two >= 16 and i advances by 16.
                let mut v = unsafe { _mm512_loadu_ps(ptr.add(i)) };

                // Stage half = 1
                let evens = _mm512_moveldup_ps(v);
                let odds = _mm512_movehdup_ps(v);
                v = _mm512_mask_sub_ps(_mm512_add_ps(evens, odds), 0xAAAA, evens, odds);

                // Stage half = 2
                let lo2 = _mm512_permute_ps(v, 0x44);
                let hi2 = _mm512_permute_ps(v, 0xEE);
                v = _mm512_mask_sub_ps(_mm512_add_ps(lo2, hi2), 0xCCCC, lo2, hi2);

                // Stage half = 4 (128-bit lane pairs: [L0,L0,L2,L2] vs [L1,L1,L3,L3])
                let lo4 = _mm512_shuffle_f32x4(v, v, 0xA0);
                let hi4 = _mm512_shuffle_f32x4(v, v, 0xF5);
                v = _mm512_mask_sub_ps(_mm512_add_ps(lo4, hi4), 0xF0F0, lo4, hi4);

                // Stage half = 8 (256-bit lane pairs: [L0,L1,L0,L1] vs [L2,L3,L2,L3])
                let lo8 = _mm512_shuffle_f32x4(v, v, 0x44);
                let hi8 = _mm512_shuffle_f32x4(v, v, 0xEE);
                v = _mm512_mask_sub_ps(_mm512_add_ps(lo8, hi8), 0xFF00, lo8, hi8);

                // SAFETY: ptr.add(i) covers the same 16 writable floats loaded above.
                unsafe { _mm512_storeu_ps(ptr.add(i), v) };
                i += 16;
            }

            // Stages half >= 16: direct 16-wide AVX-512 butterflies.
            let mut half = 16usize;
            while half < len {
                let step = half * 2;
                let mut base = 0;
                while base < len {
                    let mut j = 0;
                    while j < half {
                        // SAFETY: half is a multiple of 16 and base + step <= len.
                        unsafe {
                            let l_ptr = ptr.add(base + j);
                            let r_ptr = ptr.add(base + half + j);
                            let lv = _mm512_loadu_ps(l_ptr);
                            let rv = _mm512_loadu_ps(r_ptr);
                            _mm512_storeu_ps(l_ptr, _mm512_add_ps(lv, rv));
                            _mm512_storeu_ps(r_ptr, _mm512_sub_ps(lv, rv));
                        }
                        j += 16;
                    }
                    base += step;
                }
                half = step;
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) KACS_WALK_AVX2: KacsWalkFn)]
        pub(super) fn kacs_walk_avx2(values: &mut [f32]) {
            let half = values.len() / 2;
            let ptr = values.as_mut_ptr();
            let simd_len = half & !7;
            let mut i = 0;
            while i < simd_len {
                // SAFETY: i + 8 <= half and half + i + 8 <= values.len().
                unsafe {
                    let l_ptr = ptr.add(i);
                    let r_ptr = ptr.add(half + i);
                    let lv = _mm256_loadu_ps(l_ptr);
                    let rv = _mm256_loadu_ps(r_ptr);
                    _mm256_storeu_ps(l_ptr, _mm256_add_ps(lv, rv));
                    _mm256_storeu_ps(r_ptr, _mm256_sub_ps(lv, rv));
                }
                i += 8;
            }
            while i < half {
                // SAFETY: i < half and half + i < values.len().
                unsafe {
                    let lx = *ptr.add(i);
                    let ry = *ptr.add(half + i);
                    *ptr.add(i) = lx + ry;
                    *ptr.add(half + i) = lx - ry;
                }
                i += 1;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) KACS_WALK_AVX512: KacsWalkFn)]
        pub(super) fn kacs_walk_avx512(values: &mut [f32]) {
            let half = values.len() / 2;
            let ptr = values.as_mut_ptr();
            let simd_len = half & !15;
            let mut i = 0;
            while i < simd_len {
                // SAFETY: i + 16 <= half and half + i + 16 <= values.len().
                unsafe {
                    let l_ptr = ptr.add(i);
                    let r_ptr = ptr.add(half + i);
                    let lv = _mm512_loadu_ps(l_ptr);
                    let rv = _mm512_loadu_ps(r_ptr);
                    _mm512_storeu_ps(l_ptr, _mm512_add_ps(lv, rv));
                    _mm512_storeu_ps(r_ptr, _mm512_sub_ps(lv, rv));
                }
                i += 16;
            }
            while i < half {
                // SAFETY: i < half and half + i < values.len().
                unsafe {
                    let lx = *ptr.add(i);
                    let ry = *ptr.add(half + i);
                    *ptr.add(i) = lx + ry;
                    *ptr.add(half + i) = lx - ry;
                }
                i += 1;
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) RESCALE_AVX2: RescaleFn)]
        pub(super) fn rescale_avx2(values: &mut [f32], factor: f32) {
            let len = values.len();
            let ptr = values.as_mut_ptr();
            let fvec = _mm256_set1_ps(factor);
            let simd_len = len & !15;
            let mut i = 0;
            while i < simd_len {
                // SAFETY: i + 16 <= len.
                unsafe {
                    let p0 = ptr.add(i);
                    let p1 = ptr.add(i + 8);
                    _mm256_storeu_ps(p0, _mm256_mul_ps(_mm256_loadu_ps(p0), fvec));
                    _mm256_storeu_ps(p1, _mm256_mul_ps(_mm256_loadu_ps(p1), fvec));
                }
                i += 16;
            }
            while i + 8 <= len {
                // SAFETY: i + 8 <= len.
                unsafe {
                    let p = ptr.add(i);
                    _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), fvec));
                }
                i += 8;
            }
            while i < len {
                // SAFETY: i < len.
                unsafe { *ptr.add(i) *= factor };
                i += 1;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    lance_core::target_kernel! {
        #[target_features("avx512f")]
        #[candidate(pub(super) RESCALE_AVX512: RescaleFn)]
        pub(super) fn rescale_avx512(values: &mut [f32], factor: f32) {
            let len = values.len();
            let ptr = values.as_mut_ptr();
            let fvec = _mm512_set1_ps(factor);
            let simd_len = len & !31;
            let mut i = 0;
            while i < simd_len {
                // SAFETY: i + 32 <= len.
                unsafe {
                    let p0 = ptr.add(i);
                    let p1 = ptr.add(i + 16);
                    _mm512_storeu_ps(p0, _mm512_mul_ps(_mm512_loadu_ps(p0), fvec));
                    _mm512_storeu_ps(p1, _mm512_mul_ps(_mm512_loadu_ps(p1), fvec));
                }
                i += 32;
            }
            while i + 16 <= len {
                // SAFETY: i + 16 <= len.
                unsafe {
                    let p = ptr.add(i);
                    _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_loadu_ps(p), fvec));
                }
                i += 16;
            }
            while i < len {
                // SAFETY: i < len.
                unsafe { *ptr.add(i) *= factor };
                i += 1;
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) FLIP_SIGNS_AVX2: FlipSignsFn)]
        pub(super) fn flip_signs_avx2(values: &mut [f32], signs: &[u8]) {
            // Vectorized variant of `flip_signs_scalar`: consume 8 f32 values per AVX2 lane.
            // The sign mask is expanded from one byte to 8 lane-wise sign-bit masks.
            let full_chunks = values.len() / 8;
            let bit_select = _mm256_setr_epi32(0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
            let sign_flip = _mm256_set1_epi32(0x80000000u32 as i32);

            for (chunk_idx, &mask) in signs.iter().take(full_chunks).enumerate() {
                let mask = mask as i32;
                let mask_bits = _mm256_set1_epi32(mask);
                let test = _mm256_and_si256(mask_bits, bit_select);
                let cmp = _mm256_cmpeq_epi32(test, bit_select);
                let xor_mask = _mm256_and_si256(cmp, sign_flip);

                // SAFETY: chunk_idx < values.len() / 8 leaves eight readable
                // and writable floats; AVX2 is enabled and alignment is not required.
                let ptr = unsafe { values.as_mut_ptr().add(chunk_idx * 8) };
                // SAFETY: ptr addresses the eight-float chunk established above.
                let vec = unsafe { _mm256_loadu_ps(ptr) };
                let out = _mm256_xor_ps(vec, _mm256_castsi256_ps(xor_mask));
                // SAFETY: ptr addresses that same writable eight-float chunk.
                unsafe { _mm256_storeu_ps(ptr, out) };
            }

            if full_chunks * 8 < values.len() {
                flip_signs_scalar(&mut values[full_chunks * 8..], &signs[full_chunks..]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    use super::{
        FlipSignsFn, FwhtFn, KacsWalkFn, RescaleFn, flip_signs_scalar, fwht_in_place_scalar,
    };

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) FLIP_SIGNS_NEON: FlipSignsFn)]
        pub(super) fn flip_signs_neon(values: &mut [f32], signs: &[u8]) {
            let full_chunks = values.len() / 8;
            // SAFETY: each temporary array contains four initialized u32 values
            // and remains live for the unaligned NEON load.
            let bit_select_lo = unsafe { vld1q_u32([0x01u32, 0x02, 0x04, 0x08].as_ptr()) };
            // SAFETY: this temporary also contains four initialized u32 values
            // and remains live for the unaligned NEON load.
            let bit_select_hi = unsafe { vld1q_u32([0x10u32, 0x20, 0x40, 0x80].as_ptr()) };
            let sign_flip = vdupq_n_u32(0x8000_0000);

            for (chunk_idx, &mask) in signs.iter().take(full_chunks).enumerate() {
                let mask_vec = vdupq_n_u32(mask as u32);
                let flip_lo = vandq_u32(vtstq_u32(mask_vec, bit_select_lo), sign_flip);
                let flip_hi = vandq_u32(vtstq_u32(mask_vec, bit_select_hi), sign_flip);

                // SAFETY: chunk_idx < values.len() / 8 leaves eight floats;
                // f32 and u32 have the same size and alignment.
                let ptr = unsafe { values.as_mut_ptr().add(chunk_idx * 8) as *mut u32 };
                // SAFETY: ptr addresses the first four floats in that chunk.
                let v0 = unsafe { vld1q_u32(ptr) };
                // SAFETY: ptr + 4 addresses the second four floats in that chunk.
                let v1 = unsafe { vld1q_u32(ptr.add(4)) };
                // SAFETY: both stores cover the same eight readable/writable floats.
                unsafe {
                    vst1q_u32(ptr, veorq_u32(v0, flip_lo));
                    vst1q_u32(ptr.add(4), veorq_u32(v1, flip_hi));
                }
            }

            if full_chunks * 8 < values.len() {
                flip_signs_scalar(&mut values[full_chunks * 8..], &signs[full_chunks..]);
            }
        }
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) FWHT_NEON: FwhtFn)]
        pub(super) fn fwht_in_place_neon(values: &mut [f32]) {
        let len = values.len();
        debug_assert!(len.is_power_of_two());
        if len < 8 {
            fwht_in_place_scalar(values);
            return;
        }
        let ptr = values.as_mut_ptr();

        // Stage half = 1: pair (2k, 2k+1) across 8 floats per iteration.
        let mut i = 0;
        while i < len {
            // SAFETY: len is a multiple of eight and i < len, so four floats remain.
            let v0 = unsafe { vld1q_f32(ptr.add(i)) };
            // SAFETY: the same loop bound leaves four more floats at i + 4.
            let v1 = unsafe { vld1q_f32(ptr.add(i + 4)) };
            let evens = vuzp1q_f32(v0, v1);
            let odds = vuzp2q_f32(v0, v1);
            let sums = vaddq_f32(evens, odds);
            let diffs = vsubq_f32(evens, odds);
            // SAFETY: both stores cover the eight floats loaded above.
            unsafe {
                vst1q_f32(ptr.add(i), vzip1q_f32(sums, diffs));
                vst1q_f32(ptr.add(i + 4), vzip2q_f32(sums, diffs));
            }
            i += 8;
        }

        // Stage half = 2: pair (4k..4k+2, 4k+2..4k+4) across 8 floats per iteration.
        let mut i = 0;
        while i < len {
            // SAFETY: len is a multiple of eight and i < len, so four floats remain.
            let v0 = unsafe { vld1q_f32(ptr.add(i)) };
            // SAFETY: the same loop bound leaves four more floats at i + 4.
            let v1 = unsafe { vld1q_f32(ptr.add(i + 4)) };
            let left = vcombine_f32(vget_low_f32(v0), vget_low_f32(v1));
            let right = vcombine_f32(vget_high_f32(v0), vget_high_f32(v1));
            let sums = vaddq_f32(left, right);
            let diffs = vsubq_f32(left, right);
            // SAFETY: both stores cover the eight floats loaded above.
            unsafe {
                vst1q_f32(
                    ptr.add(i),
                    vcombine_f32(vget_low_f32(sums), vget_low_f32(diffs)),
                );
                vst1q_f32(
                    ptr.add(i + 4),
                    vcombine_f32(vget_high_f32(sums), vget_high_f32(diffs)),
                );
            }
            i += 8;
        }

        // Stages half >= 4: direct 4-wide NEON butterflies.
        let mut half = 4usize;
        while half < len {
            let step = half * 2;
            let mut base = 0;
            while base < len {
                let mut j = 0;
                while j < half {
                    // SAFETY: base + j < base + half <= len for every power-of-two stage.
                    let l_ptr = unsafe { ptr.add(base + j) };
                    // SAFETY: base + half + j < base + step <= len in this block.
                    let r_ptr = unsafe { ptr.add(base + half + j) };
                    // SAFETY: j advances by four up to half, leaving four floats at l_ptr.
                    let lv = unsafe { vld1q_f32(l_ptr) };
                    // SAFETY: the same bound leaves four floats at r_ptr.
                    let rv = unsafe { vld1q_f32(r_ptr) };
                    // SAFETY: both stores cover the disjoint four-float runs loaded above.
                    unsafe {
                        vst1q_f32(l_ptr, vaddq_f32(lv, rv));
                        vst1q_f32(r_ptr, vsubq_f32(lv, rv));
                    }
                    j += 4;
                }
                base += step;
            }
            half = step;
        }
        }
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) KACS_WALK_NEON: KacsWalkFn)]
        pub(super) fn kacs_walk_neon(values: &mut [f32]) {
        let half = values.len() / 2;
        let ptr = values.as_mut_ptr();
        let simd_len = half & !3;
        let mut i = 0;
        while i < simd_len {
            // SAFETY: i < simd_len leaves four floats in the left half.
            let lv = unsafe { vld1q_f32(ptr.add(i)) };
            // SAFETY: half + i + 4 <= 2 * half <= values.len().
            let rv = unsafe { vld1q_f32(ptr.add(half + i)) };
            // SAFETY: both stores cover the disjoint four-float runs loaded above.
            unsafe {
                vst1q_f32(ptr.add(i), vaddq_f32(lv, rv));
                vst1q_f32(ptr.add(half + i), vsubq_f32(lv, rv));
            }
            i += 4;
        }
        while i < half {
            // SAFETY: i < half and half + i < values.len(), so both scalar
            // loads and stores address distinct elements of values.
            unsafe {
                let lx = *ptr.add(i);
                let ry = *ptr.add(half + i);
                *ptr.add(i) = lx + ry;
                *ptr.add(half + i) = lx - ry;
            }
            i += 1;
        }
        }
    }

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) RESCALE_NEON: RescaleFn)]
        pub(super) fn rescale_neon(values: &mut [f32], factor: f32) {
        let len = values.len();
        let ptr = values.as_mut_ptr();
        let fvec = vdupq_n_f32(factor);
        let simd_len = len & !7;
        let mut i = 0;
        while i < simd_len {
            // SAFETY: i < simd_len leaves eight floats, including four at i.
            let v0 = unsafe { vld1q_f32(ptr.add(i)) };
            // SAFETY: the same bound leaves four floats at i + 4.
            let v1 = unsafe { vld1q_f32(ptr.add(i + 4)) };
            // SAFETY: both stores cover the eight floats loaded above.
            unsafe {
                vst1q_f32(ptr.add(i), vmulq_f32(v0, fvec));
                vst1q_f32(ptr.add(i + 4), vmulq_f32(v1, fvec));
            }
            i += 8;
        }
        while i < len {
            // SAFETY: i < len, so this scalar element is readable and writable.
            unsafe {
                *ptr.add(i) *= factor;
            }
            i += 1;
        }
        }
    }
}

#[inline]
fn flip_signs(values: &mut [f32], signs: &[u8]) {
    debug_assert!(signs.len() * 8 >= values.len());
    // `CpuFeatures` has no runtime detection on 32-bit x86, so `FLIP_SIGNS`
    // would only pick AVX2 there when the build enables it; check directly.
    #[cfg(target_arch = "x86")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the host supports AVX2.
        unsafe { x86::flip_signs_avx2(values, signs) };
        return;
    }
    FLIP_SIGNS.get().call(values, signs);
}

#[inline]
fn kacs_walk(values: &mut [f32]) {
    // SAFETY: `KACS_WALK.get()` only returns kernels whose host CPU feature requirements are met.
    unsafe { (KACS_WALK.get().as_fn())(values) };
}

#[inline]
fn rescale(values: &mut [f32], factor: f32) {
    // SAFETY: `RESCALE.get()` only returns kernels whose host CPU feature requirements are met.
    unsafe { (RESCALE.get().as_fn())(values, factor) };
}

#[inline]
fn sign_bytes_per_round(dim: usize) -> usize {
    dim.div_ceil(8)
}

pub(crate) fn fast_rotation_signs_len(dim: usize) -> usize {
    FAST_ROTATION_ROUNDS * sign_bytes_per_round(dim)
}

pub fn random_fast_rotation_signs(dim: usize) -> Vec<u8> {
    // Each round needs one random sign bit per dimension.
    let mut signs = vec![0u8; fast_rotation_signs_len(dim)];
    rand::rng().fill_bytes(&mut signs);
    signs
}

#[inline]
pub fn apply_fast_rotation<T: AsPrimitive<f32>>(input: &[T], output: &mut [f32], signs: &[u8]) {
    // Fast random rotation pipeline, aligned with RaBitQ-Library's FhtKacRotator:
    // - power-of-two dims: repeat [random signs -> FWHT -> scale] for 4 rounds
    // - non-power-of-two dims: alternate FWHT on head/tail + Kac mixing
    //
    // This keeps the fast path matrix-free: no dense orthogonal matrix materialization.
    let dim = output.len();
    let input_len = input.len().min(dim);
    output[..input_len]
        .iter_mut()
        .zip(input[..input_len].iter())
        .for_each(|(dst, src)| *dst = src.as_());
    if input_len < dim {
        output[input_len..].fill(0.0);
    }

    apply_fast_rotation_in_place(output, signs);
}

#[inline]
pub fn apply_fast_rotation_in_place(output: &mut [f32], signs: &[u8]) {
    let dim = output.len();
    let bytes_per_round = sign_bytes_per_round(dim);
    debug_assert_eq!(signs.len(), FAST_ROTATION_ROUNDS * bytes_per_round);
    if dim == 0 {
        return;
    }

    let trunc_dim = 1usize << dim.ilog2();
    let scale = 1.0f32 / (trunc_dim as f32).sqrt();
    if trunc_dim == dim {
        for round in 0..FAST_ROTATION_ROUNDS {
            let offset = round * bytes_per_round;
            flip_signs(output, &signs[offset..offset + bytes_per_round]);
            fwht_in_place(output);
            rescale(output, scale);
        }
        return;
    }

    let start = dim - trunc_dim;
    for round in 0..FAST_ROTATION_ROUNDS {
        let offset = round * bytes_per_round;
        flip_signs(output, &signs[offset..offset + bytes_per_round]);

        if round % 2 == 0 {
            let head = &mut output[..trunc_dim];
            fwht_in_place(head);
            rescale(head, scale);
        } else {
            let tail = &mut output[start..];
            fwht_in_place(tail);
            rescale(tail, scale);
        }

        kacs_walk(output);
    }

    // Matches RaBitQ-Library FhtKacRotator behavior for non-power-of-two dimensions.
    // The extra factor compensates the alternating truncated FWHT + Kac steps above.
    rescale(output, 0.25);
}

#[cfg(test)]
mod tests {
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    use rstest::rstest;

    use super::*;

    #[test]
    fn test_fast_rotation_sign_bytes() {
        assert_eq!(random_fast_rotation_signs(128).len(), 64);
        assert_eq!(random_fast_rotation_signs(130).len(), 68);
    }

    /// Every host-supported sign-flip kernel matches a per-element reference
    /// bit for bit, across full 8-lane chunks and tails.
    #[rstest::rstest]
    fn test_flip_signs_candidates_match_reference(
        #[values(0, 1, 7, 8, 9, 15, 16, 17, 64, 129)] len: usize,
    ) {
        let values: Vec<f32> = (0..len).map(|i| i as f32 - 3.5).collect();
        let signs = random_fast_rotation_signs(len);
        let signs = &signs[..sign_bytes_per_round(len)];
        let expected: Vec<u32> = values
            .iter()
            .enumerate()
            .map(|(i, v)| v.to_bits() ^ (u32::from((signs[i / 8] >> (i % 8)) & 1) << 31))
            .collect();
        for candidate in FLIP_SIGNS.candidates() {
            let Some(kernel) = candidate.kernel() else {
                continue;
            };
            let mut actual = values.clone();
            kernel.call(&mut actual, signs);
            let actual: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual, expected, "{} len={len}", candidate.name());
        }
    }

    #[rstest::rstest]
    fn test_fwht_candidates_match_scalar_bit_exact(
        #[values(2, 4, 8, 16, 32, 64, 128, 512, 1024)] len: usize,
    ) {
        let mut rng = SmallRng::seed_from_u64(0x9e37_79b9 + len as u64);
        let input: Vec<f32> = (0..len).map(|_| rng.random_range(-3.5..3.5)).collect();
        let mut expected = input.clone();
        fwht_in_place_scalar(&mut expected);
        let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
        for candidate in FWHT.candidates() {
            let Some(kernel) = candidate.kernel() else {
                continue;
            };
            let mut actual = input.clone();
            // SAFETY: `candidate.kernel()` only returns kernels supported by the host CPU.
            unsafe { (kernel.as_fn())(&mut actual) };
            let actual_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits, "{} len={len}", candidate.name());
        }
    }

    #[rstest::rstest]
    fn test_kacs_walk_and_rescale_candidates_match_scalar_bit_exact(
        #[values(8, 16, 24, 128, 200, 1024, 1536)] len: usize,
    ) {
        let mut rng = SmallRng::seed_from_u64(0x517c_c1b7 + len as u64);
        let input: Vec<f32> = (0..len).map(|_| rng.random_range(-2.5..2.5)).collect();

        let mut expected_kac = input.clone();
        kacs_walk_scalar(&mut expected_kac);
        let expected_kac_bits: Vec<u32> = expected_kac.iter().map(|v| v.to_bits()).collect();
        for candidate in KACS_WALK.candidates() {
            let Some(kernel) = candidate.kernel() else {
                continue;
            };
            let mut actual = input.clone();
            // SAFETY: `candidate.kernel()` only returns kernels supported by the host CPU.
            unsafe { (kernel.as_fn())(&mut actual) };
            let actual_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                actual_bits,
                expected_kac_bits,
                "{} len={len}",
                candidate.name()
            );
        }

        let factor = 0.03125f32;
        let mut expected_scale = input.clone();
        rescale_scalar(&mut expected_scale, factor);
        let expected_scale_bits: Vec<u32> = expected_scale.iter().map(|v| v.to_bits()).collect();
        for candidate in RESCALE.candidates() {
            let Some(kernel) = candidate.kernel() else {
                continue;
            };
            let mut actual = input.clone();
            // SAFETY: `candidate.kernel()` only returns kernels supported by the host CPU.
            unsafe { (kernel.as_fn())(&mut actual, factor) };
            let actual_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                actual_bits,
                expected_scale_bits,
                "{} len={len}",
                candidate.name()
            );
        }
    }

    #[test]
    fn test_fast_rotation_preserves_shape() {
        let input = vec![1.0f32; 129];
        let mut output = vec![0.0f32; 129];
        let signs = random_fast_rotation_signs(129);
        apply_fast_rotation(&input, &mut output, &signs);
        assert_eq!(output.len(), 129);
    }

    /// Deterministic sign bytes so sign-flip decisions are reproducible.
    fn deterministic_signs(dim: usize) -> Vec<u8> {
        (0..fast_rotation_signs_len(dim))
            .map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8)
            .collect()
    }

    /// RaBitQ's error bounds require the rotation to be orthonormal.
    ///
    /// Applying the transform to every basis vector yields the rotation matrix
    /// column by column; `R^T R` must then be the identity. This covers both
    /// the power-of-two FWHT path and the truncated FWHT plus Kac path (e.g.
    /// 24 and 200), where a wrong scale factor would otherwise go unnoticed.
    fn assert_orthonormal(dim: usize) {
        let signs = deterministic_signs(dim);
        let mut rotation = vec![0.0f32; dim * dim];
        let mut basis = vec![0.0f32; dim];
        for i in 0..dim {
            basis.fill(0.0);
            basis[i] = 1.0;
            apply_fast_rotation(&basis, &mut rotation[i * dim..(i + 1) * dim], &signs);
        }

        for i in 0..dim {
            for j in 0..dim {
                let dot: f64 = (0..dim)
                    .map(|k| f64::from(rotation[i * dim + k]) * f64::from(rotation[j * dim + k]))
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-4,
                    "dim={dim}: column dot product ({i}, {j}) = {dot}, expected {expected}"
                );
            }
        }
    }

    // Power-of-two dimensions use plain FWHT rounds; the others exercise the
    // truncated FWHT plus Kac path. RaBitQ only accepts dimensions divisible
    // by 8.
    #[rstest]
    #[case::dim8(8)]
    #[case::dim16(16)]
    #[case::dim24(24)]
    #[case::dim32(32)]
    #[case::dim128(128)]
    #[case::dim200(200)]
    #[case::dim256(256)]
    fn test_fast_rotation_is_orthonormal(#[case] dim: usize) {
        assert_orthonormal(dim);
    }

    /// Random inputs must keep their norm under the rotation.
    ///
    /// `R^T R = I` is checked above; this covers the error-bound assumption
    /// on arbitrary vectors, including the truncated FWHT plus Kac path.
    #[rstest]
    #[case::dim8(8)]
    #[case::dim16(16)]
    #[case::dim24(24)]
    #[case::dim32(32)]
    #[case::dim128(128)]
    #[case::dim200(200)]
    #[case::dim256(256)]
    fn test_fast_rotation_preserves_vector_norms(#[case] dim: usize) {
        let mut rng = SmallRng::seed_from_u64(42);
        let signs = deterministic_signs(dim);
        for _ in 0..8 {
            let input: Vec<f32> = (0..dim).map(|_| rng.random::<f32>() - 0.5).collect();
            let mut output = vec![0.0f32; dim];
            apply_fast_rotation(&input, &mut output, &signs);
            let in_sq: f32 = input.iter().map(|v| v * v).sum();
            let out_sq: f32 = output.iter().map(|v| v * v).sum();
            assert!(
                (in_sq - out_sq).abs() < 1e-5 * in_sq.max(1.0),
                "dim={dim}: input norm {in_sq}, output norm {out_sq}"
            );
        }
    }

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(7)]
    #[case(8)]
    #[case(9)]
    #[case(15)]
    #[case(16)]
    #[case(17)]
    #[case(24)]
    #[case(64)]
    #[case(128)]
    #[case(129)]
    #[case(200)]
    #[case(1024)]
    #[case(1536)]
    fn test_fast_rotation_in_place_matches_scalar_reference_bit_for_bit(#[case] dim: usize) {
        fn scalar_kacs_walk(values: &mut [f32]) {
            let half = values.len() / 2;
            let (left, right) = values.split_at_mut(half);
            for (x, y) in left.iter_mut().zip(right.iter_mut()) {
                let lx = *x;
                let ry = *y;
                *x = lx + ry;
                *y = lx - ry;
            }
        }
        fn scalar_rescale(values: &mut [f32], factor: f32) {
            for value in values.iter_mut() {
                *value *= factor;
            }
        }
        fn scalar_reference(output: &mut [f32], signs: &[u8]) {
            let dim = output.len();
            if dim == 0 {
                return;
            }
            let bytes_per_round = sign_bytes_per_round(dim);
            let trunc_dim = 1usize << dim.ilog2();
            let scale = 1.0f32 / (trunc_dim as f32).sqrt();
            if trunc_dim == dim {
                for round in 0..FAST_ROTATION_ROUNDS {
                    let offset = round * bytes_per_round;
                    flip_signs_scalar(output, &signs[offset..offset + bytes_per_round]);
                    fwht_in_place_scalar(output);
                    scalar_rescale(output, scale);
                }
                return;
            }
            let start = dim - trunc_dim;
            for round in 0..FAST_ROTATION_ROUNDS {
                let offset = round * bytes_per_round;
                flip_signs_scalar(output, &signs[offset..offset + bytes_per_round]);
                if round % 2 == 0 {
                    let head = &mut output[..trunc_dim];
                    fwht_in_place_scalar(head);
                    scalar_rescale(head, scale);
                } else {
                    let tail = &mut output[start..];
                    fwht_in_place_scalar(tail);
                    scalar_rescale(tail, scale);
                }
                scalar_kacs_walk(output);
            }
            scalar_rescale(output, 0.25);
        }

        let mut rng = SmallRng::seed_from_u64(0x9e37_79b9 ^ dim as u64);
        let input: Vec<f32> = (0..dim)
            .map(|_| rng.random_range(-2.0f32..2.0f32))
            .collect();
        let signs = deterministic_signs(dim);

        let mut expected = input.clone();
        scalar_reference(&mut expected, &signs);

        let mut actual = input;
        apply_fast_rotation_in_place(&mut actual, &signs);

        let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
        let actual_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits, "dim={dim}");
    }
}
