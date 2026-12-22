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

#[inline]
fn fwht_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        if values.len() >= 8 {
            // SAFETY: NEON is part of the aarch64 baseline.
            unsafe { aarch64::fwht_in_place_neon(values) };
            return;
        }
    }
    fwht_in_place_scalar(values);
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

    use super::{FlipSignsFn, flip_signs_scalar};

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

    use super::{FlipSignsFn, flip_signs_scalar};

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

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn fwht_in_place_neon(values: &mut [f32]) {
        let len = values.len();
        debug_assert!(len.is_power_of_two() && len >= 8);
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

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn kacs_walk_neon(values: &mut [f32]) {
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

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rescale_neon(values: &mut [f32], factor: f32) {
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
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { aarch64::kacs_walk_neon(values) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // A fixed-angle (pi/4) plane-rotation-like sweep over paired coordinates:
        // (x, y) -> (x + y, x - y). Up to normalization, this is a 2x2 Hadamard block
        // and corresponds to one Kac-style mixing step.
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

#[inline]
fn rescale(values: &mut [f32], factor: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { aarch64::rescale_neon(values, factor) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // Keep the transform numerically stable and approximately orthonormal.
        for value in values.iter_mut() {
            *value *= factor;
        }
    }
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
