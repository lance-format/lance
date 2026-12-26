// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pairwise intersection of the sorted, distinct DocIDs in posting blocks.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_movemask_ps, _mm_or_si128, _mm_shuffle_epi32,
};

/// Appends the DocIDs present in both sorted, distinct inputs to `out`.
type IntersectFn = unsafe fn(&[u32], &[u32], &mut Vec<u32>);

lance_core::dispatch! {
    static INTERSECT: Dispatch<IntersectFn> = {
        #[cfg(target_arch = "x86_64")]
        {
            &[x86::INTERSECT_AVX2, INTERSECT_SCALAR]
        }
        #[cfg(target_arch = "aarch64")]
        {
            &[aarch64::INTERSECT_NEON, INTERSECT_SCALAR]
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &[INTERSECT_SCALAR]
        }
    };
}

#[inline]
pub(super) fn intersect(left: &[u32], right: &[u32], out: &mut Vec<u32>) {
    out.clear();
    out.reserve(left.len().min(right.len()));
    INTERSECT.get().call(left, right, out);
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(INTERSECT_SCALAR: IntersectFn)]
    #[inline]
    fn intersect_scalar(left: &[u32], right: &[u32], out: &mut Vec<u32>) {
        let (mut a, mut b) = (0, 0);
        while a < left.len() && b < right.len() {
            match left[a].cmp(&right[b]) {
                std::cmp::Ordering::Less => a += 1,
                std::cmp::Ordering::Greater => b += 1,
                std::cmp::Ordering::Equal => {
                    out.push(left[a]);
                    a += 1;
                    b += 1;
                }
            }
        }
    }
}

/// Compare all 4 x 4 document pairs. The narrow path only needs the left
/// mask. Inlining lets it drop the inverse rotations for the right mask.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn tile_masks(left_docs: __m128i, right_docs: __m128i) -> (usize, usize) {
    let m0 = _mm_cmpeq_epi32(left_docs, right_docs);
    let m1 = _mm_cmpeq_epi32(left_docs, _mm_shuffle_epi32::<0x39>(right_docs));
    let m2 = _mm_cmpeq_epi32(left_docs, _mm_shuffle_epi32::<0x4e>(right_docs));
    let m3 = _mm_cmpeq_epi32(left_docs, _mm_shuffle_epi32::<0x93>(right_docs));
    let left = _mm_or_si128(_mm_or_si128(m0, m1), _mm_or_si128(m2, m3));
    // Undo the three rotations to get the same matches in B's
    // coordinates. Sorted, distinct inputs pair the hits by rank.
    let right = _mm_or_si128(
        _mm_or_si128(m0, _mm_shuffle_epi32::<0x93>(m1)),
        _mm_or_si128(_mm_shuffle_epi32::<0x4e>(m2), _mm_shuffle_epi32::<0x39>(m3)),
    );
    let ml = _mm_movemask_ps(_mm_castsi128_ps(left)) as usize;
    let mr = _mm_movemask_ps(_mm_castsi128_ps(right)) as usize;
    (ml, mr)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::_mm_loadu_si128;

    use super::{IntersectFn, intersect_scalar, tile_masks};

    lance_core::target_kernel! {
        #[target_features("avx2")]
        #[candidate(pub(super) INTERSECT_AVX2: IntersectFn)]
        fn intersect_avx2(left: &[u32], right: &[u32], out: &mut Vec<u32>) {
            let (mut a, mut b) = (0, 0);
            while a + 4 <= left.len() && b + 4 <= right.len() {
                let a_max = left[a + 3];
                let b_max = right[b + 3];
                if a_max < right[b] {
                    a += 4;
                    continue;
                }
                if b_max < left[a] {
                    b += 4;
                    continue;
                }
                // Compare every lane in the left tile with every lane in the right
                // tile. Equality needs no signedness conversion for high DocIDs.
                // SAFETY: both slices have at least four entries at these offsets;
                // unaligned loads are permitted.
                let (av, bv) = unsafe {
                    (
                        _mm_loadu_si128(left.as_ptr().add(a).cast()),
                        _mm_loadu_si128(right.as_ptr().add(b).cast()),
                    )
                };
                let mut mask = tile_masks(av, bv).0;
                while mask != 0 {
                    out.push(left[a + mask.trailing_zeros() as usize]);
                    mask &= mask - 1;
                }
                // Retain the tile with the larger maximum: its remaining documents
                // may match the next tile on the other side. Distinct sorted inputs
                // ensure emitted matches remain ordered and cannot be repeated.
                a += usize::from(a_max <= b_max) * 4;
                b += usize::from(b_max <= a_max) * 4;
            }
            intersect_scalar(&left[a..], &right[b..], out);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::{
        vaddvq_u32, vandq_u32, vceqq_u32, vextq_u32, vld1q_u8, vld1q_u32, vorrq_u32, vqtbl1q_u8,
        vreinterpretq_u8_u32, vreinterpretq_u32_u8, vst1q_u32,
    };

    use super::{IntersectFn, intersect_scalar};

    /// Byte-permutation table mapping a 4-bit lane match mask (`0..16`) to
    /// `vqtbl1q_u8` indices that compact the matching `u32` lanes to the front.
    const COMPRESS_SHUFFLE: [[u8; 16]; 16] = {
        let mut table = [[0u8; 16]; 16];
        let mut mask = 0usize;
        while mask < 16 {
            let mut dst = 0usize;
            let mut lane = 0usize;
            while lane < 4 {
                if (mask & (1 << lane)) != 0 {
                    let base = (lane * 4) as u8;
                    table[mask][dst * 4] = base;
                    table[mask][dst * 4 + 1] = base + 1;
                    table[mask][dst * 4 + 2] = base + 2;
                    table[mask][dst * 4 + 3] = base + 3;
                    dst += 1;
                }
                lane += 1;
            }
            mask += 1;
        }
        table
    };

    lance_core::target_kernel! {
        #[target_features("neon")]
        #[candidate(pub(super) INTERSECT_NEON: IntersectFn)]
        fn intersect_neon(left: &[u32], right: &[u32], out: &mut Vec<u32>) {
            const LANE_BITS: [u32; 4] = [1, 2, 4, 8];
            // SAFETY: `LANE_BITS` holds four initialized `u32` values for the
            // lifetime of this call; NEON is enabled by `target_features`.
            let lane_bits = unsafe { vld1q_u32(LANE_BITS.as_ptr()) };
            let (mut a, mut b) = (0, 0);
            while a + 4 <= left.len() && b + 4 <= right.len() {
                let a_max = left[a + 3];
                let b_max = right[b + 3];
                if a_max < right[b] {
                    a += 4;
                    continue;
                }
                if b_max < left[a] {
                    b += 4;
                    continue;
                }
                // Compare every lane in the left tile with every lane in the right
                // tile. Equality needs no signedness conversion for high DocIDs.
                // SAFETY: both slices have at least four entries at these offsets;
                // `u32` slice alignment satisfies `vld1q_u32`.
                let (av, mut bv) = unsafe {
                    (
                        vld1q_u32(left.as_ptr().add(a)),
                        vld1q_u32(right.as_ptr().add(b)),
                    )
                };
                let mut eq = vceqq_u32(av, bv);
                bv = vextq_u32::<1>(bv, bv);
                eq = vorrq_u32(eq, vceqq_u32(av, bv));
                bv = vextq_u32::<1>(bv, bv);
                eq = vorrq_u32(eq, vceqq_u32(av, bv));
                bv = vextq_u32::<1>(bv, bv);
                eq = vorrq_u32(eq, vceqq_u32(av, bv));
                let mask = vaddvq_u32(vandq_u32(eq, lane_bits)) as usize;
                if mask != 0 {
                    // Guard capacity unconditionally so the 4-lane store remains
                    // memory-safe even if a caller violates the distinct-input
                    // precondition.
                    if out.capacity() - out.len() < 4 {
                        out.reserve(4);
                    }
                    let count = mask.count_ones() as usize;
                    // SAFETY: `mask` is in `1..16` (4-bit lane weight sum), so
                    // `COMPRESS_SHUFFLE[mask]` has 16 initialized bytes; the
                    // capacity check above guarantees at least 4 spare `u32`
                    // slots in `out`, all 4 lanes are written by `vst1q_u32`,
                    // and `count <= 4` lanes are initialized before `set_len`.
                    unsafe {
                        let idx = vld1q_u8(COMPRESS_SHUFFLE[mask].as_ptr());
                        let packed = vreinterpretq_u32_u8(vqtbl1q_u8(
                            vreinterpretq_u8_u32(av),
                            idx,
                        ));
                        let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u32>();
                        vst1q_u32(dst, packed);
                        out.set_len(out.len() + count);
                    }
                }
                // Retain the tile with the larger maximum: its remaining documents
                // may match the next tile on the other side. Distinct sorted inputs
                // ensure emitted matches remain ordered and cannot be repeated.
                a += usize::from(a_max <= b_max) * 4;
                b += usize::from(b_max <= a_max) * 4;
            }
            intersect_scalar(&left[a..], &right[b..], out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn assert_intersection(left: &[u32], right: &[u32]) {
        let expected = left
            .iter()
            .filter(|doc| right.contains(doc))
            .copied()
            .collect::<Vec<_>>();
        let mut actual = Vec::new();
        for candidate in INTERSECT.candidates() {
            let Some(kernel) = candidate.kernel() else {
                continue;
            };
            actual.clear();
            kernel.call(left, right, &mut actual);
            assert_eq!(
                actual,
                expected,
                "{} intersection of {left:?} and {right:?}",
                candidate.name()
            );
        }
        intersect(left, right, &mut actual);
        assert_eq!(actual, expected, "intersection of {left:?} and {right:?}");
    }

    #[test]
    fn exhaustive_short_sets() {
        for left_mask in 0u32..256 {
            let left = (0..8)
                .filter(|bit| left_mask & (1 << bit) != 0)
                .collect::<Vec<_>>();
            for right_mask in 0u32..256 {
                let right = (0..8)
                    .filter(|bit| right_mask & (1 << bit) != 0)
                    .collect::<Vec<_>>();
                assert_intersection(&left, &right);
            }
        }
    }

    #[rstest]
    fn sparse_full_domain_blocks(
        #[values(0, 1, 3, 4, 5, 7, 8, 9, 127, 128, 255, 256)] right_len: u32,
    ) {
        for left_len in 0..=256 {
            let left = (0..left_len)
                .map(|i| u32::MAX - (255 - i) * 10_000_000)
                .collect::<Vec<_>>();
            let right = (0..right_len)
                .map(|i| u32::MAX - (255 - i) * 10_000_001)
                .collect::<Vec<_>>();
            assert_intersection(&left, &right);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn selects_neon_kernel() {
        assert_eq!(INTERSECT.selected().name(), "intersect_neon");
        assert_eq!(INTERSECT.candidates()[0].name(), "intersect_neon");
    }

    #[test]
    fn boundary_values_and_append_semantics() {
        let hi = u32::MAX;
        let cases: &[(&[u32], &[u32])] = &[
            (&[], &[]),
            (&[], &[0, 1, 2, 3, hi]),
            (&[0, 1, 2, 3], &[0, 1, 2, 3]),
            (&[0, 1, 2, 3], &[4, 5, 6, 7]),
            (&[hi - 3, hi - 2, hi - 1, hi], &[hi - 3, hi - 2, hi - 1, hi]),
            (
                &[0, hi - 4, hi - 2, hi - 1, hi],
                &[hi - 5, hi - 4, hi - 3, hi],
            ),
            (
                &[hi - 7, hi - 6, hi - 5, hi - 4, hi],
                &[hi - 3, hi - 2, hi - 1, hi],
            ),
        ];
        let prefix = [42u32, 99u32];
        for &(left, right) in cases {
            let mut expected = prefix.to_vec();
            expected.extend(left.iter().copied().filter(|doc| right.contains(doc)));
            for candidate in INTERSECT.candidates() {
                let Some(kernel) = candidate.kernel() else {
                    continue;
                };
                let mut out = prefix.to_vec();
                kernel.call(left, right, &mut out);
                assert_eq!(
                    out,
                    expected,
                    "{} append semantics for {left:?} and {right:?}",
                    candidate.name()
                );
            }
            let mut cleared = prefix.to_vec();
            intersect(left, right, &mut cleared);
            assert_eq!(cleared, &expected[prefix.len()..]);
        }

        // Exact-fit 256-slot scratch must not grow past accounted capacity on full match.
        let full: Vec<u32> = (0..256).map(|i| i * 2).collect();
        let mut scratch = Vec::with_capacity(256);
        intersect(&full, &full, &mut scratch);
        assert_eq!(scratch, full);
        assert_eq!(scratch.capacity(), 256);
    }
}
