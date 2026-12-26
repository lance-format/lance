// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pairwise intersection of the sorted, distinct DocIDs in posting blocks.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_ps,
    _mm_or_si128, _mm_set1_epi32, _mm_setr_epi32, _mm_shuffle_epi8, _mm_shuffle_epi32,
    _mm_storeu_si128,
};

#[cfg(target_arch = "x86_64")]
use lance_core::utils::cpu::CpuFeatures;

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

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
/// Byte-permutation table mapping a 4-bit lane match mask (`0..16`) to
/// byte-shuffle indices that compact the matching `u32` lanes to the front.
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

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn packed_pair_available() -> bool {
    const REQUIRED: CpuFeatures = CpuFeatures::from_target_features(&["avx2"]);
    CpuFeatures::host().contains(REQUIRED)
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

/// Filter the first pair of physical postings without materializing frequencies.
/// Both inputs are strictly increasing. Return the consumed prefixes and
/// hit count. Only the first `hits` slots of each output are meaningful.
/// Each offset is the index within its input plus the corresponding base.
/// If one tile is retained, all its emitted matches precede the unseen part
/// of the opposite input, so resuming with scalar seeks cannot repeat them.
///
/// # Safety
/// The caller must check `packed_pair_available()` before calling this kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn intersect_first_pair(
    a: &[u32],
    b: &[u32],
    lead_base: u32,
    follower_base: u32,
    docs: &mut [u32],
    lead: &mut [u32],
    follower: &mut [u32],
) -> (usize, usize, usize) {
    let room = docs.len().min(lead.len()).min(follower.len());
    let (mut l, mut r, mut out) = (0, 0, 0);
    // One side may start much earlier even when segment lengths are
    // similar. Advance past that prefix before paying per-tile costs.
    // Strict comparisons retain a match at either boundary.
    if a.len() >= 4 && b.len() >= 4 {
        if b[3] < a[0] {
            if b[b.len() - 1] < a[0] {
                return (a.len(), b.len(), 0);
            }
            r = 4 + b[4..].partition_point(|&doc| doc < a[0]);
            if a[3] < b[r] {
                l = 4 + a[4..].partition_point(|&doc| doc < b[r]);
            }
        } else if a[3] < b[0] {
            if a[a.len() - 1] < b[0] {
                return (a.len(), 0, 0);
            }
            l = 4 + a[4..].partition_point(|&doc| doc < b[0]);
            if b[3] < a[l] {
                r = 4 + b[4..].partition_point(|&doc| doc < a[l]);
            }
        }
    }
    while l + 4 <= a.len() && r + 4 <= b.len() && out + 4 <= room {
        let la = a[l + 3];
        let rb = b[r + 3];
        // SAFETY: Four input lanes remain on both sides, the table is
        // indexed by four-bit masks and all active output slices have room
        // for four lanes. Only the first popcount(mask) entries are live.
        unsafe {
            let av = _mm_loadu_si128(a.as_ptr().add(l).cast());
            let bv = _mm_loadu_si128(b.as_ptr().add(r).cast());
            let (ml, mr) = tile_masks(av, bv);
            debug_assert_eq!(ml.count_ones(), mr.count_ones());
            let sa = _mm_loadu_si128(COMPRESS_SHUFFLE[ml].as_ptr().cast());
            let sb = _mm_loadu_si128(COMPRESS_SHUFFLE[mr].as_ptr().cast());
            let lanes = _mm_setr_epi32(0, 1, 2, 3);
            let ai = _mm_add_epi32(lanes, _mm_set1_epi32((lead_base + l as u32) as i32));
            let bi = _mm_add_epi32(lanes, _mm_set1_epi32((follower_base + r as u32) as i32));
            _mm_storeu_si128(docs.as_mut_ptr().add(out).cast(), _mm_shuffle_epi8(av, sa));
            _mm_storeu_si128(lead.as_mut_ptr().add(out).cast(), _mm_shuffle_epi8(ai, sa));
            _mm_storeu_si128(
                follower.as_mut_ptr().add(out).cast(),
                _mm_shuffle_epi8(bi, sb),
            );
            out += ml.count_ones() as usize;
        }
        l += 4 * usize::from(la <= rb);
        r += 4 * usize::from(rb <= la);
    }
    (l, r, out)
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

    use super::{COMPRESS_SHUFFLE, IntersectFn, intersect_scalar};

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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn first_pair_tiles_preserve_offsets_and_resume() {
        if !packed_pair_available() {
            return;
        }
        let check = |a: &[u32], b: &[u32], capacity: usize| {
            let mut docs = [71; 258];
            let mut left = [72; 258];
            let mut right = [73; 258];
            let start = u32::MAX - b.len() as u32 + u32::from(!b.is_empty());
            // SAFETY: AVX2 is available. Inputs are sorted and distinct.
            let (mut i, mut j, n) = unsafe {
                intersect_first_pair(
                    a,
                    b,
                    11,
                    start,
                    &mut docs[1..=capacity],
                    &mut left[1..=capacity],
                    &mut right[1..=capacity],
                )
            };
            assert!(n <= capacity && i <= a.len() && j <= b.len());
            assert_eq!([docs[0], left[0], right[0]], [71, 72, 73]);
            assert_eq!(
                [docs[capacity + 1], left[capacity + 1], right[capacity + 1]],
                [71, 72, 73]
            );
            let mut actual = (1..=n)
                .map(|k| (docs[k], left[k] - 11, right[k] - start))
                .collect::<Vec<_>>();
            while i < a.len() && j < b.len() {
                if a[i] == b[j] {
                    actual.push((a[i], i as u32, j as u32));
                    i += 1;
                    j += 1;
                } else if a[i] < b[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            let expect = a
                .iter()
                .enumerate()
                .filter_map(|(i, &doc)| {
                    b.binary_search(&doc)
                        .ok()
                        .map(|j| (doc, i as u32, j as u32))
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expect);
        };
        let subset = |mask: u32| {
            (0..8)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| {
                    [
                        0,
                        1,
                        2,
                        0x7fff_ffff,
                        0x8000_0000,
                        0x8000_0001,
                        u32::MAX - 1,
                        u32::MAX,
                    ][i]
                })
                .collect::<Vec<_>>()
        };
        for a in 0..256 {
            for b in 0..256 {
                check(&subset(a), &subset(b), 8);
            }
        }
        for len in [0, 1, 3, 4, 5, 7, 8, 9, 127, 128, 129, 251, 255, 256] {
            let a = (0..len).map(|i| 3 * i).collect::<Vec<_>>();
            let b = (0..256).map(|i| 2 * i).collect::<Vec<_>>();
            for cap in [0, 1, 2, 3, 4, 5, 7, 8, 15, 127, 128, 255, 256] {
                check(&a, &a, cap);
                check(&a, &b, cap);
                check(&b, &a, cap);
            }
        }
    }
}
