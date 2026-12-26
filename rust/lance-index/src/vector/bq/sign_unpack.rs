// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use lance_linalg::simd::dist_table::{BATCH_SIZE, PERM0};

pub(super) const SIGN_BYTES_512: usize = 64;
const TILE_COLS: usize = 16;
const BATCH_BYTES: usize = BATCH_SIZE * SIGN_BYTES_512;

macro_rules! transpose_stage {
    ($vectors:ident, $half:literal, $low:ident, $high:ident) => {
        std::array::from_fn::<_, TILE_COLS, _>(|i| {
            let group = i / (2 * $half) * (2 * $half);
            let start = group + i % (2 * $half) / 2;
            let left = $vectors[start];
            let right = $vectors[start + $half];
            if i % 2 == 0 {
                $low(left, right)
            } else {
                $high(left, right)
            }
        })
    };
}

/// Decode complete FastScan batches into 512-dimensional row-major signs.
///
/// # Safety
/// The CPU must support AVX2. Both slices must hold equally many full batches.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack_512_blocks(packed: &[u8], unpacked: &mut [u8]) {
    debug_assert_eq!(packed.len(), unpacked.len());
    debug_assert!(packed.len().is_multiple_of(BATCH_BYTES));
    let blocks = packed.as_chunks::<BATCH_BYTES>().0;
    let output = unpacked.as_chunks_mut::<BATCH_BYTES>().0;
    for (packed, out) in blocks.iter().zip(output) {
        let out = out.as_chunks_mut::<SIGN_BYTES_512>().0;
        let cols = packed.as_chunks::<BATCH_SIZE>().0;
        for (tile_id, tile) in cols.as_chunks::<TILE_COLS>().0.iter().enumerate() {
            let columns = tile.each_ref().map(|col| {
                // SAFETY: each packed column consists of two 16-byte halves.
                let (lo, hi) = unsafe {
                    (
                        _mm_loadu_si128(col.as_ptr().cast()),
                        _mm_loadu_si128(col.as_ptr().add(16).cast()),
                    )
                };
                let low_nibble = _mm_set1_epi8(0x0f);
                let high_nibble = _mm_set1_epi8(0xf0u8 as i8);
                let first_rows = _mm_or_si128(
                    _mm_and_si128(lo, low_nibble),
                    _mm_and_si128(_mm_slli_epi16::<4>(hi), high_nibble),
                );
                let last_rows = _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi16::<4>(lo), low_nibble),
                    _mm_and_si128(hi, high_nibble),
                );
                _mm256_set_m128i(last_rows, first_rows)
            });

            // Each 128-bit lane holds a column of a 16x16 tile from one half
            // of the batch. The unpacks transpose both tiles at once.
            let pairs = transpose_stage!(columns, 1, _mm256_unpacklo_epi8, _mm256_unpackhi_epi8);
            let quads = transpose_stage!(pairs, 2, _mm256_unpacklo_epi16, _mm256_unpackhi_epi16);
            let octets = transpose_stage!(quads, 4, _mm256_unpacklo_epi32, _mm256_unpackhi_epi32);
            let rows = transpose_stage!(octets, 8, _mm256_unpacklo_epi64, _mm256_unpackhi_epi64);
            let offset = tile_id * TILE_COLS;
            // Apply the permutation once per output row, after transposing.
            for (row, position) in rows.into_iter().zip(PERM0) {
                // SAFETY: all four tile offsets leave room for 16 bytes in
                // each 64-byte output row.
                unsafe {
                    _mm_storeu_si128(
                        out[position][offset..].as_mut_ptr().cast(),
                        _mm256_castsi256_si128(row),
                    );
                    _mm_storeu_si128(
                        out[position + 16][offset..].as_mut_ptr().cast(),
                        _mm256_extracti128_si256::<1>(row),
                    );
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use std::arch::aarch64::*;

    use super::{BATCH_BYTES, BATCH_SIZE, PERM0, SIGN_BYTES_512, TILE_COLS};

    #[inline(always)]
    unsafe fn zip1_u16(a: uint8x16_t, b: uint8x16_t) -> uint16x8_t {
        // SAFETY: pure register NEON intrinsic; callers run under enable="neon".
        unsafe { vzip1q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)) }
    }

    #[inline(always)]
    unsafe fn zip2_u16(a: uint8x16_t, b: uint8x16_t) -> uint16x8_t {
        // SAFETY: pure register NEON intrinsic; callers run under enable="neon".
        unsafe { vzip2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)) }
    }

    #[inline(always)]
    unsafe fn zip1_u32(a: uint16x8_t, b: uint16x8_t) -> uint32x4_t {
        // SAFETY: pure register NEON intrinsic; callers run under enable="neon".
        unsafe { vzip1q_u32(vreinterpretq_u32_u16(a), vreinterpretq_u32_u16(b)) }
    }

    #[inline(always)]
    unsafe fn zip2_u32(a: uint16x8_t, b: uint16x8_t) -> uint32x4_t {
        // SAFETY: pure register NEON intrinsic; callers run under enable="neon".
        unsafe { vzip2q_u32(vreinterpretq_u32_u16(a), vreinterpretq_u32_u16(b)) }
    }

    #[inline(always)]
    unsafe fn zip1_u64(a: uint32x4_t, b: uint32x4_t) -> uint64x2_t {
        // SAFETY: pure register NEON intrinsic; callers run under enable="neon".
        unsafe { vzip1q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b)) }
    }

    #[inline(always)]
    unsafe fn zip2_u64(a: uint32x4_t, b: uint32x4_t) -> uint64x2_t {
        // SAFETY: pure register NEON intrinsic; callers run under enable="neon".
        unsafe { vzip2q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b)) }
    }

    #[inline(always)]
    unsafe fn transpose_16x16(cols: [uint8x16_t; TILE_COLS]) -> [uint8x16_t; TILE_COLS] {
        // SAFETY: pure register NEON intrinsics; callers run under enable="neon".
        unsafe {
            let pairs = transpose_stage!(cols, 1, vzip1q_u8, vzip2q_u8);
            let quads: [uint16x8_t; TILE_COLS] = transpose_stage!(pairs, 2, zip1_u16, zip2_u16);
            let octets: [uint32x4_t; TILE_COLS] = transpose_stage!(quads, 4, zip1_u32, zip2_u32);
            let rows: [uint64x2_t; TILE_COLS] = transpose_stage!(octets, 8, zip1_u64, zip2_u64);
            std::array::from_fn(|i| vreinterpretq_u8_u64(rows[i]))
        }
    }

    /// Decode complete FastScan batches into 512-dimensional row-major signs.
    ///
    /// # Safety
    /// The CPU must support NEON. Both slices must hold equally many full batches.
    #[target_feature(enable = "neon")]
    pub unsafe fn unpack_512_blocks(packed: &[u8], unpacked: &mut [u8]) {
        debug_assert_eq!(packed.len(), unpacked.len());
        debug_assert!(packed.len().is_multiple_of(BATCH_BYTES));
        let blocks = packed.as_chunks::<BATCH_BYTES>().0;
        let output = unpacked.as_chunks_mut::<BATCH_BYTES>().0;
        for (packed, out) in blocks.iter().zip(output) {
            let out = out.as_chunks_mut::<SIGN_BYTES_512>().0;
            let cols = packed.as_chunks::<BATCH_SIZE>().0;
            for (tile_id, tile) in cols.as_chunks::<TILE_COLS>().0.iter().enumerate() {
                let mut first_cols = [vdupq_n_u8(0); TILE_COLS];
                let mut last_cols = [vdupq_n_u8(0); TILE_COLS];
                for (c, col) in tile.iter().enumerate() {
                    // SAFETY: each packed column consists of two 16-byte halves;
                    // vld1q_u8 only requires byte alignment.
                    unsafe {
                        let lo = vld1q_u8(col.as_ptr());
                        let hi = vld1q_u8(col.as_ptr().add(16));
                        first_cols[c] = vsliq_n_u8::<4>(lo, hi);
                        last_cols[c] = vsriq_n_u8::<4>(hi, lo);
                    }
                }

                let offset = tile_id * TILE_COLS;
                // Transpose both 16x16 halves independently from the single load
                // pass, then apply PERM0 once per 16-byte output row.
                // SAFETY: NEON is enabled by this function's target_feature.
                let first_rows = unsafe { transpose_16x16(first_cols) };
                for (row, position) in first_rows.into_iter().zip(PERM0) {
                    // SAFETY: all four tile offsets leave room for 16 bytes in
                    // each 64-byte output row; vst1q_u8 only requires byte alignment.
                    unsafe { vst1q_u8(out[position][offset..].as_mut_ptr(), row) };
                }
                // SAFETY: NEON is enabled by this function's target_feature.
                let last_rows = unsafe { transpose_16x16(last_cols) };
                for (row, position) in last_rows.into_iter().zip(PERM0) {
                    // SAFETY: same bounds and byte-alignment guarantee as above.
                    unsafe { vst1q_u8(out[position + 16][offset..].as_mut_ptr(), row) };
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) use neon::unpack_512_blocks;

#[cfg(test)]
mod tests {
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    use super::*;
    use crate::vector::bq::storage::{unpack_code_blocks, unpack_code_blocks_scalar};

    fn assert_matches_scalar(packed: &[u8]) {
        let mut expected = vec![0u8; packed.len()];
        unpack_code_blocks_scalar(packed, SIGN_BYTES_512, SIGN_BYTES_512, &mut expected);

        let mut via_dispatch = vec![0xA5u8; packed.len()];
        unpack_code_blocks(packed, SIGN_BYTES_512, SIGN_BYTES_512, &mut via_dispatch);
        assert_eq!(via_dispatch, expected);

        let mut direct = vec![0x5Au8; packed.len()];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is verified and both slices match in full batches.
            unsafe { unpack_512_blocks(packed, &mut direct) };
            assert_eq!(direct, expected);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: NEON is verified and both slices match in full batches.
            unsafe { unpack_512_blocks(packed, &mut direct) };
            assert_eq!(direct, expected);
        }
    }

    #[test]
    fn test_unpack_512_block_counts_and_patterns() {
        let mut rng = SmallRng::seed_from_u64(0xB10C_5120);
        for num_blocks in [0, 1, 2, 3, 7, 16, 33] {
            let len = num_blocks * BATCH_BYTES;
            let data: Vec<u8> = (0..len).map(|_| rng.random()).collect();
            assert_matches_scalar(&data);
        }

        for fill in [0x00u8, 0xFF, 0x0F, 0xF0, 0x55, 0xAA] {
            assert_matches_scalar(&vec![fill; 2 * BATCH_BYTES]);
        }
    }

    #[test]
    fn test_unpack_512_walking_single_bit() {
        let mut packed = vec![0u8; BATCH_BYTES];
        for byte_idx in 0..BATCH_BYTES {
            for bit in 0..8 {
                packed[byte_idx] = 1u8 << bit;
                assert_matches_scalar(&packed);
                packed[byte_idx] = 0;
            }
        }
    }

    #[test]
    fn test_unpack_512_unaligned_slices() {
        let mut rng = SmallRng::seed_from_u64(0xA119_ED01);
        let len = 3 * BATCH_BYTES;
        let mut packed_buf = vec![0xCCu8; len + 3];
        rng.fill(&mut packed_buf[1..1 + len]);

        let mut expected = vec![0u8; len];
        unpack_code_blocks_scalar(
            &packed_buf[1..1 + len],
            SIGN_BYTES_512,
            SIGN_BYTES_512,
            &mut expected,
        );

        let mut out_buf = vec![0xEEu8; len + 5];
        unpack_code_blocks(
            &packed_buf[1..1 + len],
            SIGN_BYTES_512,
            SIGN_BYTES_512,
            &mut out_buf[3..3 + len],
        );
        assert_eq!(&out_buf[3..3 + len], expected.as_slice());
        assert!(out_buf[..3].iter().all(|&b| b == 0xEE));
        assert!(out_buf[3 + len..].iter().all(|&b| b == 0xEE));
    }

    #[test]
    fn test_unpack_code_blocks_non_64_and_padded_stride() {
        let mut rng = SmallRng::seed_from_u64(0x5721_DE64);
        for (code_len, row_stride) in [(16, 16), (32, 32), (60, 64), (128, 128), (64, 72)] {
            let num_blocks = 3;
            let packed_len = num_blocks * BATCH_SIZE * code_len;
            let unpacked_len = num_blocks * BATCH_SIZE * row_stride;
            let packed: Vec<u8> = (0..packed_len).map(|_| rng.random()).collect();

            let mut expected = vec![0u8; unpacked_len];
            unpack_code_blocks_scalar(&packed, code_len, row_stride, &mut expected);

            let mut actual = vec![0u8; unpacked_len];
            unpack_code_blocks(&packed, code_len, row_stride, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn test_aarch64_neon_dispatch_gate() {
        use crate::vector::bq::storage::use_unpack_512_neon;

        assert!(use_unpack_512_neon(SIGN_BYTES_512, SIGN_BYTES_512));
        assert!(!use_unpack_512_neon(60, SIGN_BYTES_512));
        assert!(!use_unpack_512_neon(SIGN_BYTES_512, 72));
    }
}
