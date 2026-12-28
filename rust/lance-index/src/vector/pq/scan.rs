// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact distance-table scans over column-major PQ8 codes.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const NUM_CENTROIDS: usize = 256;
// Four code columns, four LUTs and this distance block occupy 20 KiB.
// Keeping that working set in L1 avoids streaming the full distance array
// once per sub-vector, without changing the persisted code layout.
const BLOCK_ROWS: usize = 2048;
// Checking all LUT entries costs more than gathers save for short columns.
#[cfg(target_arch = "x86_64")]
const MIN_GATHER_ROWS: usize = 512;

type ScanFn = unsafe fn(&[u8], &[[f32; NUM_CENTROIDS]], &mut [f32]);

lance_core::dispatch! {
    static SCAN: Dispatch<ScanFn> = {
        #[cfg(target_arch = "x86_64")]
        { &[SCAN_AVX512, SCAN_PORTABLE] }
        #[cfg(not(target_arch = "x86_64"))]
        { &[SCAN_PORTABLE] }
    };
}

pub(super) fn compute_pq8_distance_into(
    distance_table: &[f32],
    num_sub_vectors: usize,
    codes: &[u8],
    distances: &mut Vec<f32>,
) {
    if codes.is_empty() {
        distances.clear();
        return;
    }
    assert!(num_sub_vectors > 0, "PQ8 requires at least one sub-vector");
    assert!(
        codes.len().is_multiple_of(num_sub_vectors),
        "PQ8 code columns have unequal lengths"
    );
    let tables = &distance_table.as_chunks::<NUM_CENTROIDS>().0[..num_sub_vectors];
    distances.resize(codes.len() / num_sub_vectors, 0.0);
    SCAN.get().call(codes, tables, distances);
}

// Every candidate checks its own bounds: Candidate::kernel() is also used
// directly by tests, without passing through compute_pq8_distance_into.
fn check_code_bounds(codes: &[u8], num_sub_vectors: usize, num_rows: usize) {
    assert!(
        num_rows == 0 || num_sub_vectors <= codes.len() / num_rows,
        "PQ8 codes are shorter than the requested rows and sub-vectors"
    );
}

#[inline(always)]
fn add_table_8(sum: &mut [f32; 8], table: &[f32; NUM_CENTROIDS], bytes: &[u8; 8]) {
    let w = u64::from_le_bytes(*bytes);
    let v = [
        table[(w & 0xff) as usize],
        table[((w >> 8) & 0xff) as usize],
        table[((w >> 16) & 0xff) as usize],
        table[((w >> 24) & 0xff) as usize],
        table[((w >> 32) & 0xff) as usize],
        table[((w >> 40) & 0xff) as usize],
        table[((w >> 48) & 0xff) as usize],
        table[(w >> 56) as usize],
    ];
    for k in 0..8 {
        sum[k] += v[k];
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_4_subvectors<const INIT: bool>(
    dist_block: &mut [f32],
    t0: &[f32; NUM_CENTROIDS],
    t1: &[f32; NUM_CENTROIDS],
    t2: &[f32; NUM_CENTROIDS],
    t3: &[f32; NUM_CENTROIDS],
    c0: &[u8],
    c1: &[u8],
    c2: &[u8],
    c3: &[u8],
) {
    let (d_chunks, d_rem) = dist_block.as_chunks_mut::<8>();
    let (c0_chunks, c0_rem) = c0.as_chunks::<8>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<8>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<8>();
    let (c3_chunks, c3_rem) = c3.as_chunks::<8>();

    for ((((d, b0), b1), b2), b3) in d_chunks
        .iter_mut()
        .zip(c0_chunks)
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(c3_chunks)
    {
        let mut sum = if INIT { [0.0f32; 8] } else { *d };
        add_table_8(&mut sum, t0, b0);
        add_table_8(&mut sum, t1, b1);
        add_table_8(&mut sum, t2, b2);
        add_table_8(&mut sum, t3, b3);
        *d = sum;
    }

    for ((((dst, &i0), &i1), &i2), &i3) in d_rem
        .iter_mut()
        .zip(c0_rem)
        .zip(c1_rem)
        .zip(c2_rem)
        .zip(c3_rem)
    {
        let sum = if INIT { 0.0f32 } else { *dst };
        *dst = (((sum + t0[i0 as usize]) + t1[i1 as usize]) + t2[i2 as usize]) + t3[i3 as usize];
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(SCAN_PORTABLE: ScanFn)]
    fn scan_portable(codes: &[u8], tables: &[[f32; NUM_CENTROIDS]], distances: &mut [f32]) {
        check_code_bounds(codes, tables.len(), distances.len());
        let num_rows = distances.len();
        if num_rows == 0 {
            return;
        }
        if tables.is_empty() {
            distances.fill(0.0);
            return;
        }

        // Tile across BLOCK_ROWS and accumulate 4 sub-vectors per pass so the
        // distance block and active LUTs stay L1-resident without changing
        // IEEE-754 left-to-right summation order.
        for start in (0..num_rows).step_by(BLOCK_ROWS) {
            let end = num_rows.min(start + BLOCK_ROWS);
            let dist_block = &mut distances[start..end];
            let mut sub = 0;

            while sub + 4 <= tables.len() {
                let c0 = &codes[sub * num_rows + start..sub * num_rows + end];
                let c1 = &codes[(sub + 1) * num_rows + start..(sub + 1) * num_rows + end];
                let c2 = &codes[(sub + 2) * num_rows + start..(sub + 2) * num_rows + end];
                let c3 = &codes[(sub + 3) * num_rows + start..(sub + 3) * num_rows + end];
                if sub == 0 {
                    accumulate_4_subvectors::<true>(
                        dist_block,
                        &tables[sub],
                        &tables[sub + 1],
                        &tables[sub + 2],
                        &tables[sub + 3],
                        c0,
                        c1,
                        c2,
                        c3,
                    );
                } else {
                    accumulate_4_subvectors::<false>(
                        dist_block,
                        &tables[sub],
                        &tables[sub + 1],
                        &tables[sub + 2],
                        &tables[sub + 3],
                        c0,
                        c1,
                        c2,
                        c3,
                    );
                }
                sub += 4;
            }

            for (offset, table) in tables[sub..].iter().enumerate() {
                let col_idx = sub + offset;
                let indices = &codes[col_idx * num_rows + start..col_idx * num_rows + end];
                let (d_chunks, d_rem) = dist_block.as_chunks_mut::<8>();
                let (c_chunks, c_rem) = indices.as_chunks::<8>();
                if col_idx == 0 {
                    for (d, b) in d_chunks.iter_mut().zip(c_chunks) {
                        let mut sum = [0.0f32; 8];
                        add_table_8(&mut sum, table, b);
                        *d = sum;
                    }
                    for (dst, &index) in d_rem.iter_mut().zip(c_rem) {
                        *dst = 0.0f32 + table[index as usize];
                    }
                } else {
                    for (d, b) in d_chunks.iter_mut().zip(c_chunks) {
                        add_table_8(d, table, b);
                    }
                    for (dst, &index) in d_rem.iter_mut().zip(c_rem) {
                        *dst += table[index as usize];
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
lance_core::target_kernel! {
    #[target_features("avx512f")]
    #[candidate(SCAN_AVX512: ScanFn)]
    fn scan_avx512(codes: &[u8], tables: &[[f32; NUM_CENTROIDS]], distances: &mut [f32]) {
        check_code_bounds(codes, tables.len(), distances.len());
        if distances.len() < MIN_GATHER_ROWS || tables.len() <= 1 || !all_finite(tables) {
            scan_portable(codes, tables, distances);
            return;
        }
        // SAFETY: the dispatch checks AVX-512F. The code bounds above and
        // fixed-size LUTs cover every load; each u8 gather index is < 256.
        unsafe { scan_blocks_avx512(codes, tables, distances) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn all_finite(tables: &[[f32; NUM_CENTROIDS]]) -> bool {
    // Exclude infinities and all NaN payloads before selecting SIMD arithmetic.
    // SAFETY: each table is a multiple of 16 floats and AVX-512F is enabled.
    unsafe {
        let exponent = _mm512_set1_epi32(0x7f800000);
        for chunk in tables.as_flattened().as_chunks::<16>().0 {
            let bits = _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr()));
            if _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, exponent), exponent) != 0 {
                return false;
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn lookup16(table: &[f32; NUM_CENTROIDS], codes: *const u8) -> __m512 {
    // SAFETY: caller supplies 16 readable codes. Zero extension bounds every
    // gather offset to this table's 256 entries; neither input needs alignment.
    unsafe {
        _mm512_i32gather_ps::<4>(
            _mm512_cvtepu8_epi32(_mm_loadu_si128(codes.cast())),
            table.as_ptr(),
        )
    }
}

/// The caller must enable AVX-512F and provide at least tables.len() complete
/// code columns of distances.len() bytes each.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_blocks_avx512(codes: &[u8], tables: &[[f32; NUM_CENTROIDS]], distances: &mut [f32]) {
    let num_rows = distances.len();
    for start in (0..num_rows).step_by(BLOCK_ROWS) {
        let end = num_rows.min(start + BLOCK_ROWS);
        let vector_end = start + (end - start) / 16 * 16;
        let mut sub = 0;
        // SAFETY: only complete 16-row vectors are loaded and stored. The
        // checked code shape bounds sub * num_rows + row, and LUT indices
        // cannot exceed 255. Scalar code handles the final partial vector.
        unsafe {
            while sub + 4 <= tables.len() {
                let c0 = codes.as_ptr().add(sub * num_rows);
                let c1 = c0.add(num_rows);
                let c2 = c1.add(num_rows);
                let c3 = c2.add(num_rows);
                for row in (start..vector_end).step_by(16) {
                    let dst = distances.as_mut_ptr().add(row);
                    let mut sum = if sub == 0 {
                        _mm512_setzero_ps()
                    } else {
                        _mm512_loadu_ps(dst)
                    };
                    // Four ordered additions reuse one output load/store.
                    // Reassociation would change scores at the TopK boundary.
                    sum = _mm512_add_ps(sum, lookup16(&tables[sub], c0.add(row)));
                    sum = _mm512_add_ps(sum, lookup16(&tables[sub + 1], c1.add(row)));
                    sum = _mm512_add_ps(sum, lookup16(&tables[sub + 2], c2.add(row)));
                    sum = _mm512_add_ps(sum, lookup16(&tables[sub + 3], c3.add(row)));
                    _mm512_storeu_ps(dst, sum);
                }
                sub += 4;
            }
            for (sub, table) in tables.iter().enumerate().skip(sub) {
                let column = codes.as_ptr().add(sub * num_rows);
                for row in (start..vector_end).step_by(16) {
                    let dst = distances.as_mut_ptr().add(row);
                    let sum = if sub == 0 {
                        _mm512_setzero_ps()
                    } else {
                        _mm512_loadu_ps(dst)
                    };
                    _mm512_storeu_ps(dst, _mm512_add_ps(sum, lookup16(table, column.add(row))));
                }
            }
        }
        for (row, distance) in distances.iter_mut().enumerate().take(end).skip(vector_end) {
            *distance = tables.iter().enumerate().fold(0.0f32, |sum, (sub, table)| {
                sum + table[codes[sub * num_rows + row] as usize]
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use rstest::rstest;

    #[rstest]
    fn test_candidates_match_row_reference(
        #[values(0, 1, 15, 16, 31, 32, 511, 512, 513, 2047, 2048, 2049, 4099)] rows: usize,
        #[values(1, 2, 3, 4, 5, 7, 16, 96, 192)] sub_vectors: usize,
    ) {
        let mut rng = StdRng::seed_from_u64(42);
        let tables = (0..sub_vectors)
            .map(|_| std::array::from_fn(|_| rng.random_range(-10.0f32..10.0)))
            .collect::<Vec<[f32; NUM_CENTROIDS]>>();
        let codes = (0..rows * sub_vectors)
            .map(|_| rng.random())
            .collect::<Vec<u8>>();
        let expected = (0..rows)
            .map(|row| {
                tables
                    .iter()
                    .enumerate()
                    .fold(0.0f32, |sum, (sub, table)| {
                        sum + table[codes[sub * rows + row] as usize]
                    })
                    .to_bits()
            })
            .collect::<Vec<_>>();
        for candidate in SCAN.candidates() {
            if let Some(kernel) = candidate.kernel() {
                let mut actual = vec![f32::NAN; rows];
                kernel.call(&codes, &tables, &mut actual);
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected,
                    "{}",
                    candidate.name()
                );
            }
        }
        // Exercise the production entry point with reused and oversized scratch.
        let mut actual = vec![f32::NAN; rows + 17];
        for _ in 0..2 {
            compute_pq8_distance_into(tables.as_flattened(), sub_vectors, &codes, &mut actual);
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[rstest]
    fn test_unaligned_inputs_and_output(
        #[values(0, 1, 3, 15)] code_offset: usize,
        #[values(0, 1, 7)] float_offset: usize,
    ) {
        let (rows, sub_vectors) = (2051, 7);
        let table = (0..float_offset + sub_vectors * 256)
            .map(|i| (i % 513) as f32 * 0.017 - 4.0)
            .collect::<Vec<_>>();
        let tables = table[float_offset..].as_chunks::<256>().0;
        let codes = (0..code_offset + rows * sub_vectors)
            .map(|i| (i * 127 + i / 13) as u8)
            .collect::<Vec<_>>();
        let codes = &codes[code_offset..];
        let mut expected = vec![0.0; rows];
        scan_portable(codes, tables, &mut expected);
        for candidate in SCAN.candidates() {
            if let Some(kernel) = candidate.kernel() {
                let mut actual = vec![123.0; float_offset + rows + 16];
                kernel.call(
                    codes,
                    tables,
                    &mut actual[float_offset..float_offset + rows],
                );
                assert_eq!(actual[float_offset..float_offset + rows], expected);
                assert!(actual[..float_offset].iter().all(|&x| x == 123.0));
                assert!(actual[float_offset + rows..].iter().all(|&x| x == 123.0));
            }
        }
    }

    #[rstest]
    #[case::finite(&[0.0, -0.0, f32::MAX, -f32::MAX, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::from_bits(1), -f32::from_bits(1)])]
    #[case::nonfinite(&[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7fc01234), f32::from_bits(0xffc05678)])]
    fn test_exceptional_values(#[case] values: &[f32], #[values(1, 3, 4, 7)] sub_vectors: usize) {
        let rows = 2051;
        let tables = (0..sub_vectors)
            .map(|sub| std::array::from_fn(|i| values[(i + sub) % values.len()]))
            .collect::<Vec<[f32; 256]>>();
        let codes = (0..rows * sub_vectors)
            .map(|i| (i * 127) as u8)
            .collect::<Vec<_>>();
        let expected = (0..rows)
            .map(|row| {
                tables.iter().enumerate().fold(0.0f32, |sum, (sub, table)| {
                    sum + table[codes[sub * rows + row] as usize]
                })
            })
            .collect::<Vec<_>>();
        for candidate in SCAN.candidates() {
            if let Some(kernel) = candidate.kernel() {
                let mut actual = vec![f32::NAN; rows];
                kernel.call(&codes, &tables, &mut actual);
                for (&a, &b) in actual.iter().zip(&expected) {
                    if b.is_nan() {
                        assert!(a.is_nan(), "{}", candidate.name());
                    } else {
                        assert_eq!(a.to_bits(), b.to_bits(), "{}", candidate.name());
                    }
                }
            }
        }
    }

    #[test]
    fn test_signed_zero_and_colliding_nans() {
        // Starting from +0.0 turns all-negative-zero sums into +0.0 (IEEE-754: +0.0 + -0.0 = +0.0).
        for sub_vectors in [1usize, 4, 5] {
            let rows = 9;
            let tables = vec![[-0.0f32; NUM_CENTROIDS]; sub_vectors];
            let codes = vec![0u8; rows * sub_vectors];
            for candidate in SCAN.candidates() {
                if let Some(kernel) = candidate.kernel() {
                    let mut actual = vec![f32::NAN; rows];
                    kernel.call(&codes, &tables, &mut actual);
                    assert!(
                        actual.iter().all(|v| v.to_bits() == 0.0f32.to_bits()),
                        "{} (sub_vectors={sub_vectors})",
                        candidate.name()
                    );
                }
            }
        }

        // Colliding NaN payloads and +Inf + -Inf in the same row must stay NaN.
        let rows = 9;
        let tables = [
            [f32::from_bits(0x7fc01234); NUM_CENTROIDS],
            [0.0f32; NUM_CENTROIDS],
            [f32::INFINITY; NUM_CENTROIDS],
            [f32::NEG_INFINITY; NUM_CENTROIDS],
            [f32::from_bits(0xffc05678); NUM_CENTROIDS],
        ];
        let codes = vec![0u8; rows * tables.len()];
        for candidate in SCAN.candidates() {
            if let Some(kernel) = candidate.kernel() {
                let mut actual = vec![0.0f32; rows];
                kernel.call(&codes, &tables, &mut actual);
                assert!(actual.iter().all(|v| v.is_nan()), "{}", candidate.name());
            }
        }
    }

    #[test]
    fn test_empty_tables_and_trailing_code_bytes() {
        for candidate in SCAN.candidates() {
            if let Some(kernel) = candidate.kernel() {
                let mut dists = vec![f32::NAN; 17];
                kernel.call(&[], &[], &mut dists);
                assert!(
                    dists.iter().all(|v| v.to_bits() == 0.0f32.to_bits()),
                    "{}",
                    candidate.name()
                );

                // Extra trailing bytes in `codes` past `rows * sub_vectors` must be ignored.
                let rows = 11;
                let tables = [
                    std::array::from_fn::<f32, NUM_CENTROIDS, _>(|i| i as f32 * 0.25),
                    std::array::from_fn::<f32, NUM_CENTROIDS, _>(|i| -(i as f32) * 0.125),
                    std::array::from_fn::<f32, NUM_CENTROIDS, _>(|i| i as f32 * 0.5),
                    std::array::from_fn::<f32, NUM_CENTROIDS, _>(|i| i as f32 * 0.75),
                    std::array::from_fn::<f32, NUM_CENTROIDS, _>(|i| i as f32 * 0.0625),
                ];
                let mut codes = (0..rows * tables.len())
                    .map(|i| ((i * 29 + 7) & 0xff) as u8)
                    .collect::<Vec<_>>();
                codes.extend_from_slice(&[0xff; 37]);
                let expected = (0..rows)
                    .map(|row| {
                        tables
                            .iter()
                            .enumerate()
                            .fold(0.0f32, |sum, (sub, table)| {
                                sum + table[codes[sub * rows + row] as usize]
                            })
                            .to_bits()
                    })
                    .collect::<Vec<_>>();
                let mut actual = vec![f32::NAN; rows];
                kernel.call(&codes, &tables, &mut actual);
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected,
                    "{}",
                    candidate.name()
                );
            }
        }
    }
}
