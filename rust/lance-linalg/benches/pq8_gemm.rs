// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Microbenchmark comparing transposed PQ8 LUT distance-table scanning against
//! batched online-decode + GEMM (`AVX-512` and `AMX`, `bf16` and `f16`) across
//! sub-vector widths (`dsub`) and query batch sizes (`b_list`).

use std::hint::black_box;
use std::io::Write;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use half::{bf16, f16};
use lance_linalg::distance::l2::L2Prepared;
use lance_linalg::simd::pq8_gemm::{
    Pq8DecodedBlock, Pq8PackedQueries, available_pq8_gemm_bf16_kernels,
    available_pq8_gemm_f16_kernels, convert_f32_to_bf16, decode_pq8_transposed_block,
    pack_queries_vnni,
};

const NUM_CENTROIDS: usize = 256;
const LUT_BLOCK_ROWS: usize = 2048;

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
        table[((w >> 56) & 0xff) as usize],
    ];
    for k in 0..8 {
        sum[k] += v[k];
    }
}

/// L1-blocked 4-subvector transposed PQ8 LUT scan matching `lance-index`'s `pq::scan`.
fn scan_pq8_lut_transposed(codes: &[u8], tables: &[[f32; NUM_CENTROIDS]], distances: &mut [f32]) {
    let num_rows = distances.len();
    let m_sub = tables.len();
    for start in (0..num_rows).step_by(LUT_BLOCK_ROWS) {
        let end = num_rows.min(start + LUT_BLOCK_ROWS);
        let dist_block = &mut distances[start..end];
        let mut sub = 0;
        while sub + 4 <= m_sub {
            let c0 = &codes[sub * num_rows + start..sub * num_rows + end];
            let c1 = &codes[(sub + 1) * num_rows + start..(sub + 1) * num_rows + end];
            let c2 = &codes[(sub + 2) * num_rows + start..(sub + 2) * num_rows + end];
            let c3 = &codes[(sub + 3) * num_rows + start..(sub + 3) * num_rows + end];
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
                let mut sum = if sub == 0 { [0.0f32; 8] } else { *d };
                add_table_8(&mut sum, &tables[sub], b0);
                add_table_8(&mut sum, &tables[sub + 1], b1);
                add_table_8(&mut sum, &tables[sub + 2], b2);
                add_table_8(&mut sum, &tables[sub + 3], b3);
                *d = sum;
            }
            for ((((dst, &i0), &i1), &i2), &i3) in d_rem
                .iter_mut()
                .zip(c0_rem)
                .zip(c1_rem)
                .zip(c2_rem)
                .zip(c3_rem)
            {
                let sum = if sub == 0 { 0.0 } else { *dst };
                *dst = (((sum + tables[sub][i0 as usize]) + tables[sub + 1][i1 as usize])
                    + tables[sub + 2][i2 as usize])
                    + tables[sub + 3][i3 as usize];
            }
            sub += 4;
        }
        for (s, table) in tables[sub..].iter().enumerate() {
            let col = &codes[(sub + s) * num_rows + start..(sub + s) * num_rows + end];
            if sub + s == 0 {
                for (dst, &idx) in dist_block.iter_mut().zip(col) {
                    *dst = table[idx as usize];
                }
            } else {
                for (dst, &idx) in dist_block.iter_mut().zip(col) {
                    *dst += table[idx as usize];
                }
            }
        }
    }
}

fn bench_pq8_decode_gemm_vs_lut(c: &mut Criterion) {
    let bf16_kernels = available_pq8_gemm_bf16_kernels();
    let f16_kernels = available_pq8_gemm_f16_kernels();
    writeln!(
        std::io::stderr().lock(),
        "pq8_gemm bench: bf16_kernels={:?}, f16_kernels={:?}",
        bf16_kernels.iter().map(|k| k.backend()).collect::<Vec<_>>(),
        f16_kernels.iter().map(|k| k.backend()).collect::<Vec<_>>(),
    )
    .unwrap();

    let n_list = 1024usize;
    let batch_sizes = [1usize, 2, 4, 8, 12, 16, 32, 64];
    let configs = [
        ("dsub8_dim128", 16usize, 8usize),
        ("dsub16_dim768", 48usize, 16usize),
        ("dsub24_dim1536", 64usize, 24usize),
    ];

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    fn next_f32(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.1
    }

    for (cfg_name, m_sub, dsub) in configs {
        let dim = m_sub * dsub;
        let n_blk_max = if dim >= 768 { 128 } else { 256 };

        let cb_f32: Vec<f32> = (0..m_sub * NUM_CENTROIDS * dsub)
            .map(|_| next_f32(&mut seed))
            .collect();
        let l2_targets: Vec<L2Prepared> = (0..m_sub)
            .map(|sub| {
                let start = sub * NUM_CENTROIDS * dsub;
                L2Prepared::new(&cb_f32[start..start + NUM_CENTROIDS * dsub], dsub)
            })
            .collect();
        let cb_norm2: Vec<f32> = cb_f32
            .chunks_exact(dsub)
            .map(|sub| sub.iter().map(|&v| v * v).sum())
            .collect();

        let mut cb_bf16 = Vec::new();
        convert_f32_to_bf16(&cb_f32, &mut cb_bf16);
        let cb_f16: Vec<f16> = cb_f32.iter().map(|&v| f16::from_f32(v)).collect();

        let codes: Vec<u8> = (0..m_sub * n_list)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 56) as u8
            })
            .collect();

        let mut group = c.benchmark_group(format!("pq8_l2_n1024/{cfg_name}"));
        for &b_list in &batch_sizes {
            group.throughput(Throughput::Elements((n_list * b_list) as u64));

            let q_f32: Vec<f32> = (0..b_list * dim).map(|_| next_f32(&mut seed)).collect();
            let q_f16: Vec<f16> = q_f32.iter().map(|&v| f16::from_f32(v)).collect();

            // 1. Pre-prepared L2 LUT construction + L1-blocked transposed LUT scan
            let mut lut = vec![0.0f32; m_sub * NUM_CENTROIDS];
            let mut lut_dists = vec![0.0f32; n_list];
            group.bench_with_input(BenchmarkId::new("lut_f32", b_list), &b_list, |b, _| {
                b.iter(|| {
                    let mut checksum = 0.0f32;
                    for q in q_f32.chunks_exact(dim) {
                        for (sub_idx, (target, sub_q)) in
                            l2_targets.iter().zip(q.chunks_exact(dsub)).enumerate()
                        {
                            target.distances_into(
                                sub_q,
                                &mut lut[sub_idx * NUM_CENTROIDS..(sub_idx + 1) * NUM_CENTROIDS],
                            );
                        }
                        let tables = &lut.as_chunks::<NUM_CENTROIDS>().0[..m_sub];
                        scan_pq8_lut_transposed(black_box(&codes), tables, &mut lut_dists);
                        checksum += lut_dists[0];
                    }
                    black_box(checksum)
                })
            });

            // 2. BF16 online-decode + GEMM kernels (AVX-512 BF16, AMX-BF16)
            for &kernel in &bf16_kernels {
                let id = format!("{:?}", kernel.backend());
                let mut q_bf16 = Vec::<bf16>::new();
                let mut q_norm2 = vec![0.0f32; b_list];
                let mut b_packed = Pq8PackedQueries::<bf16>::new();
                let mut a_blk = Pq8DecodedBlock::<bf16>::new();
                let mut cand_norm2 = Vec::new();
                let mut dots = Vec::new();
                let mut out_dists = vec![0.0f32; n_list * b_list];

                group.bench_with_input(BenchmarkId::new(&id, b_list), &b_list, |b, _| {
                    b.iter(|| {
                        for (qn2, q) in q_norm2.iter_mut().zip(q_f32.chunks_exact(dim)) {
                            *qn2 = q.iter().map(|&v| v * v).sum();
                        }
                        convert_f32_to_bf16(black_box(&q_f32), &mut q_bf16);
                        let n_pad = pack_queries_vnni(&q_bf16, b_list, dim, &mut b_packed);
                        let mut blk_start = 0;
                        while blk_start < n_list {
                            let n_blk = (n_list - blk_start).min(n_blk_max);
                            decode_pq8_transposed_block(
                                black_box(&codes),
                                n_list,
                                blk_start,
                                n_blk,
                                m_sub,
                                dsub,
                                &cb_bf16,
                                Some((&cb_norm2, &mut cand_norm2)),
                                &mut a_blk,
                            );
                            kernel.score(&a_blk, &b_packed, &mut dots);
                            for i in 0..n_blk {
                                let cn2 = cand_norm2[i];
                                let dot_row = &dots[i * n_pad..i * n_pad + b_list];
                                let dst_row = &mut out_dists
                                    [(blk_start + i) * b_list..(blk_start + i + 1) * b_list];
                                for qi in 0..b_list {
                                    dst_row[qi] = (q_norm2[qi] + cn2 - 2.0 * dot_row[qi]).max(0.0);
                                }
                            }
                            blk_start += n_blk;
                        }
                        black_box(out_dists[0])
                    })
                });
            }

            // 3. Native FP16 online-decode + GEMM kernels (AVX-512 FP16, AMX-FP16)
            for &kernel in &f16_kernels {
                let id = format!("{:?}", kernel.backend());
                let mut q_norm2 = vec![0.0f32; b_list];
                let mut b_packed = Pq8PackedQueries::<f16>::new();
                let mut a_blk = Pq8DecodedBlock::<f16>::new();
                let mut cand_norm2 = Vec::new();
                let mut dots = Vec::new();
                let mut out_dists = vec![0.0f32; n_list * b_list];

                group.bench_with_input(BenchmarkId::new(&id, b_list), &b_list, |b, _| {
                    b.iter(|| {
                        for (qn2, q) in q_norm2.iter_mut().zip(q_f16.chunks_exact(dim)) {
                            *qn2 = q
                                .iter()
                                .map(|&v| {
                                    let f = v.to_f32();
                                    f * f
                                })
                                .sum();
                        }
                        let n_pad =
                            pack_queries_vnni(black_box(&q_f16), b_list, dim, &mut b_packed);
                        let mut blk_start = 0;
                        while blk_start < n_list {
                            let n_blk = (n_list - blk_start).min(n_blk_max);
                            decode_pq8_transposed_block(
                                black_box(&codes),
                                n_list,
                                blk_start,
                                n_blk,
                                m_sub,
                                dsub,
                                &cb_f16,
                                Some((&cb_norm2, &mut cand_norm2)),
                                &mut a_blk,
                            );
                            kernel.score(&a_blk, &b_packed, &mut dots);
                            for i in 0..n_blk {
                                let cn2 = cand_norm2[i];
                                let dot_row = &dots[i * n_pad..i * n_pad + b_list];
                                let dst_row = &mut out_dists
                                    [(blk_start + i) * b_list..(blk_start + i + 1) * b_list];
                                for qi in 0..b_list {
                                    dst_row[qi] = (q_norm2[qi] + cn2 - 2.0 * dot_row[qi]).max(0.0);
                                }
                            }
                            blk_start += n_blk;
                        }
                        black_box(out_dists[0])
                    })
                });
            }
        }
        group.finish();
    }
}

criterion_group!(
    name = benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_pq8_decode_gemm_vs_lut
);
criterion_main!(benches);
