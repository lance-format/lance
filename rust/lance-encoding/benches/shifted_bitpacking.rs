// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use lance_encoding::encodings::physical::shifted_bitpacking::ShiftedBitpacking;

/// Generates `count` `u32` words that fit a `ShiftedBitpacking` window: the low
/// `shift` bits are zero and bits at or above `shift + packed_bits` are zero, so
/// every value round-trips without tripping the window-mismatch check.
fn sample_words(count: usize, packed_bits: u64, shift: u64) -> Vec<u32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let window = u64::MAX >> (64 - packed_bits);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state & window) << shift) as u32
        })
        .collect()
}

fn bench_pack(c: &mut Criterion) {
    // fp16 embeddings widened to f32: 19 significant bits with 13 trailing zeros.
    let codec = ShiftedBitpacking::try_new(32, 19, 13).unwrap();
    let values = sample_words(1_000_000, 19, 13);

    let mut group = c.benchmark_group("shifted_bitpacking_pack");
    group.throughput(Throughput::Elements(values.len() as u64));
    group.bench_function("fp16_in_f32_1m_values", |b| {
        b.iter(|| {
            let mut out = Vec::new();
            codec.pack(black_box(&values), &mut out).unwrap();
            black_box(out);
        })
    });
    group.finish();
}

fn bench_decompress(c: &mut Criterion) {
    let codec = ShiftedBitpacking::try_new(32, 19, 13).unwrap();
    let values = sample_words(1_000_000, 19, 13);
    let mut packed = Vec::new();
    codec.pack(&values, &mut packed).unwrap();

    let mut group = c.benchmark_group("shifted_bitpacking_decompress");
    group.throughput(Throughput::Elements(values.len() as u64));
    group.bench_function("fp16_in_f32_1m_values", |b| {
        b.iter(|| {
            black_box(
                codec
                    .decompress(black_box(&packed), values.len() as u64)
                    .unwrap(),
            )
        });
    });
    group.finish();
}

criterion_group!(benches, bench_pack, bench_decompress);
criterion_main!(benches);
