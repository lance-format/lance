// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::LazyCell;
use std::hint::black_box;
use std::iter::repeat_with;
use std::ops::Deref;

use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use half::{bf16, f16};
use num_traits::Float;
use rand::Rng;

use lance_arrow::{ArrowFloatType, FloatArray, bfloat16::BFloat16Type};
use lance_linalg::distance::{norm_l2, norm_l2_impl};
use lance_testing::datagen::generate_random_array_with_seed;

#[cfg(target_os = "linux")]
use lance_testing::pprof::{Output, PProfProfiler};

const DIMENSION: usize = 1024;
const TOTAL: usize = 1024 * 1024; // 1M vectors

#[allow(clippy::type_complexity)]
fn run_bench<T: ArrowFloatType, A: Deref<Target = [T::Native]>>(
    c: &mut Criterion,
    make_target: impl FnOnce() -> A,
    auto_vec_impl: fn(&[T::Native]) -> f32,
    simd_impl: Option<fn(&[T::Native]) -> f32>,
) where
    T::Native: Float,
{
    let type_name = std::any::type_name::<T::Native>();
    // A filtered run of the short benchmarks should skip these large inputs.
    let target = LazyCell::new(make_target);

    c.bench_function(format!("NormL2({type_name}, scalar)").as_str(), |b| {
        let target = &**target;
        b.iter(|| {
            target
                .chunks(DIMENSION)
                .map(|arr| arr.iter().map(|&x| x * x).sum::<T::Native>().sqrt())
                .collect::<Vec<_>>()
        });
    });

    c.bench_function(
        format!("NormL2({type_name}, auto-vectorization)").as_str(),
        |b| {
            let target = &**target;
            b.iter(|| {
                black_box(
                    target
                        .as_chunks::<DIMENSION>()
                        .0
                        .iter()
                        .map(|v| auto_vec_impl(v))
                        .collect::<Vec<_>>(),
                );
            });
        },
    );

    if let Some(simd_impl) = simd_impl {
        c.bench_function(
            format!("NormL2({type_name}, SIMD)", type_name = type_name).as_str(),
            |b| {
                let target = &**target;
                b.iter(|| {
                    black_box(
                        target
                            .as_chunks::<DIMENSION>()
                            .0
                            .iter()
                            .map(|v| simd_impl(v))
                            .collect::<Vec<_>>(),
                    );
                });
            },
        );
    }
}

fn bench_distance(c: &mut Criterion) {
    // We currently don't have a SIMD implementation for bf16.
    run_bench::<BFloat16Type, _>(
        c,
        || {
            let mut rng = rand::rng();
            repeat_with(|| rng.random::<u16>())
                .map(bf16::from_bits)
                .take(TOTAL * DIMENSION)
                .collect::<Vec<_>>()
        },
        norm_l2,
        None,
    );

    run_bench::<Float16Type, _>(
        c,
        || {
            generate_random_array_with_seed::<Float16Type>(TOTAL * DIMENSION, [42; 32])
                .into_parts()
                .1
        },
        norm_l2_impl::<f16, f32, 32>,
        Some(norm_l2),
    );

    run_bench::<Float32Type, _>(
        c,
        || {
            generate_random_array_with_seed::<Float32Type>(TOTAL * DIMENSION, [42; 32])
                .into_parts()
                .1
        },
        norm_l2_impl::<f32, f32, 16>,
        Some(norm_l2),
    );

    run_bench::<Float64Type, _>(
        c,
        || {
            generate_random_array_with_seed::<Float64Type>(TOTAL * DIMENSION, [42; 32])
                .into_parts()
                .1
        },
        norm_l2_impl::<f64, f32, 8>,
        Some(norm_l2),
    );
}

fn bench_short_f32(c: &mut Criterion) {
    let input = generate_random_array_with_seed::<Float32Type>(32, [42; 32]);
    let mut group = c.benchmark_group("NormL2Short/f32");
    for dim in [7, 8, 9, 15, 16, 17, 32] {
        let vector = &input.as_slice()[..dim];
        group.bench_with_input(BenchmarkId::new("generic", dim), &vector, |b, vector| {
            b.iter(|| norm_l2_impl::<f32, f32, 16>(black_box(*vector)));
        });
        group.bench_with_input(BenchmarkId::new("dispatch", dim), &vector, |b, vector| {
            b.iter(|| norm_l2(black_box(*vector)));
        });
    }
    group.finish();
}

#[cfg(target_os = "linux")]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10)
        .with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)));
    targets = bench_distance, bench_short_f32);

// Non-linux version does not support pprof.
#[cfg(not(target_os = "linux"))]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_distance, bench_short_f32);

criterion_main!(benches);
