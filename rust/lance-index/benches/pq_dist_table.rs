// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmark of building PQ distance table.

use std::hint::black_box;
use std::sync::Arc;

use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use lance_arrow::{ArrowFloatType, FixedSizeListArrayExt, FloatArray};
use lance_core::ROW_ID;
use lance_index::vector::PQ_CODE_COLUMN;
use lance_index::vector::pq::ProductQuantizer;
use lance_index::vector::pq::distance::*;
use lance_index::vector::pq::storage::ProductQuantizationStorage;
use lance_index::vector::storage::VectorStore;
use lance_linalg::distance::{DistanceType, Dot, L2, dot::DotPrepared, l2::L2Prepared};
use lance_testing::datagen::generate_random_array_with_seed;
use rand::{Rng, SeedableRng, prelude::StdRng};

#[cfg(target_os = "linux")]
use lance_testing::pprof::{Output, PProfProfiler};

const DIM: usize = 128;
const PQ: usize = DIM / 8;
const TOTAL: usize = 16 * 1000;

fn construct_dist_table(c: &mut Criterion) {
    // Sub-vector dimensions 8 and 16.
    for num_sub_vectors in [PQ, PQ / 2] {
        construct_dist_table_for_type::<Float16Type>(c, "f16", num_sub_vectors);
        construct_dist_table_for_type::<Float32Type>(c, "f32", num_sub_vectors);
        construct_dist_table_for_type::<Float64Type>(c, "f64", num_sub_vectors);
    }
}

fn construct_prepared_table(c: &mut Criterion) {
    let codebook = generate_random_array_with_seed::<Float32Type>(256 * DIM, [88; 32]);
    let query = generate_random_array_with_seed::<Float32Type>(DIM, [32; 32]);
    let sub_dim = DIM / PQ;
    let block_size = 256 * sub_dim;
    let dot_targets = codebook
        .as_slice()
        .chunks_exact(block_size)
        .map(|block| DotPrepared::new(block, sub_dim))
        .collect::<Vec<_>>();
    let l2_targets = codebook
        .as_slice()
        .chunks_exact(block_size)
        .map(|block| L2Prepared::new(block, sub_dim))
        .collect::<Vec<_>>();

    c.bench_function(
        format!(
            "construct_dist_table_prepared: {},PQ={},DIM={},type=f32",
            DistanceType::L2,
            PQ,
            DIM,
        )
        .as_str(),
        |b| {
            b.iter(|| {
                black_box(build_distance_table_l2_prepared(
                    &l2_targets,
                    query.as_slice(),
                ));
            })
        },
    );

    c.bench_function(
        format!(
            "construct_dist_table_prepared: {},PQ={},DIM={},type=f32",
            DistanceType::Dot,
            PQ,
            DIM,
        )
        .as_str(),
        |b| {
            b.iter(|| {
                black_box(build_distance_table_dot_prepared(
                    &dot_targets,
                    query.as_slice(),
                ));
            })
        },
    );
}

fn construct_dist_table_for_type<T: ArrowFloatType>(
    c: &mut Criterion,
    type_name: &str,
    num_sub_vectors: usize,
) where
    T::Native: L2 + Dot,
    T::ArrayType: FloatArray<T>,
{
    let codebook = generate_random_array_with_seed::<T>(256 * DIM, [88; 32]);
    let query = generate_random_array_with_seed::<T>(DIM, [32; 32]);

    c.bench_function(
        format!(
            "construct_dist_table: {},PQ={},DIM={},type={}",
            DistanceType::L2,
            num_sub_vectors,
            DIM,
            type_name
        )
        .as_str(),
        |b| {
            b.iter(|| {
                black_box(build_distance_table_l2(
                    codebook.as_slice(),
                    8,
                    num_sub_vectors,
                    query.as_slice(),
                ));
            })
        },
    );

    c.bench_function(
        format!(
            "construct_dist_table: {},PQ={},DIM={},type={}",
            DistanceType::Dot,
            num_sub_vectors,
            DIM,
            type_name
        )
        .as_str(),
        |b| {
            b.iter(|| {
                black_box(build_distance_table_dot(
                    codebook.as_slice(),
                    8,
                    num_sub_vectors,
                    query.as_slice(),
                ));
            })
        },
    );
}

fn compute_distances(c: &mut Criterion) {
    compute_distances_for_type::<Float16Type>(c, "f16", TOTAL, PQ);
    compute_distances_for_type::<Float32Type>(c, "f32", TOTAL, PQ);
    compute_distances_for_type::<Float64Type>(c, "f64", TOTAL, PQ);
    // Short partitions, gather dispatch and block boundaries, and wide PQ8
    // codes exercise different scan costs without including index training.
    for (rows, sub_vectors) in [(32, 8), (511, 32), (512, 32), (2049, 96), (65536, 96)] {
        compute_distances_for_type::<Float32Type>(c, "f32", rows, sub_vectors);
    }
}

fn compute_distances_for_type<T: ArrowFloatType>(
    c: &mut Criterion,
    type_name: &str,
    rows: usize,
    sub_vectors: usize,
) where
    T::Native: L2 + Dot,
    T::ArrayType: FloatArray<T>,
{
    let dimension = sub_vectors * 8;
    let codebook = generate_random_array_with_seed::<T>(256 * dimension, [88; 32]);
    let query = generate_random_array_with_seed::<T>(dimension, [32; 32]);

    let mut rnd = StdRng::from_seed([32; 32]);
    let code = UInt8Array::from_iter_values((0..rows * sub_vectors).map(|_| rnd.random::<u8>()));

    for dt in [DistanceType::L2, DistanceType::Cosine, DistanceType::Dot] {
        let pq = ProductQuantizer::new(
            sub_vectors,
            8,
            dimension,
            FixedSizeListArray::try_new_from_values(codebook.clone(), dimension as i32).unwrap(),
            dt,
        );

        c.bench_function(
            format!(
                "compute_distances: {},{},PQ={},DIM={},type={}",
                rows, dt, sub_vectors, dimension, type_name
            )
            .as_str(),
            |b| {
                b.iter(|| {
                    black_box(pq.compute_distances(&query, &code).unwrap());
                })
            },
        );
    }
}

fn construct_pairwise_dist_table(c: &mut Criterion) {
    for (num_bits, num_sub_vectors, dimension) in
        [(8u32, 96usize, 1536usize), (8, 96, 768), (4, 96, 1536)]
    {
        construct_pairwise_dist_table_for_type::<Float16Type>(
            c,
            "f16",
            num_bits,
            num_sub_vectors,
            dimension,
        );
        construct_pairwise_dist_table_for_type::<Float32Type>(
            c,
            "f32",
            num_bits,
            num_sub_vectors,
            dimension,
        );
        construct_pairwise_dist_table_for_type::<Float64Type>(
            c,
            "f64",
            num_bits,
            num_sub_vectors,
            dimension,
        );
    }
}

fn construct_pairwise_dist_table_for_type<T: ArrowFloatType>(
    c: &mut Criterion,
    type_name: &str,
    num_bits: u32,
    num_sub_vectors: usize,
    dimension: usize,
) where
    T::ArrayType: FloatArray<T>,
{
    let num_centroids = 2_usize.pow(num_bits);
    let codebook_values = generate_random_array_with_seed::<T>(num_centroids * dimension, [88; 32]);
    let codebook =
        FixedSizeListArray::try_new_from_values(codebook_values, dimension as i32).unwrap();
    let code_bytes = if num_bits == 4 {
        num_sub_vectors / 2
    } else {
        num_sub_vectors
    };
    let row_ids = Arc::new(UInt64Array::from_iter_values(0..2u64));
    let codes = Arc::new(
        FixedSizeListArray::try_new_from_values(
            UInt8Array::from_iter_values((0..2 * code_bytes).map(|i| {
                let row = i / code_bytes;
                let byte_idx = i % code_bytes;
                if num_bits == 4 {
                    let lo = ((row * 5 + byte_idx) & 0x0F) as u8;
                    let hi = ((row * 11 + byte_idx + 1) & 0x0F) as u8;
                    lo | (hi << 4)
                } else {
                    ((row * 17 + byte_idx) % num_centroids) as u8
                }
            })),
            code_bytes as i32,
        )
        .unwrap(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new(PQ_CODE_COLUMN, codes.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(schema, vec![row_ids, codes]).unwrap();

    for dt in [DistanceType::L2, DistanceType::Dot] {
        c.bench_function(
            format!(
                "construct_pairwise_dist_table: {},PQ{}={},DIM={},type={}",
                dt, num_bits, num_sub_vectors, dimension, type_name
            )
            .as_str(),
            |b| {
                b.iter_batched_ref(
                    || {
                        ProductQuantizationStorage::new(
                            codebook.clone(),
                            batch.clone(),
                            num_bits,
                            num_sub_vectors,
                            dimension,
                            dt,
                            true,
                            None,
                        )
                        .unwrap()
                    },
                    |storage| black_box(storage.dist_between(0, 1)),
                    BatchSize::PerIteration,
                )
            },
        );
    }
}

#[cfg(target_os = "linux")]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10)
        .with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)));
    targets = construct_dist_table, construct_prepared_table, compute_distances, construct_pairwise_dist_table);

#[cfg(not(target_os = "linux"))]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = construct_dist_table, construct_prepared_table, compute_distances, construct_pairwise_dist_table);

criterion_main!(benches);
