// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::hint::black_box;

use arrow_array::types::Float32Type;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use lance_index::vector::kmeans::{KMeansAlgo, KMeansAlgoFloat};
use lance_linalg::distance::DistanceType;
use lance_testing::datagen::generate_random_array_with_seed;
use rand::{SeedableRng, rngs::SmallRng, seq::SliceRandom};

fn bench_recompute_centroids(c: &mut Criterion) {
    let mut group = c.benchmark_group("kmeans_recompute_centroids");

    let cases = [
        ("pq_subvector", 65_536, 8, 256),
        ("large_narrow_ivf", 262_144, 64, 8192),
        ("large_wide_ivf", 65_536, 1024, 4096),
    ];

    for (name, num_vectors, dimension, k) in cases {
        let data = generate_random_array_with_seed::<Float32Type>(num_vectors * dimension, [9; 32]);
        let mut membership = (0..num_vectors)
            .map(|row| Some((row % k) as u32))
            .collect::<Vec<_>>();
        membership.shuffle(&mut SmallRng::seed_from_u64(9));
        let cluster_sizes = vec![num_vectors / k; k];

        group.bench_with_input(
            BenchmarkId::new(name, format!("{num_vectors}x{dimension}d_{k}k")),
            &num_vectors,
            |b, _| {
                b.iter(|| {
                    let mut cluster_sizes = cluster_sizes.clone();
                    black_box(KMeansAlgoFloat::<Float32Type>::to_kmeans(
                        black_box(data.values()),
                        dimension,
                        k,
                        black_box(&membership),
                        &mut cluster_sizes,
                        DistanceType::L2,
                        0.0,
                    ))
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_recompute_centroids);
criterion_main!(benches);
