// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare the [`PartitionMap`] lookup with the legacy `HashMap` lookup used
//! for precomputed IVF partitions, in both of the map's layouts.
//!
//! Run with:
//!   cargo bench -p lance-index --bench partition_map

#![allow(clippy::print_stdout)]

use std::collections::HashMap;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use lance_index::vector::ivf::PartitionMap;

const NUM_FRAGMENTS: u32 = 64;
const FRAGMENT_ROWS: u32 = 65_536; // 2^16
const TOTAL_ROWS: u64 = NUM_FRAGMENTS as u64 * FRAGMENT_ROWS as u64; // 2^22
const NUM_PARTITIONS: u32 = 4_096;
const LOOKUPS: usize = 1_000_000;

/// Rows kept by a sparse fragment, and the offsets between them.
///
/// A stable-row-id table keeps its ids after deletions and overwrites, so a
/// fragment ends up with a few rows spread over a wide offset span: a dense map
/// would index the span, a sparse one only the rows.
const SPARSE_ROWS: u32 = 4_096;
const SPARSE_STRIDE: u32 = 1 << 18;

fn row_id(fragment: u32, offset: u32) -> u64 {
    ((fragment as u64) << 32) | u64::from(offset)
}

fn partition(fragment: u32, offset: u32) -> u32 {
    let mut x = (fragment as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (offset as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    (x % u64::from(NUM_PARTITIONS)) as u32
}

fn build_hashmap() -> HashMap<u64, u32> {
    let mut map = HashMap::with_capacity(TOTAL_ROWS as usize);
    for fragment in 0..NUM_FRAGMENTS {
        for offset in 0..FRAGMENT_ROWS {
            map.insert(row_id(fragment, offset), partition(fragment, offset));
        }
    }
    map
}

fn build_partition_map() -> PartitionMap {
    let mut map = PartitionMap::new();
    for fragment in 0..NUM_FRAGMENTS {
        for offset in 0..FRAGMENT_ROWS {
            map.insert(row_id(fragment, offset), partition(fragment, offset));
        }
    }
    map
}

fn sparse_row_id(index: u32) -> u64 {
    row_id(0, index * SPARSE_STRIDE)
}

fn build_sparse_partition_map() -> PartitionMap {
    let mut map = PartitionMap::new();
    for index in 0..SPARSE_ROWS {
        let offset = index * SPARSE_STRIDE;
        map.insert(sparse_row_id(index), partition(0, offset));
    }
    map
}

fn lookup_hashmap(map: &HashMap<u64, u32>, ids: &[u64]) -> u64 {
    let mut sum = 0u64;
    for id in ids {
        if let Some(partition) = map.get(id) {
            sum = sum.wrapping_add(u64::from(*partition));
        }
    }
    sum
}

fn lookup_partition_map(map: &PartitionMap, ids: &[u64]) -> u64 {
    let mut sum = 0u64;
    for id in ids {
        if let Some(partition) = map.get(*id) {
            sum = sum.wrapping_add(u64::from(partition));
        }
    }
    sum
}

fn random_ids() -> Vec<u64> {
    let mut ids = Vec::with_capacity(LOOKUPS);
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..LOOKUPS {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let fragment = (state >> 32) as u32 % NUM_FRAGMENTS;
        let offset = (state as u32) % FRAGMENT_ROWS;
        ids.push(row_id(fragment, offset));
    }
    ids
}

fn bench_build(c: &mut Criterion) {
    c.bench_function("partition_map/build/hashmap", |b| {
        b.iter(|| black_box(build_hashmap()))
    });
    c.bench_function("partition_map/build/dense", |b| {
        b.iter(|| black_box(build_partition_map()))
    });
    // 4,096 rows over a span no dense map could index, so this must stay
    // proportional to the row count rather than to the offset span.
    c.bench_function("partition_map/build/sparse", |b| {
        b.iter(|| black_box(build_sparse_partition_map()))
    });
}

fn bench_lookup(c: &mut Criterion) {
    let hashmap = build_hashmap();
    let dense = build_partition_map();
    let ids = random_ids();

    // Both maps agree; guard the benchmark against a lookup that silently
    // stops finding rows.
    for id in ids.iter().step_by(1_000) {
        assert_eq!(hashmap.get(id).copied(), dense.get(*id));
    }

    let sparse = build_sparse_partition_map();
    let sparse_ids: Vec<u64> = (0..SPARSE_ROWS).map(sparse_row_id).collect();
    for id in &sparse_ids {
        assert!(sparse.get(*id).is_some(), "sparse map lost a row");
    }

    // hashbrown stores one control byte plus a (u64, u32) pair per bucket.
    // This is a lower bound; the dense map is exactly four bytes per row.
    let hashmap_bytes = hashmap.capacity() as u64 * 13;
    let dense_bytes = TOTAL_ROWS * 4;
    println!(
        "partition_map memory: hashmap capacity={} entries, lower-bound {:.1} MiB; \
         dense {:.1} MiB ({:.2}x smaller)",
        hashmap.capacity(),
        hashmap_bytes as f64 / (1024.0 * 1024.0),
        dense_bytes as f64 / (1024.0 * 1024.0),
        hashmap_bytes as f64 / dense_bytes as f64,
    );

    c.bench_function("partition_map/lookup/hashmap", |b| {
        b.iter(|| black_box(lookup_hashmap(&hashmap, &ids)))
    });
    c.bench_function("partition_map/lookup/dense", |b| {
        b.iter(|| black_box(lookup_partition_map(&dense, &ids)))
    });
    c.bench_function("partition_map/lookup/sparse", |b| {
        b.iter(|| black_box(lookup_partition_map(&sparse, &sparse_ids)))
    });
}

criterion_group!(
    name = benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_build, bench_lookup
);
criterion_main!(benches);
