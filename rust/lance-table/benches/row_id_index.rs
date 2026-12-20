// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

// TODO:
// - [x] Create base cases with HashMap
// - [x] Create on-disk size measurement
// - [x] Create different cases for the index. Ideal, 25% deletions, 80% deletions + compaction.
// - [ ] Create a benchmark for the get method
//   - [x] Average over all valid values
//   - [ ] Time to get a value that is not in the index
// - [ ] Create a benchmark for the new method (building the in-memory index)
// Optional:
// - [ ] Create in-memory size measurement (if possible)

// Questions:
// How can I write out the file? Where should I put it?
// How can I take a argument to set the size of the index?

use std::{collections::HashMap, io::Write, ops::Range, sync::Arc};

use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_io::ReadBatchParams;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::pb;
use lance_table::rowids::{FragmentRowIdIndex, segment::U64Segment};
use lance_table::{
    rowids::{RowIdIndex, RowIdSequence, read_row_ids, rechunk_sequences, write_row_ids},
    utils::stream::{RowIdAndDeletesConfig, apply_row_id_and_deletes},
};
use prost::Message;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

#[path = "row_id_index/split.rs"]
mod split;

fn make_sequence(row_id_range: Range<u64>, deletions: usize) -> RowIdSequence {
    let mut sequence = RowIdSequence::from(row_id_range);

    // Delete every other row
    let delete_ids = sequence
        .iter()
        .step_by(2)
        .take(deletions)
        .collect::<Vec<_>>();
    sequence.delete(delete_ids);

    sequence
}

fn make_frag_sequences(
    num_rows: u64,
    num_frags: u64,
    percent_deletion: f32,
) -> Vec<(u32, Arc<RowIdSequence>)> {
    let rows_per_frag = num_rows / num_frags;
    let mut start = 0;
    (0..num_frags)
        .map(|i| {
            let sequence = make_sequence(
                start..(start + rows_per_frag),
                (rows_per_frag as f32 * percent_deletion) as usize,
            );
            start += rows_per_frag;
            (i as u32, Arc::new(sequence))
        })
        .collect()
}

fn row_id_shapes(rows: u64) -> Vec<(&'static str, RowIdSequence)> {
    let holes = (0..rows).filter(|id| id % 100 != 0).collect::<Vec<_>>();
    let bitmap = (0..rows).filter(|id| id % 2 == 0).collect::<Vec<_>>();
    let sparse = (0..rows).step_by(64).collect::<Vec<_>>();
    let unordered = (0..rows).rev().collect::<Vec<_>>();
    vec![
        ("range", RowIdSequence::from(0..rows)),
        ("holes", RowIdSequence::from(holes.as_slice())),
        ("bitmap", RowIdSequence::from(bitmap.as_slice())),
        ("sorted_array", RowIdSequence::from(sparse.as_slice())),
        ("array", RowIdSequence::from(unordered.as_slice())),
    ]
}

fn make_clustered_range_frag_sequences(num_rows: u64) -> Vec<FragmentRowIdIndex> {
    let rows_per_fragment = num_rows / 100;
    (0_u32..100)
        .map(|fragment_id| {
            let start = fragment_id as u64 * rows_per_fragment;
            let end = start + rows_per_fragment;
            let mut ranges = Vec::new();
            let mut row_id = start;
            while row_id < end {
                let present_end = (row_id + 250).min(end);
                ranges.push(row_id..present_end);
                row_id = present_end.saturating_add(250);
            }
            let wire_sequence = pb::RowIdSequence {
                segments: ranges
                    .into_iter()
                    .map(|range| pb::U64Segment::from(U64Segment::Range(range)))
                    .collect(),
            };
            // Decode the wire ranges into the compact form used after PR #9311.
            let sequence = read_row_ids(&wire_sequence.encode_to_vec()).unwrap();
            FragmentRowIdIndex {
                fragment_id,
                row_id_sequence: Arc::new(sequence),
                deletion_vector: Arc::new(DeletionVector::default()),
            }
        })
        .collect()
}

// For range of values
// https://bheisler.github.io/criterion.rs/book/user_guide/benchmarking_with_inputs.html

fn num_rows() -> u64 {
    std::env::var("BENCH_NUM_ROWS")
        .map(|s| s.parse().unwrap())
        .unwrap_or(1_000_000)
}

struct SizeStats {
    structure: String,
    percent_deletions: f32,
    size: u64,
}

struct SizeStatsFile {
    file: Option<std::fs::File>,
}

impl SizeStatsFile {
    fn new() -> Self {
        if let Ok(path) = std::env::var("BENCH_SIZE_STATS_FILE") {
            let mut file = std::fs::File::create(path).unwrap();
            // Header row
            writeln!(file, "structure,percent_deletions,size").unwrap();
            Self { file: Some(file) }
        } else {
            Self { file: None }
        }
    }

    fn write_row(&mut self, stats: SizeStats) {
        if let Some(file) = &mut self.file {
            writeln!(
                file,
                "\"{}\",{},{}",
                stats.structure, stats.percent_deletions, stats.size
            )
            .unwrap();
        }
    }
}

fn bench_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("row_id_index_creation");
    let mut stats_file = SizeStatsFile::new();

    for percent_deletions in [0.0, 0.25, 0.5] {
        let sequences = make_frag_sequences(num_rows(), 100, percent_deletions);

        let fragment_indices: Vec<FragmentRowIdIndex> = sequences
            .iter()
            .map(|(frag_id, sequence)| FragmentRowIdIndex {
                fragment_id: *frag_id,
                row_id_sequence: sequence.clone(),
                deletion_vector: Arc::new(DeletionVector::default()),
            })
            .collect();

        group.bench_with_input(
            BenchmarkId::new("BuildIndex", percent_deletions),
            &percent_deletions,
            |b, _| {
                b.iter(|| {
                    let _index = RowIdIndex::new(&fragment_indices).unwrap();
                });
            },
        );

        // Measure size of index
        {
            let mut size = 0;
            for (_frag_id, sequence) in &sequences {
                size += write_row_ids(sequence).len() as u64;
            }
            let stats = SizeStats {
                structure: "RowIdIndex".to_string(),
                percent_deletions,
                size,
            };
            stats_file.write_row(stats);
        }

        // TODO: we should compare tombstoned vs compacted. We don't mind the
        // regression in the tombstoned case, but we want to see the improvement
        // in the compacted case.

        // TODO: collect size of sequences when serialized

        // TODO: also show building a BTreeMap and HashMap

        let flat_data = sequences
            .iter()
            .map(|(frag_id, sequence)| {
                let row_ids = sequence.iter().collect::<Vec<_>>();
                let row_addresses = (0..sequence.len())
                    .map(|i| RowAddress::new_from_parts(*frag_id, i as u32))
                    .map(u64::from)
                    .collect::<Vec<_>>();
                (row_ids, row_addresses)
            })
            .collect::<Vec<_>>();

        // Size of flat data is just 16 bytes per row
        let size = flat_data
            .iter()
            .map(|(ids, _addresses)| ids.len() * 16)
            .sum::<usize>() as u64;
        let stats = SizeStats {
            structure: "FlatData".to_string(),
            percent_deletions,
            size,
        };
        stats_file.write_row(stats);

        group.bench_with_input(
            BenchmarkId::new("BuildHashMap", percent_deletions),
            &percent_deletions,
            |b, _| {
                b.iter(|| {
                    let mut index = HashMap::new();
                    index.extend(flat_data.iter().flat_map(|(ids, addresses)| {
                        ids.iter().copied().zip(addresses.iter().copied())
                    }));
                });
            },
        );
    }

    // This case measures `decompose_segment_with_deletions`, the per-row path
    // `RowIdIndex::new` takes when a fragment's deletions live in its
    // `DeletionVector` rather than in its row id sequence. Two library
    // thresholds must stay on this side for that to hold:
    //
    // - The build chooses the merged representation only while it would read at
    //   most `MERGE_ROWS_BUDGET` (1 << 20) rows. Above that it builds a probe
    //   index and never calls the function under test.
    // - `DeletionVector::from_iter` switches from `Set` to `Bitmap` at
    //   `BITMAP_THRESDHOLD` (5,000) deletions. Their lookups cost differently,
    //   so a case that crosses the threshold measures a different workload.
    //
    // The fixture is built inside the benchmark closure, not before it: only
    // then does `criterion` apply its case filter, so a run that selects another
    // case never pays for this setup and never trips these limits. Building it
    // eagerly here would make e.g. the published 10-million-row
    // `row_id_index_batch` command fail on an assertion for a case it did not
    // select.
    group.bench_function("BuildIndexWithDeletionVector", |b| {
        let rows_per_fragment = num_rows() / 100;
        let deletions_per_fragment = rows_per_fragment.div_ceil(4);
        assert!(
            num_rows() <= 1 << 20,
            "BuildIndexWithDeletionVector measures the merged deletion path, \
             which the build only chooses while it reads at most {} rows; lower \
             BENCH_NUM_ROWS from {} to stay within that budget",
            1 << 20,
            num_rows()
        );
        assert!(
            deletions_per_fragment < 5_000,
            "BuildIndexWithDeletionVector expects a Set-backed DeletionVector, \
             but {} deletions per fragment reach the {} entry bitmap threshold; \
             lower BENCH_NUM_ROWS",
            deletions_per_fragment,
            5_000
        );
        let sequences = make_frag_sequences(num_rows(), 100, 0.0);
        let with_deletion_vector = sequences
            .iter()
            .map(|(fragment_id, sequence)| {
                let deletion_vector = DeletionVector::from_iter(
                    (0..rows_per_fragment)
                        .step_by(4)
                        .map(|offset| offset as u32),
                );
                assert!(
                    matches!(deletion_vector, DeletionVector::Set(_)),
                    "expected a Set-backed DeletionVector, got {deletion_vector:?}"
                );
                FragmentRowIdIndex {
                    fragment_id: *fragment_id,
                    row_id_sequence: sequence.clone(),
                    deletion_vector: Arc::new(deletion_vector),
                }
            })
            .collect::<Vec<_>>();
        b.iter(|| std::hint::black_box(RowIdIndex::new(&with_deletion_vector).unwrap()));
    });

    let clustered_indices = make_clustered_range_frag_sequences(num_rows());
    group.bench_function("BuildIndexClusteredRanges", |b| {
        b.iter(|| std::hint::black_box(RowIdIndex::new(&clustered_indices).unwrap()));
    });

    group.finish();
}

fn bench_get_single(c: &mut Criterion) {
    let mut group = c.benchmark_group("row_id_index_get_single");

    for percent_deletions in [0.0, 0.02, 0.25, 0.5, 0.8] {
        let sequences = make_frag_sequences(num_rows(), 100, percent_deletions);

        let fragment_indices: Vec<FragmentRowIdIndex> = sequences
            .iter()
            .map(|(frag_id, sequence)| FragmentRowIdIndex {
                fragment_id: *frag_id,
                row_id_sequence: sequence.clone(),
                deletion_vector: Arc::new(DeletionVector::default()),
            })
            .collect();

        let index = RowIdIndex::new(&fragment_indices).unwrap();

        let mut i = 0;
        let total_rows: u64 = num_rows();
        let mut next_id = || {
            let id = i;
            i += 241861;
            i %= total_rows;
            id
        };

        group.bench_with_input(
            BenchmarkId::new("GetIndex", percent_deletions),
            &percent_deletions,
            |b, _| {
                b.iter(|| {
                    let _ = index.get(next_id());
                });
            },
        );

        let flat_data = sequences
            .iter()
            .map(|(frag_id, sequence)| {
                let row_ids = sequence.iter().collect::<Vec<_>>();
                let row_addresses = (0..sequence.len())
                    .map(|i| RowAddress::new_from_parts(*frag_id, i as u32))
                    .map(u64::from)
                    .collect::<Vec<_>>();
                (row_ids, row_addresses)
            })
            .collect::<Vec<_>>();

        let index =
            {
                let mut index = HashMap::new();
                index.extend(flat_data.iter().flat_map(|(ids, addresses)| {
                    ids.iter().copied().zip(addresses.iter().copied())
                }));
                index
            };

        group.bench_with_input(
            BenchmarkId::new("GetHashMap", percent_deletions),
            &percent_deletions,
            |b, _| {
                b.iter(|| {
                    for i in 0..num_rows() {
                        let _ = index.get(&i);
                    }
                });
            },
        );
    }

    group.finish();
}

fn bench_apply_row_id(c: &mut Criterion) {
    let mut group = c.benchmark_group("apply_row_id");

    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::UInt64,
            false,
        )])),
        vec![Arc::new(UInt64Array::from(
            (0..num_rows()).collect::<Vec<_>>(),
        ))],
    )
    .unwrap();

    let config = RowIdAndDeletesConfig {
        params: ReadBatchParams::default(),
        with_row_id: true,
        with_row_addr: false,
        with_row_last_updated_at_version: false,
        with_row_created_at_version: false,
        deletion_vector: None,
        row_id_sequence: None,
        last_updated_at_sequence: None,
        created_at_sequence: None,
        make_deletions_null: false,
        total_num_rows: num_rows() as u32,
    };

    let stable_config = RowIdAndDeletesConfig {
        params: ReadBatchParams::default(),
        with_row_id: true,
        with_row_addr: false,
        with_row_last_updated_at_version: false,
        with_row_created_at_version: false,
        deletion_vector: None,
        row_id_sequence: Some(Arc::new(RowIdSequence::from(0..num_rows()))),
        last_updated_at_sequence: None,
        created_at_sequence: None,
        make_deletions_null: false,
        total_num_rows: num_rows() as u32,
    };

    // The address arm returns row addresses as row ids, so its only failure
    // mode is an internal error; surface it instead of benchmarking a no-op.
    group.bench_function("ApplyRowId", |b| {
        let batch = batch.clone();
        b.iter(|| {
            apply_row_id_and_deletes(batch.clone(), 0, 0, &config).unwrap();
        });
    });

    // The stable arm decodes ids from `row_id_sequence`. Check the result once
    // outside the timed loop: a wrong or empty column would otherwise still
    // "benchmark" successfully.
    group.bench_function("ApplyStableRowId", |b| {
        let batch = batch.clone();
        let expected: Vec<u64> = (0..num_rows()).collect();
        let materialized = apply_row_id_and_deletes(batch.clone(), 0, 0, &stable_config).unwrap();
        let row_ids = materialized
            .column_by_name("_rowid")
            .expect("stable arm materializes _rowid")
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("_rowid is a u64 column");
        assert_eq!(row_ids.len(), expected.len(), "_rowid column row count");
        assert!(
            row_ids
                .values()
                .iter()
                .copied()
                .eq(expected.iter().copied()),
            "_rowid column must reproduce the sequence"
        );
        b.iter(|| {
            apply_row_id_and_deletes(batch.clone(), 0, 0, &stable_config).unwrap();
        });
    });

    group.finish();
}

fn bench_get_many(c: &mut Criterion) {
    let rows = num_rows() as usize;
    let fragments = std::env::var("BENCH_GET_MANY_FRAGMENTS")
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(100)
        .clamp(1, rows);
    // Split the row ids into `fragments` nonempty ranges. Computing a fixed
    // `rows.div_ceil(fragments)` stride instead leaves a reversed, empty range
    // near the end whenever `fragments` does not divide `rows`, which silently
    // registers empty fragments in the index.
    let base = rows / fragments;
    let remainder = rows % fragments;
    let mut start = 0usize;
    let mut spans: Vec<(u32, usize, usize)> = Vec::with_capacity(fragments);
    let fragments: Vec<_> = (0..fragments)
        .map(|fragment_id| {
            let len = base + usize::from(fragment_id < remainder);
            let end = start + len;
            let sequence = RowIdSequence::from(start as u64..end as u64);
            spans.push((fragment_id as u32, start, len));
            start = end;
            FragmentRowIdIndex {
                fragment_id: fragment_id as u32,
                row_id_sequence: Arc::new(sequence),
                deletion_vector: Arc::new(DeletionVector::default()),
            }
        })
        .collect();
    assert_eq!(start, rows, "fragment ranges must cover every row");
    assert!(
        spans.iter().all(|(_, _, len)| *len > 0),
        "every fragment must hold at least one row"
    );
    let index = RowIdIndex::new(&fragments).unwrap();

    let default_sizes = [1_usize, 1_000, 10_000, 100_000, 1_000_000];
    let sizes = std::env::var("BENCH_GET_MANY_SIZES")
        .map(|value| {
            value
                .split(',')
                .map(|size| {
                    size.trim()
                        .parse::<usize>()
                        .expect("BENCH_GET_MANY_SIZES must be a comma-separated list of sizes")
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|_| default_sizes.to_vec());

    let mut group = c.benchmark_group("row_id_index_get_many");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_secs(1));
    group.measurement_time(std::time::Duration::from_secs(3));
    for count in sizes {
        if count == 0 || count > rows {
            continue;
        }
        for pattern in ["sequential", "random", "clustered"] {
            let mut rng = SmallRng::seed_from_u64(42);
            let batches: Vec<Vec<u64>> = (0..4)
                .map(|batch| {
                    let base = if count == rows {
                        0
                    } else {
                        (batch * count) % (rows - count)
                    };
                    match pattern {
                        "sequential" => (0..count).map(|offset| (base + offset) as u64).collect(),
                        "random" => (0..count)
                            .map(|_| rng.random_range(0..rows) as u64)
                            .collect(),
                        "clustered" => {
                            let clusters = 64.min(count);
                            let cluster_len = count.div_ceil(clusters);
                            let start_span = rows.saturating_sub(cluster_len).max(1);
                            let mut keys = Vec::with_capacity(count);
                            for _ in 0..clusters {
                                let start = rng.random_range(0..start_span);
                                let len = cluster_len.min(count - keys.len());
                                keys.extend((start..start + len).map(|id| id as u64));
                                if keys.len() == count {
                                    break;
                                }
                            }
                            keys
                        }
                        _ => unreachable!(),
                    }
                })
                .collect();
            let resolve_per_key = |keys: &[u64]| {
                let mut addresses = Vec::with_capacity(keys.len());
                for &key in keys {
                    addresses.push(u64::from(index.get(key).unwrap().unwrap()));
                }
                UInt64Array::from(addresses)
            };
            for keys in &batches {
                let resolved = index.get_many(keys).unwrap();
                let per_key = resolve_per_key(keys);
                for (i, (key, address)) in keys.iter().zip(&resolved).enumerate() {
                    // Ranges are uneven when `fragments` does not divide `rows`,
                    // so locate the owning fragment instead of dividing by a
                    // single stride.
                    let physical = *key as usize;
                    let (fragment_id, start, _) = spans
                        .iter()
                        .copied()
                        .find(|(_, start, len)| physical >= *start && physical < start + len)
                        .expect("key is inside exactly one fragment range");
                    let offset = physical - start;
                    assert_eq!(
                        *address,
                        Some(RowAddress::new_from_parts(fragment_id, offset as u32))
                    );
                    assert_eq!(per_key.value(i), u64::from(address.unwrap()));
                }
            }
            group.throughput(criterion::Throughput::Elements(count as u64));
            group.bench_with_input(BenchmarkId::new(pattern, count), &batches, |b, batches| {
                let mut next = 0;
                b.iter(|| {
                    let result = index
                        .get_many(std::hint::black_box(&batches[next]))
                        .unwrap();
                    next = (next + 1) % batches.len();
                    std::hint::black_box(result)
                });
            });
            // AddRowAddrExec resolves non-null keys individually and wraps the
            // collected physical addresses in an Arrow array.
            group.bench_with_input(
                BenchmarkId::new(format!("{pattern}/per_key"), count),
                &batches,
                |b, batches| {
                    let mut next = 0;
                    b.iter(|| {
                        let result = resolve_per_key(std::hint::black_box(&batches[next]));
                        next = (next + 1) % batches.len();
                        std::hint::black_box(result)
                    });
                },
            );
        }
    }
    group.finish();
}

/// `get_many` over one fragment whose row ids encode as a bitmap.
fn bench_get_many_merged_bitmap(c: &mut Criterion) {
    // Above 2^20 non-range row ids the index probes instead of merging.
    let span = num_rows().min(1 << 20);
    let kept: Vec<u64> = (0..span).filter(|id| !id.is_multiple_of(4)).collect();
    let sequence = RowIdSequence::from(kept.as_slice());
    assert!(matches!(
        sequence.segments(),
        [U64Segment::RangeWithBitmap { .. }]
    ));
    let index = RowIdIndex::new(&[FragmentRowIdIndex {
        fragment_id: 0,
        row_id_sequence: Arc::new(sequence),
        deletion_vector: Arc::new(DeletionVector::default()),
    }])
    .unwrap();

    let mut group = c.benchmark_group("row_id_index_get_many_merged_bitmap");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_secs(1));
    group.measurement_time(std::time::Duration::from_secs(3));
    for count in [1_000_usize, 10_000, 100_000, 1_000_000] {
        if count > kept.len() {
            continue;
        }
        for pattern in ["sequential", "random"] {
            let mut rng = SmallRng::seed_from_u64(42);
            let batches: Vec<Vec<u64>> = (0..4)
                .map(|batch| match pattern {
                    "sequential" => {
                        let base = (batch * count) % (kept.len() - count + 1);
                        kept[base..base + count].to_vec()
                    }
                    "random" => (0..count).map(|_| rng.random_range(0..span)).collect(),
                    _ => unreachable!(),
                })
                .collect();
            let expected: Vec<_> = batches[0]
                .iter()
                .map(|id| index.get(*id).unwrap())
                .collect();
            assert_eq!(index.get_many(&batches[0]).unwrap(), expected);
            group.throughput(criterion::Throughput::Elements(count as u64));
            group.bench_with_input(BenchmarkId::new(pattern, count), &batches, |b, batches| {
                let mut next = 0;
                b.iter(|| {
                    let result = index
                        .get_many(std::hint::black_box(&batches[next]))
                        .unwrap();
                    next = (next + 1) % batches.len();
                    std::hint::black_box(result)
                });
            });
        }
    }
    group.finish();
}

fn bench_row_id_serde(c: &mut Criterion) {
    let shapes = row_id_shapes(num_rows());

    let mut group = c.benchmark_group("row_id_serde");
    for (name, sequence) in &shapes {
        let bytes = write_row_ids(sequence);
        group.throughput(criterion::Throughput::Elements(sequence.len()));
        group.bench_with_input(BenchmarkId::new("write", name), sequence, |b, sequence| {
            b.iter(|| std::hint::black_box(write_row_ids(sequence)));
        });
        group.bench_with_input(BenchmarkId::new("read", name), &bytes, |b, bytes| {
            b.iter(|| std::hint::black_box(read_row_ids(bytes).unwrap()));
        });
    }
    group.finish();
}

fn rechunk_inputs(rows: u64) -> Vec<(&'static str, RowIdSequence)> {
    let mut holes = RowIdSequence::from(0..rows);
    // Sparse deletions keep the sequence a range with a hole array.
    holes.delete((0..rows).step_by(100).collect::<Vec<_>>());

    let mut bitmap = RowIdSequence::from(0..rows);
    // Dense deletions push the encoding to a range plus bitmap.
    bitmap.delete((0..rows).step_by(2).collect::<Vec<_>>());

    let shuffled = {
        let mut ids = (0..rows).collect::<Vec<_>>();
        ids.reverse();
        RowIdSequence::from(ids.as_slice())
    };

    // Compaction rechunks whatever encoding the deleted fragments left behind,
    // so each case must really produce the shape its name claims. Fail loudly
    // if the segment cost model changes and picks another encoding.
    let shapes = vec![
        ("range", RowIdSequence::from(0..rows)),
        ("holes", holes),
        ("bitmap", bitmap),
        ("array", shuffled),
    ];
    for (name, sequence) in &shapes {
        let expected = match *name {
            "range" => matches!(sequence.segments(), [U64Segment::Range(_)]),
            "holes" => matches!(sequence.segments(), [U64Segment::RangeWithHoles { .. }]),
            "bitmap" => matches!(sequence.segments(), [U64Segment::RangeWithBitmap { .. }]),
            "array" => matches!(sequence.segments(), [U64Segment::Array(_)]),
            other => unreachable!("unknown rechunk shape {other}"),
        };
        assert!(
            expected,
            "rechunk shape {name} did not produce the expected encoding: {:?}",
            sequence.segments()
        );
    }
    shapes
}

fn bench_rechunk_sequences(c: &mut Criterion) {
    let rows = num_rows();

    let mut group = c.benchmark_group("row_id_rechunk");
    for (shape, sequence) in &rechunk_inputs(rows) {
        for chunk_size in [4_096_u64, 65_536_u64] {
            let chunk_sizes = (0..sequence.len())
                .step_by(chunk_size as usize)
                .map(|start| (sequence.len() - start).min(chunk_size))
                .collect::<Vec<_>>();
            group.bench_with_input(
                BenchmarkId::new(format!("{shape}/one_to_many"), chunk_size),
                &chunk_sizes,
                |b, chunk_sizes| {
                    b.iter(|| {
                        std::hint::black_box(
                            rechunk_sequences([sequence.clone()], chunk_sizes.clone(), false)
                                .unwrap(),
                        )
                    });
                },
            );
        }
    }

    // Reverse direction: many input sequences feeding one output chunk.
    let input_chunk = 4_096_u64;
    let sequences = (0..rows)
        .step_by(input_chunk as usize)
        .map(|start| RowIdSequence::from(start..(start + input_chunk).min(rows)))
        .collect::<Vec<_>>();
    group.bench_function(BenchmarkId::new("many_to_one", input_chunk), |b| {
        b.iter(|| {
            std::hint::black_box(rechunk_sequences(sequences.clone(), [rows], false).unwrap())
        });
    });
    group.finish();
    split::bench_rechunk_split(c);
}

/// A fragment count large enough for the probe gate, small enough to build in
/// seconds. `BENCH_SHOT_FRAGMENTS=19960` reproduces the real table.
fn shot_fragments() -> usize {
    std::env::var("BENCH_SHOT_FRAGMENTS")
        .map(|s| s.parse().unwrap())
        .unwrap_or(2000)
}

/// Rows per fragment of the shot table (17.4B rows over 19,960 fragments).
const SHOT_ROWS_PER_FRAGMENT: u64 = 870_000;

/// Mixes a position into a pseudo-random byte cheaply enough to fill gigabits.
fn hash_byte(position: u64, seed: u64) -> u8 {
    (position ^ seed)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(23)
        .wrapping_mul(0xD1B5_4A32_D192_ED03)
        .to_le_bytes()[7]
}

/// `start..end` as a bitmap segment keeping about `density_pct` of its slots.
fn bitmap_segment(start: u64, end: u64, density_pct: u8, seed: u64) -> pb::U64Segment {
    let len = (end - start) as usize;
    let mut data = vec![0u8; len.div_ceil(8)];
    for (byte_index, byte) in data.iter_mut().enumerate() {
        let mut bits = 0u8;
        for bit in 0..8 {
            if hash_byte((byte_index * 8 + bit) as u64, seed) % 100 < density_pct {
                bits |= 1 << bit;
            }
        }
        *byte = bits;
    }
    if !len.is_multiple_of(8) {
        data[len / 8] &= (1u8 << (len % 8)) - 1;
    }
    pb::U64Segment {
        segment: Some(pb::u64_segment::Segment::RangeWithBitmap(
            pb::u64_segment::RangeWithBitmap {
                start,
                end,
                bitmap: data,
            },
        )),
    }
}

/// `start..end` minus about `holes_pct` percent of its slots, as sorted holes.
fn holes_segment(start: u64, end: u64, holes_pct: u8, seed: u64) -> pb::U64Segment {
    let holes: Vec<u32> = (0..(end - start))
        .filter(|offset| hash_byte(*offset, seed) % 100 < holes_pct)
        .map(|offset| offset as u32)
        .collect();
    let offsets = holes.iter().flat_map(|hole| hole.to_le_bytes()).collect();
    pb::U64Segment {
        segment: Some(pb::u64_segment::Segment::RangeWithHoles(
            pb::u64_segment::RangeWithHoles {
                start,
                end,
                holes: Some(pb::EncodedU64Array {
                    array: Some(pb::encoded_u64_array::Array::U32Array(
                        pb::encoded_u64_array::U32Array {
                            base: start,
                            offsets,
                        },
                    )),
                }),
            },
        )),
    }
}

fn range_segment(start: u64, end: u64) -> pb::U64Segment {
    pb::U64Segment {
        segment: Some(pb::u64_segment::Segment::Range(pb::u64_segment::Range {
            start,
            end,
        })),
    }
}

/// A live row id from `segment`, or `None` when the sampled slot is a hole.
fn sample_segment(segment: &pb::U64Segment, rng: &mut SmallRng) -> Option<u64> {
    use pb::u64_segment::Segment::*;
    match segment.segment.as_ref().unwrap() {
        Range(range) => Some(rng.random_range(range.start..range.end)),
        RangeWithBitmap(bitmap) => {
            let offset = rng.random_range(0..(bitmap.end - bitmap.start)) as usize;
            (bitmap.bitmap[offset / 8] & (1 << (offset % 8)) != 0)
                .then_some(bitmap.start + offset as u64)
        }
        RangeWithHoles(holes) => {
            let offset = rng.random_range(0..(holes.end - holes.start)) as u32;
            let Some(pb::encoded_u64_array::Array::U32Array(array)) =
                holes.holes.as_ref().unwrap().array.as_ref()
            else {
                unreachable!()
            };
            let is_hole = array
                .offsets
                .as_chunks::<4>()
                .0
                .iter()
                .any(|hole| u32::from_le_bytes(*hole) == offset);
            (!is_hole).then_some(holes.start + offset as u64)
        }
        _ => unreachable!(),
    }
}

/// Fragments shaped like the shot table after deletes and compaction: about
/// half keep one `Range`; the rest were compacted in groups of 16, and each
/// output fragment holds two dense (82%) slices taken from different source
/// fragments, so spans interleave and one id sits under up to 16 fragments.
/// One compacted slice in three carries only 1% holes instead of a bitmap.
/// Returns the fragments and a pool of live row ids to query.
fn shot_table_like(
    num_fragments: usize,
    rows_per_fragment: u64,
    seed: u64,
) -> (Vec<FragmentRowIdIndex>, Vec<u64>) {
    const GROUP: usize = 16;
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut sequences: Vec<Vec<pb::U64Segment>> = Vec::with_capacity(num_fragments);
    for group_start in (0..num_fragments).step_by(GROUP) {
        let group_end = (group_start + GROUP).min(num_fragments);
        let is_compacted = rng.random_range(0..100) < 44;
        if !is_compacted || group_end - group_start < 2 {
            for fragment in group_start..group_end {
                let start = fragment as u64 * rows_per_fragment;
                sequences.push(vec![range_segment(start, start + rows_per_fragment)]);
            }
            continue;
        }
        let half = rows_per_fragment / 2;
        let mut slices: Vec<(u64, u64)> = (group_start..group_end)
            .flat_map(|fragment| {
                let start = fragment as u64 * rows_per_fragment;
                [
                    (start, start + half),
                    (start + half, start + rows_per_fragment),
                ]
            })
            .collect();
        slices.shuffle(&mut rng);
        for pair in slices.as_chunks::<2>().0 {
            let mut pair = *pair;
            pair.sort_unstable();
            let segments = pair
                .iter()
                .map(|(start, end)| {
                    let seed = rng.random();
                    if rng.random_range(0..3) == 0 {
                        holes_segment(*start, *end, 1, seed)
                    } else {
                        bitmap_segment(*start, *end, 82, seed)
                    }
                })
                .collect();
            sequences.push(segments);
        }
    }

    let mut pool = Vec::with_capacity(100_000);
    while pool.len() < 100_000 {
        let segments = &sequences[rng.random_range(0..sequences.len())];
        let segment = &segments[rng.random_range(0..segments.len())];
        if let Some(id) = sample_segment(segment, &mut rng) {
            pool.push(id);
        }
    }

    let fragments = sequences
        .into_iter()
        .enumerate()
        .map(|(fragment_id, segments)| {
            let bytes = pb::RowIdSequence { segments }.encode_to_vec();
            FragmentRowIdIndex {
                fragment_id: fragment_id as u32,
                row_id_sequence: Arc::new(read_row_ids(&bytes).unwrap()),
                deletion_vector: Arc::new(DeletionVector::default()),
            }
        })
        .collect();
    (fragments, pool)
}

fn bench_shot_table(c: &mut Criterion) {
    let mut group = c.benchmark_group("row_id_index_shot_table");
    group.sample_size(10);
    let (fragments, pool) = shot_table_like(shot_fragments(), SHOT_ROWS_PER_FRAGMENT, 7);

    group.bench_function("build", |b| {
        b.iter(|| RowIdIndex::new(&fragments).unwrap());
    });

    let index = RowIdIndex::new(&fragments).unwrap();
    for n in [1usize, 1000, 100_000] {
        let ids = &pool[..n];
        group.throughput(criterion::Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("get_many", n), &ids, |b, ids| {
            b.iter(|| {
                let out = index.get_many(ids).unwrap();
                assert!(out.iter().all(Option::is_some));
            });
        });
    }
    group.throughput(criterion::Throughput::Elements(1));
    let mut next = 0usize;
    group.bench_function("get", |b| {
        b.iter(|| {
            next = (next + 1) % pool.len();
            assert!(index.get(pool[next]).unwrap().is_some());
        });
    });
    group.finish();
}

/// Construction and warm batch lookup with independent physical addresses.
/// Set BENCH_NUM_ROWS, BENCH_BATCH_FRAGMENTS, BENCH_BATCH_STRIDE and
/// BENCH_BATCH_LAYOUT (shuffled, disjoint or sorted) to exercise dense, packed
/// and full-width keys with overlapping arrays or sparse probe trees.
fn bench_batch_lookup(c: &mut Criterion) {
    let sparse = std::env::var_os("BENCH_SPARSE_LOOKUP").is_some();
    let rows = num_rows() as usize;
    let fragment_count = std::env::var("BENCH_BATCH_FRAGMENTS")
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(10);
    let layout = std::env::var("BENCH_BATCH_LAYOUT").unwrap_or_else(|_| "shuffled".into());
    let stride = std::env::var("BENCH_BATCH_STRIDE")
        .map(|s| s.parse::<u64>().unwrap())
        .unwrap_or(2);
    assert!(matches!(
        layout.as_str(),
        "shuffled" | "disjoint" | "sorted"
    ));
    assert!(fragment_count > 0 && fragment_count <= rows);
    assert!(stride > 0);
    let mut ids: Vec<u64> = (0..rows as u64)
        .map(|id| id.checked_mul(stride).unwrap())
        .collect();
    if layout == "shuffled" {
        ids.shuffle(&mut SmallRng::seed_from_u64(42));
    }
    let per_fragment = rows.div_ceil(fragment_count);
    let fragments: Vec<_> = ids
        .chunks(per_fragment)
        .enumerate()
        .map(|(fragment_id, chunk)| {
            let segment = if layout == "sorted" {
                U64Segment::SortedArray(chunk.to_vec().into())
            } else {
                // Reverse disjoint chunks to keep the Array lookup while
                // leaving fragment ranges disjoint.
                U64Segment::Array(if layout == "disjoint" {
                    chunk.iter().copied().rev().collect::<Vec<_>>().into()
                } else {
                    chunk.to_vec().into()
                })
            };
            FragmentRowIdIndex {
                fragment_id: fragment_id as u32,
                row_id_sequence: Arc::new(
                    read_row_ids(
                        &pb::RowIdSequence {
                            segments: vec![segment.into()],
                        }
                        .encode_to_vec(),
                    )
                    .unwrap(),
                ),
                deletion_vector: Arc::new(DeletionVector::default()),
            }
        })
        .collect();
    let index = RowIdIndex::new(&fragments).unwrap();
    let mut rng = SmallRng::seed_from_u64(7);
    let mut group = c.benchmark_group(format!(
        "row_id_index_batch/{layout}/f{fragment_count}/stride{stride}"
    ));
    group.sample_size(20);
    group.warm_up_time(std::time::Duration::from_secs(1));
    group.measurement_time(std::time::Duration::from_secs(3));
    group.bench_function("build", |b| {
        b.iter(|| std::hint::black_box(RowIdIndex::new(&fragments).unwrap()));
    });
    let counts: &[usize] = if sparse {
        &[1, 4, 16, 32]
    } else {
        &[1, 31, 32, 33, 1000]
    };
    for &count in counts {
        let batches: Vec<_> = (0..16)
            .map(|_| {
                let mut keys = Vec::with_capacity(count);
                let mut expected = Vec::with_capacity(count);
                for _ in 0..count {
                    let physical = rng.random_range(0..rows);
                    keys.push(ids[physical]);
                    let fragment = physical / per_fragment;
                    let offset = if layout == "disjoint" {
                        (rows - fragment * per_fragment).min(per_fragment)
                            - 1
                            - physical % per_fragment
                    } else {
                        physical % per_fragment
                    };
                    expected.push(Some(RowAddress::new_from_parts(
                        fragment as u32,
                        offset as u32,
                    )));
                }
                assert_eq!(index.get_many(&keys).unwrap(), expected);
                if sparse {
                    assert_eq!(resolve_direct(&fragments, &keys), expected);
                }
                keys
            })
            .collect();
        group.throughput(criterion::Throughput::Elements(count as u64));
        if sparse {
            group.bench_with_input(BenchmarkId::new("direct", count), &batches, |b, batches| {
                let mut next = 0;
                b.iter(|| {
                    let result = resolve_direct(&fragments, &batches[next]);
                    next = (next + 1) % batches.len();
                    std::hint::black_box(result)
                });
            });
            group.bench_with_input(
                BenchmarkId::new("build_and_get", count),
                &batches,
                |b, batches| {
                    let mut next = 0;
                    b.iter(|| {
                        let result = RowIdIndex::new(&fragments)
                            .unwrap()
                            .get_many(&batches[next])
                            .unwrap();
                        next = (next + 1) % batches.len();
                        std::hint::black_box(result)
                    });
                },
            );
        }
        group.bench_with_input(
            BenchmarkId::from_parameter(count),
            &batches,
            |b, batches| {
                let mut next = 0;
                b.iter(|| {
                    let result = index
                        .get_many(std::hint::black_box(&batches[next]))
                        .unwrap();
                    next = (next + 1) % batches.len();
                    std::hint::black_box(result)
                });
            },
        );
    }
    group.finish();
}

fn resolve_direct(fragments: &[FragmentRowIdIndex], ids: &[u64]) -> Vec<Option<RowAddress>> {
    let mut output = vec![None; ids.len()];
    for fragment in fragments {
        for (slot, address) in output.iter_mut().zip(fragment.get_many(ids).unwrap()) {
            if address.is_some() {
                assert!(slot.is_none(), "duplicate live row ID");
                *slot = address;
            }
        }
    }
    output
}

fn bench_row_addr_tree_map(c: &mut Criterion) {
    let mut group = c.benchmark_group("row_id_tree_map");
    group.sample_size(10);
    for (name, sequence) in &row_id_shapes(num_rows()) {
        group.throughput(criterion::Throughput::Elements(sequence.len()));
        group.bench_with_input(*name, sequence, |b, sequence| {
            b.iter(|| std::hint::black_box(RowAddrTreeMap::from(sequence)));
        });
    }
    group.finish();
}

fn bench_row_id_select(c: &mut Criterion) {
    let shapes = row_id_shapes(num_rows());

    let mut group = c.benchmark_group("row_id_select");
    group.sample_size(10);
    for (name, sequence) in &shapes {
        // `select` takes offsets into this sequence, not row ids. Build the
        // subsets from its own length so each label selects the density it
        // advertises instead of probing past the end.
        let len = sequence.len() as usize;
        let subsets = [
            ("all", (0..len).collect::<Vec<_>>()),
            ("half", (0..len).step_by(2).collect::<Vec<_>>()),
            ("sparse", (0..len).step_by(64).collect::<Vec<_>>()),
        ];
        for (subset_name, subset) in &subsets {
            let selected = sequence.select(subset.iter().copied()).count();
            assert_eq!(selected, subset.len(), "{name}/{subset_name}");
            group.throughput(criterion::Throughput::Elements(selected as u64));
            group.bench_with_input(
                BenchmarkId::new(*name, *subset_name),
                subset,
                |b, subset| {
                    b.iter(|| {
                        std::hint::black_box(sequence.select(subset.iter().copied()).count())
                    });
                },
            );
        }
    }
    group.finish();
}

fn bench_mask_to_offset_ranges_shapes(c: &mut Criterion) {
    let shapes = row_id_shapes(num_rows());

    let mut group = c.benchmark_group("row_id_mask_shapes");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(2));
    for (name, sequence) in &shapes {
        let live = sequence.iter().collect::<Vec<_>>();
        for percent in [1_usize, 10, 50, 99] {
            let count = live.len().saturating_mul(percent) / 100;
            let ids = (0..count)
                .map(|index| live[index * live.len() / count.max(1)])
                .collect::<Vec<_>>();
            let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(ids.as_slice()));
            group.bench_with_input(BenchmarkId::new(*name, percent), &mask, |b, mask| {
                b.iter(|| std::hint::black_box(sequence.mask_to_offset_ranges(mask)));
            });
        }
    }
    group.finish();
}

fn bench_bitmap_mask_density(c: &mut Criterion) {
    let span = 1_000_000_u64;
    let live: Vec<u64> = (0..span).filter(|id| id % 17 != 0).collect();
    let sequence = RowIdSequence::from(live.as_slice());
    assert!(matches!(
        sequence.segments(),
        [lance_table::rowids::segment::U64Segment::RangeWithBitmap { .. }]
    ));

    let mut group = c.benchmark_group("bitmap_mask_density");
    group.sample_size(15);
    group.warm_up_time(std::time::Duration::from_millis(250));
    group.measurement_time(std::time::Duration::from_secs(1));
    for hits in [
        1_usize,
        1_000,
        10_000,
        20_000,
        50_000,
        100_000,
        200_000,
        400_000,
        800_000,
        live.len(),
    ] {
        let ids: Vec<u64> = if hits == live.len() {
            live.clone()
        } else {
            (0..hits)
                .map(|index| live[(index + 1) * (live.len() - 1) / hits])
                .collect()
        };
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(ids.as_slice()));
        group.bench_with_input(BenchmarkId::from_parameter(hits), &mask, |b, mask| {
            b.iter(|| std::hint::black_box(sequence.mask_to_offset_ranges(mask)));
        });
    }
    group.finish();
}

fn bench_broad_dataset_wide_mask(c: &mut Criterion) {
    // Regression scenario: a dataset-wide allow-list applied to one
    // small-span fragment. The selection is far broader than the span, so
    // the call must keep the old range-based path instead of scanning ~10M
    // selected ids for a 100k-span segment.
    let frag_start = 5_000_000_u64;
    let span = 100_000_u64;
    let live: Vec<u64> = (frag_start..frag_start + span)
        .filter(|id| id % 17 != 0)
        .collect();
    let sequence = RowIdSequence::from(live.as_slice());
    assert!(matches!(
        sequence.segments(),
        [lance_table::rowids::segment::U64Segment::RangeWithBitmap { .. }]
    ));

    let mut wide: Vec<u64> = (0..10_000_000)
        .filter(|id| id % 17 != 0 && (*id < frag_start || *id >= frag_start + span))
        .collect();
    wide.extend(live.iter().copied());
    let wide_mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(wide.as_slice()));
    let local_mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(live.as_slice()));

    let mut group = c.benchmark_group("broad_mask_fragment");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(300));
    group.measurement_time(std::time::Duration::from_secs(2));
    group.bench_function("fragment-only", |b| {
        b.iter(|| std::hint::black_box(sequence.mask_to_offset_ranges(&local_mask)));
    });
    group.bench_function("dataset-wide", |b| {
        b.iter(|| std::hint::black_box(sequence.mask_to_offset_ranges(&wide_mask)));
    });
    group.finish();
}

#[cfg(target_os = "linux")]
criterion_group!(
    name = benches;
    config=Criterion::default().with_profiler(lance_testing::pprof::PProfProfiler::new(100, lance_testing::pprof::Output::Flamegraph(None)));
    targets=bench_creation, bench_get_single, bench_get_many, bench_get_many_merged_bitmap, bench_apply_row_id, bench_row_id_serde, bench_rechunk_sequences, bench_row_addr_tree_map, bench_row_id_select, bench_shot_table, bench_batch_lookup, bench_mask_to_offset_ranges_shapes, bench_bitmap_mask_density, bench_broad_dataset_wide_mask);
#[cfg(not(target_os = "linux"))]
criterion_group!(
    benches,
    bench_creation,
    bench_get_single,
    bench_get_many,
    bench_get_many_merged_bitmap,
    bench_apply_row_id,
    bench_row_id_serde,
    bench_rechunk_sequences,
    bench_row_addr_tree_map,
    bench_row_id_select,
    bench_shot_table,
    bench_batch_lookup,
    bench_mask_to_offset_ranges_shapes,
    bench_bitmap_mask_density,
    bench_broad_dataset_wide_mask
);
criterion_main!(benches);
