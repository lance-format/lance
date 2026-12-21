// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use criterion::{BatchSize, BenchmarkId, Criterion};
use lance_table::format::pb;
use lance_table::rowids::segment::U64Segment;
use lance_table::rowids::{RowIdSequence, read_row_ids, rechunk_sequences};
use prost::Message;

const SPLIT_FIXTURE_ROWS: u64 = 1_048_576;

fn masked_bitmap_fixture() -> RowIdSequence {
    let mut sequence = RowIdSequence::from(0..SPLIT_FIXTURE_ROWS);
    let masked: Vec<u32> = (0..SPLIT_FIXTURE_ROWS as u32).step_by(4).collect();
    sequence.mask(masked).unwrap();
    assert!(matches!(
        sequence.segments(),
        [U64Segment::RangeWithBitmap { range, bitmap }]
            if *range == (1..SPLIT_FIXTURE_ROWS) && bitmap.len() == (SPLIT_FIXTURE_ROWS - 1) as usize
    ));
    sequence
}

fn clustered_runs_fixture() -> RowIdSequence {
    let ranges: Vec<_> = (0..SPLIT_FIXTURE_ROWS)
        .step_by(2048)
        .map(|start| start..(start + 1536).min(SPLIT_FIXTURE_ROWS))
        .collect();
    let wire_sequence = pb::RowIdSequence {
        segments: ranges
            .into_iter()
            .map(|range| pb::U64Segment::from(U64Segment::Range(range)))
            .collect(),
    };
    let sequence = read_row_ids(&wire_sequence.encode_to_vec()).unwrap();
    assert!(matches!(sequence.segments(), [U64Segment::Ranges { .. }]));
    sequence
}

fn equal_cuts(total: u64, k: usize) -> Vec<u64> {
    let base = total / k as u64;
    let rem = total % k as u64;
    (0..k).map(|i| base + u64::from((i as u64) < rem)).collect()
}

pub fn bench_rechunk_split(c: &mut Criterion) {
    let bitmap = masked_bitmap_fixture();
    let live_rows = bitmap.len();
    let plain_range = RowIdSequence::from(0..live_rows);

    let mut holes = RowIdSequence::from(0..SPLIT_FIXTURE_ROWS);
    holes.delete((0..SPLIT_FIXTURE_ROWS).step_by(1000).collect::<Vec<_>>());
    assert!(matches!(
        holes.segments(),
        [U64Segment::RangeWithHoles { .. }]
    ));

    let runs = clustered_runs_fixture();

    let sparse_ids: Vec<u64> = (0..live_rows).step_by(64).collect();
    let sparse_array = RowIdSequence::from(sparse_ids.as_slice());
    assert!(matches!(
        sparse_array.segments(),
        [U64Segment::SortedArray(_)]
    ));

    let reverse_ids: Vec<u64> = (0..65_536_u64).rev().collect();
    let reverse_array = RowIdSequence::from(reverse_ids.as_slice());
    assert!(matches!(reverse_array.segments(), [U64Segment::Array(_)]));

    let mut group = c.benchmark_group("row_id_rechunk_split");
    for k in [1_usize, 8, 64] {
        let cuts = equal_cuts(live_rows, k);
        group.bench_with_input(BenchmarkId::new("bitmap_masked", k), &cuts, |b, cuts| {
            b.iter_batched(
                || (bitmap.clone(), cuts.clone()),
                |(seq, cuts)| std::hint::black_box(rechunk_sequences([seq], cuts, false).unwrap()),
                BatchSize::SmallInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("plain_range", k), &cuts, |b, cuts| {
            b.iter_batched(
                || (plain_range.clone(), cuts.clone()),
                |(seq, cuts)| std::hint::black_box(rechunk_sequences([seq], cuts, false).unwrap()),
                BatchSize::SmallInput,
            );
        });
    }

    let hole_cuts = equal_cuts(holes.len(), 64);
    group.bench_function("sparse_holes_64", |b| {
        b.iter_batched(
            || (holes.clone(), hole_cuts.clone()),
            |(seq, cuts)| std::hint::black_box(rechunk_sequences([seq], cuts, false).unwrap()),
            BatchSize::SmallInput,
        );
    });

    let run_cuts = equal_cuts(runs.len(), 64);
    group.bench_function("clustered_runs_64", |b| {
        b.iter_batched(
            || (runs.clone(), run_cuts.clone()),
            |(seq, cuts)| std::hint::black_box(rechunk_sequences([seq], cuts, false).unwrap()),
            BatchSize::SmallInput,
        );
    });

    let many_to_one: Vec<RowIdSequence> = (0..64_u64)
        .map(|i| {
            let start = i * (live_rows / 64);
            RowIdSequence::from(start..(start + live_rows / 64))
        })
        .collect();
    group.bench_function("many_to_one_64", |b| {
        b.iter_batched(
            || many_to_one.clone(),
            |seqs| std::hint::black_box(rechunk_sequences(seqs, [live_rows], false).unwrap()),
            BatchSize::SmallInput,
        );
    });

    let sparse_cuts = equal_cuts(sparse_array.len(), 64);
    group.bench_function("sparse_array_64", |b| {
        b.iter_batched(
            || (sparse_array.clone(), sparse_cuts.clone()),
            |(seq, cuts)| std::hint::black_box(rechunk_sequences([seq], cuts, false).unwrap()),
            BatchSize::SmallInput,
        );
    });

    let reverse_cuts = equal_cuts(reverse_array.len(), 64);
    group.bench_function("reverse_array_64", |b| {
        b.iter_batched(
            || (reverse_array.clone(), reverse_cuts.clone()),
            |(seq, cuts)| std::hint::black_box(rechunk_sequences([seq], cuts, false).unwrap()),
            BatchSize::SmallInput,
        );
    });

    group.finish();
}
