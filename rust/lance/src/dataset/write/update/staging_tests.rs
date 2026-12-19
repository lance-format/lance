// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{Int32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use futures::TryStreamExt;
use lance_core::datatypes::BlobHandling;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION};
use lance_file::version::LanceFileVersion;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_io::object_store::ObjectStoreParams;
use lance_io::utils::tracking_store::{IOTracker, IoRequestRecord};
use lance_table::format::{
    BasePath, DeletionFileType, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    RowDatasetVersionMeta, RowDatasetVersionRun, RowDatasetVersionSequence, RowIdMeta,
};
use lance_table::rowids::segment::U64Segment;
use lance_table::rowids::{RowIdSequence, read_row_ids, write_row_ids};
use rstest::rstest;

use super::*;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::rowids::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, RowLineage, RowVersionKind,
    SPILL_ROW_LINEAGE_CONFIG_KEY, load_row_id_sequence, load_row_version_sequence,
    place_row_lineage,
};
use crate::dataset::transaction::{
    Operation, RewriteGroup, Transaction, UpdateMode, UpdatedFragmentOffsets,
};
use crate::dataset::{CommitBuilder, UpdateBuilder, WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::session::Session;
use crate::{BlobArrayBuilder, Dataset, blob_field};

fn addr(fragment_id: u32, row_offset: u32) -> u64 {
    u64::from(RowAddress::new_from_parts(fragment_id, row_offset))
}

#[test]
fn captured_row_addrs_coalesces_handles_arbitrary_order_and_max_offset() {
    let mut captured = CapturedRowAddrs::default();
    // Contiguous run, reversed run, interleaved fragments, and u32::MAX boundary
    captured.capture(&[
        addr(2, 5),
        addr(2, 6),
        addr(2, 7),
        addr(0, 10),
        addr(0, 9),
        addr(2, 8),
        addr(1, u32::MAX - 1),
        addr(1, u32::MAX),
    ]);
    assert_eq!(captured.row_count(), 8);
    assert_eq!(
        captured.runs,
        vec![
            FragmentOffsetRun {
                fragment_id: 2,
                start: 5,
                end_inclusive: 7,
            },
            FragmentOffsetRun {
                fragment_id: 0,
                start: 10,
                end_inclusive: 10,
            },
            FragmentOffsetRun {
                fragment_id: 0,
                start: 9,
                end_inclusive: 9,
            },
            FragmentOffsetRun {
                fragment_id: 2,
                start: 8,
                end_inclusive: 8,
            },
            FragmentOffsetRun {
                fragment_id: 1,
                start: u32::MAX - 1,
                end_inclusive: u32::MAX,
            },
        ]
    );
    // Calling capture after u32::MAX must not overflow or merge into 0.
    captured.capture(&[addr(1, 0)]);
    assert_eq!(captured.row_count(), 9);
    assert_eq!(captured.runs.len(), 6);

    let (treemap, touched) = captured.to_treemap_and_fragment_ids();
    assert_eq!(touched, vec![0, 1, 2]);
    assert_eq!(treemap.len(), 9);
    for expected in [
        addr(2, 5),
        addr(2, 6),
        addr(2, 7),
        addr(0, 10),
        addr(0, 9),
        addr(2, 8),
        addr(1, u32::MAX - 1),
        addr(1, u32::MAX),
        addr(1, 0),
    ] {
        assert!(treemap.contains(expected));
    }
}

#[test]
fn resolve_captured_row_addrs_enforces_three_way_guard() {
    // Valid empty case.
    let empty = CapturedRowAddrs::default();
    let (treemap, touched) = resolve_captured_row_addrs(&empty, 0).unwrap();
    assert!(treemap.is_empty());
    assert!(touched.is_empty());

    // Valid non-empty case.
    let mut valid = CapturedRowAddrs::default();
    valid.capture(&[addr(2, 1), addr(0, 4), addr(2, 2)]);
    let (treemap, touched) = resolve_captured_row_addrs(&valid, 3).unwrap();
    assert_eq!(treemap.len(), 3);
    assert_eq!(touched, vec![0, 2]);

    // Duplicate physical addresses: captured != distinct (whether written matches captured or distinct).
    let mut dup = CapturedRowAddrs::default();
    dup.capture(&[addr(0, 7), addr(0, 7)]);
    let err_dup_cap = resolve_captured_row_addrs(&dup, 2).unwrap_err().to_string();
    assert!(
        err_dup_cap.contains("captured 2 row addresses (1 distinct) but wrote 2"),
        "unexpected duplicate-address error: {err_dup_cap}"
    );
    let err_dup_dist = resolve_captured_row_addrs(&dup, 1).unwrap_err().to_string();
    assert!(
        err_dup_dist.contains("captured 2 row addresses (1 distinct) but wrote 1"),
        "unexpected duplicate-address error: {err_dup_dist}"
    );

    // Writer-count divergence: distinct != written (including zero-captured / zero-written asymmetry).
    let err_fewer = resolve_captured_row_addrs(&valid, 2)
        .unwrap_err()
        .to_string();
    assert!(
        err_fewer.contains("captured 3 row addresses (3 distinct) but wrote 2"),
        "unexpected writer-divergence error: {err_fewer}"
    );
    let err_more = resolve_captured_row_addrs(&valid, 4)
        .unwrap_err()
        .to_string();
    assert!(
        err_more.contains("captured 3 row addresses (3 distinct) but wrote 4"),
        "unexpected writer-divergence error: {err_more}"
    );
    let err_empty_mismatch = resolve_captured_row_addrs(&empty, 1)
        .unwrap_err()
        .to_string();
    assert!(
        err_empty_mismatch.contains("captured 0 row addresses (0 distinct) but wrote 1"),
        "unexpected empty-capture divergence error: {err_empty_mismatch}"
    );
    let err_zero_written = resolve_captured_row_addrs(&valid, 0)
        .unwrap_err()
        .to_string();
    assert!(
        err_zero_written.contains("captured 3 row addresses (3 distinct) but wrote 0"),
        "unexpected zero-written divergence error: {err_zero_written}"
    );
}

#[test]
fn gather_carried_lineage_covers_all_segments_backward_seeks_and_truncated_metadata() {
    // Fragment 0 exercises every U64Segment variant explicitly plus an empty segment:
    // 1. Range (100 rows, >= DIRECT_RANGE_MIN_LEN)
    // 2. RangeWithHoles (99 rows, 1 hole)
    // 3. RangeWithBitmap (86 rows, 42 holes)
    // 4. Ranges (60 rows across 3 disjoint ranges folded via wire round-trip)
    // 5. SortedArray (4 sparse sorted rows)
    // 6. Empty segment (0 rows)
    // 7. Array (4 unsorted rows)
    let mut frag0_seq = RowIdSequence::new();
    let range_start = 0usize;
    frag0_seq.extend(RowIdSequence::from(100..200));

    let holes_start = frag0_seq.len() as usize;
    let holes_vals: Vec<u64> = (300..400).filter(|&v| v != 350).collect();
    frag0_seq.extend(RowIdSequence::from(holes_vals.as_slice()));

    let bitmap_start = frag0_seq.len() as usize;
    let bitmap_vals: Vec<u64> = (500..628).filter(|&v| v % 3 != 1).collect();
    frag0_seq.extend(RowIdSequence::from(bitmap_vals.as_slice()));

    let ranges_start = frag0_seq.len() as usize;
    let mut ranges_seed = RowIdSequence::new();
    ranges_seed.extend(RowIdSequence::from(1_000..1_020));
    ranges_seed.extend(RowIdSequence::from(1_040..1_060));
    ranges_seed.extend(RowIdSequence::from(1_080..1_100));
    let folded_ranges = read_row_ids(&write_row_ids(&ranges_seed)).unwrap();
    assert!(
        matches!(folded_ranges.segments(), [U64Segment::Ranges { .. }]),
        "expected folded Ranges segment, got {:?}",
        folded_ranges.segments()
    );
    frag0_seq.extend(folded_ranges);

    let sorted_array_start = frag0_seq.len() as usize;
    frag0_seq.extend(RowIdSequence::from(
        [20_000u64, 50_000, 100_000, 200_000].as_slice(),
    ));

    frag0_seq.extend(RowIdSequence::from([].as_slice())); // empty segment

    let array_start = frag0_seq.len() as usize;
    frag0_seq.extend(RowIdSequence::from(
        [500_000u64, 450_000, 490_000, 410_000].as_slice(),
    ));

    // Explicitly assert every U64Segment variant is present in frag0_seq.
    let segs = frag0_seq.segments();
    assert!(segs.iter().any(|s| matches!(s, U64Segment::Range(_))));
    assert!(
        segs.iter()
            .any(|s| matches!(s, U64Segment::RangeWithHoles { .. }))
    );
    assert!(
        segs.iter()
            .any(|s| matches!(s, U64Segment::RangeWithBitmap { .. }))
    );
    assert!(segs.iter().any(|s| matches!(s, U64Segment::Ranges { .. })));
    assert!(segs.iter().any(|s| matches!(s, U64Segment::SortedArray(_))));
    assert!(segs.iter().any(|s| matches!(s, U64Segment::Array(_))));

    let frag0_expected_ids: Vec<u64> = frag0_seq.iter().collect();
    let total_frag0 = frag0_expected_ids.len() as u64;

    // Fragment 0 created_at with an empty run interspersed.
    let frag0_created = RowDatasetVersionSequence {
        runs: vec![
            RowDatasetVersionRun {
                span: U64Segment::Range(0..70),
                version: 2,
            },
            RowDatasetVersionRun {
                span: U64Segment::Range(70..70), // empty run
                version: 99,
            },
            RowDatasetVersionRun {
                span: U64Segment::Range(70..250),
                version: 5,
            },
            RowDatasetVersionRun {
                span: U64Segment::Range(250..total_frag0),
                version: 8,
            },
        ],
    };
    let frag0_expected_created: Vec<u64> = std::iter::repeat_n(2, 70)
        .chain(std::iter::repeat_n(5, 180))
        .chain(std::iter::repeat_n(8, (total_frag0 - 250) as usize))
        .collect();
    assert_eq!(frag0_expected_ids.len(), frag0_expected_created.len());

    // Fragment 1: Range + absent created_at metadata (defaults to version 1).
    let frag1_seq = RowIdSequence::from(10_000..10_010);
    let frag1_expected_ids: Vec<u64> = frag1_seq.iter().collect();

    // Fragment 2: Range + truncated created_at metadata (only 5 of 10 rows).
    let frag2_seq = RowIdSequence::from(20_000..20_010);
    let frag2_truncated_created = RowDatasetVersionSequence {
        runs: vec![RowDatasetVersionRun {
            span: U64Segment::Range(0..5),
            version: 3,
        }],
    };

    let mut loaded = HashMap::new();
    loaded.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(frag0_seq),
            created_at: Some(Arc::new(frag0_created)),
        },
    );
    loaded.insert(
        1,
        LoadedFragmentLineage {
            row_ids: Arc::new(frag1_seq),
            created_at: None,
        },
    );
    loaded.insert(
        2,
        LoadedFragmentLineage {
            row_ids: Arc::new(frag2_seq),
            created_at: Some(Arc::new(frag2_truncated_created)),
        },
    );

    // Interleaved, reversed, cross-variant, and backward bitmap-seek selection.
    let mut selected_addrs = vec![
        addr(0, (array_start + 3) as u32),        // Array end
        addr(0, (sorted_array_start + 2) as u32), // SortedArray middle
        addr(0, (ranges_start + 45) as u32),      // Ranges third sub-range
        addr(0, (bitmap_start + 80) as u32),      // RangeWithBitmap near end
        addr(0, (bitmap_start + 5) as u32),       // RangeWithBitmap backward seek!
        addr(0, (bitmap_start + 60) as u32),      // RangeWithBitmap forward seek
        addr(0, bitmap_start as u32),             // RangeWithBitmap backward seek to 0!
        addr(0, (bitmap_start + 1) as u32),       // RangeWithBitmap adjacent forward
        addr(0, (holes_start + 70) as u32),       // RangeWithHoles past hole
        addr(0, (holes_start + 20) as u32),       // RangeWithHoles backward seek before hole
        addr(1, 5),                               // frag 1 (missing created_at -> v1)
        addr(1, 6),
    ];
    // 80 contiguous rows inside Range (>= DIRECT_RANGE_MIN_LEN) spanning v2 -> v5
    selected_addrs.extend(((range_start + 10)..(range_start + 90)).map(|o| addr(0, o as u32)));
    // Short Range run (< DIRECT_RANGE_MIN_LEN) + Ranges backward seek + Array + SortedArray
    selected_addrs.extend(((range_start)..(range_start + 5)).map(|o| addr(0, o as u32)));
    selected_addrs.extend(((ranges_start + 15)..(ranges_start + 25)).map(|o| addr(0, o as u32)));
    selected_addrs.push(addr(0, (array_start + 1) as u32));
    selected_addrs.push(addr(0, sorted_array_start as u32));
    selected_addrs.push(addr(1, 2)); // frag 1 backward seek

    let mut captured = CapturedRowAddrs::default();
    captured.capture(&selected_addrs);

    let (gathered_ids, gathered_created) =
        gather_carried_lineage(&captured, &loaded, true).unwrap();
    let expected_ids: Vec<u64> = selected_addrs
        .iter()
        .map(|&raw| {
            let a = RowAddress::from(raw);
            if a.fragment_id() == 0 {
                frag0_expected_ids[a.row_offset() as usize]
            } else {
                frag1_expected_ids[a.row_offset() as usize]
            }
        })
        .collect();
    let expected_created: Vec<u64> = selected_addrs
        .iter()
        .map(|&raw| {
            let a = RowAddress::from(raw);
            if a.fragment_id() == 0 {
                frag0_expected_created[a.row_offset() as usize]
            } else {
                1
            }
        })
        .collect();

    assert_eq!(gathered_ids.iter().collect::<Vec<_>>(), expected_ids);
    assert_eq!(
        gathered_created.unwrap().versions().collect::<Vec<_>>(),
        expected_created
    );

    // Out-of-bounds row_ids offset fails closed instead of panicking.
    let mut oob = CapturedRowAddrs::default();
    oob.capture(&[addr(1, 10)]);
    let oob_err = gather_carried_lineage(&oob, &loaded, true)
        .unwrap_err()
        .to_string();
    assert!(
        oob_err.contains("exceeds row ID sequence length"),
        "unexpected OOB row_ids error: {oob_err}"
    );

    // Truncated created_at metadata fails closed instead of panicking or defaulting.
    let mut trunc = CapturedRowAddrs::default();
    trunc.capture(&[addr(2, 7)]);
    let trunc_err = gather_carried_lineage(&trunc, &loaded, true)
        .unwrap_err()
        .to_string();
    assert!(
        trunc_err.contains("exceeds created-at version sequence length"),
        "unexpected truncated created_at error: {trunc_err}"
    );
}

#[test]
fn gather_carried_lineage_flushes_pending_across_flush_and_64k_boundaries() {
    // Construct a RangeWithBitmap segment larger than both PENDING_ROW_ID_FLUSH_LEN (8,192)
    // and 64K (65,536) so pending buffering flushes repeatedly across forward and backward seeks.
    let total_rows = 64 * 1024 + 257;
    assert!(total_rows > PENDING_ROW_ID_FLUSH_LEN);
    let bitmap_ids: Vec<u64> = (0..(total_rows as u64)).map(|i| i * 2).collect();
    let seq = RowIdSequence::from(bitmap_ids.as_slice());
    assert!(
        matches!(seq.segments(), [U64Segment::RangeWithBitmap { .. }]),
        "expected single RangeWithBitmap segment, got {:?}",
        seq.segments()
    );
    let created = RowDatasetVersionSequence {
        runs: vec![
            RowDatasetVersionRun {
                span: U64Segment::Range(0..(PENDING_ROW_ID_FLUSH_LEN as u64 / 2)),
                version: 3,
            },
            RowDatasetVersionRun {
                span: U64Segment::Range((PENDING_ROW_ID_FLUSH_LEN as u64 / 2)..(total_rows as u64)),
                version: 7,
            },
        ],
    };

    let mut loaded = HashMap::new();
    loaded.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(seq),
            created_at: Some(Arc::new(created)),
        },
    );

    // Reverse the final 100 rows first, then take the remaining 65,693 rows in order
    // (forcing a backward bitmap seek from tail to 0 plus repeated pending flushes).
    let mut selected_offsets: Vec<u32> = ((total_rows - 100)..total_rows)
        .rev()
        .map(|o| o as u32)
        .collect();
    selected_offsets.extend((0..(total_rows - 100)).map(|o| o as u32));
    let selected_addrs: Vec<u64> = selected_offsets.iter().map(|&o| addr(0, o)).collect();

    let mut captured = CapturedRowAddrs::default();
    captured.capture(&selected_addrs);

    let (gathered_ids, gathered_created) =
        gather_carried_lineage(&captured, &loaded, true).unwrap();
    let expected_ids: Vec<u64> = selected_offsets
        .iter()
        .map(|&o| bitmap_ids[o as usize])
        .collect();
    let half = PENDING_ROW_ID_FLUSH_LEN as u32 / 2;
    let expected_created: Vec<u64> = selected_offsets
        .iter()
        .map(|&o| if o < half { 3 } else { 7 })
        .collect();

    assert_eq!(gathered_ids.iter().collect::<Vec<_>>(), expected_ids);
    assert_eq!(
        gathered_created.unwrap().versions().collect::<Vec<_>>(),
        expected_created
    );
}

async fn force_spill_all_fragments(dataset: &mut Dataset) -> BTreeMap<u64, Vec<String>> {
    dataset
        .update_config([
            (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
            (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
        ])
        .await
        .unwrap();
    let previous = dataset.manifest.fragments.as_ref().clone();
    let mut fragments = previous.clone();
    for fragment in &mut fragments {
        let row_ids = load_row_id_sequence(dataset, fragment).await.unwrap();
        let rows = fragment.physical_rows.unwrap() as u64;
        let created_at = load_row_version_sequence(dataset, fragment, RowVersionKind::CreatedAt)
            .await
            .unwrap()
            .map(|seq| seq.as_ref().clone())
            .unwrap_or_else(|| RowDatasetVersionSequence::from_uniform_row_count(rows, 1));
        let last_updated_at =
            load_row_version_sequence(dataset, fragment, RowVersionKind::LastUpdatedAt)
                .await
                .unwrap()
                .map(|seq| seq.as_ref().clone())
                .unwrap_or_else(|| created_at.clone());
        let lineage = RowLineage {
            row_ids: row_ids.as_ref().clone(),
            created_at,
            last_updated_at,
        };
        place_row_lineage(dataset, &lineage)
            .await
            .unwrap()
            .apply(fragment);
        fragment.id = 0;
    }
    let tx = Transaction::new(
        dataset.version().version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: previous,
                new_fragments: fragments,
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    );
    *dataset = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_skip_auto_cleanup(true)
        .execute(tx)
        .await
        .unwrap();

    let mut carriers = BTreeMap::new();
    for frag in dataset.manifest.fragments.iter() {
        assert!(matches!(frag.row_id_meta, Some(RowIdMeta::Column)));
        assert!(matches!(
            frag.created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        ));
        let mut files = BTreeSet::new();
        for fid in [ROW_ID_FIELD_ID, ROW_CREATED_AT_VERSION_FIELD_ID] {
            if let Some(df) = frag.row_lineage_file(fid).unwrap() {
                files.insert(df.path.clone());
            }
        }
        assert!(!files.is_empty());
        carriers.insert(frag.id, files.into_iter().collect::<Vec<_>>());
    }
    carriers
}

async fn make_spilled_srid_dataset(
    uri: &str,
    num_frags: i32,
    rows_per_frag: i32,
) -> (Dataset, BTreeMap<u64, Vec<String>>) {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("i", DataType::Int32, false),
        Field::new("j", DataType::Int32, false),
    ]));
    let mut dataset = None;
    for f in 0..num_frags {
        let start = f * rows_per_frag;
        let end = start + rows_per_frag;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(start..end)),
                Arc::new(Int32Array::from_iter_values(start..end)),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mode = if dataset.is_none() {
            WriteMode::Create
        } else {
            WriteMode::Append
        };
        let ds = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: rows_per_frag as usize,
                mode,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset = Some(ds);
    }
    let mut dataset = dataset.unwrap();
    let carriers = force_spill_all_fragments(&mut dataset).await;
    (dataset, carriers)
}

async fn open_tracked_dataset(uri: &str, session: Arc<Session>) -> (Arc<Dataset>, Arc<IOTracker>) {
    let tracker = Arc::new(IOTracker::default());
    let store_params = ObjectStoreParams {
        object_store_wrapper: Some(tracker.clone()),
        ..Default::default()
    };
    let ds = DatasetBuilder::from_uri(uri)
        .with_session(session)
        .with_store_params(store_params)
        .load()
        .await
        .unwrap();
    (Arc::new(ds), tracker)
}

async fn read_all_rows_with_lineage(dataset: &Dataset) -> BTreeMap<i32, (i32, u64, u64, u64)> {
    let batches = dataset
        .scan()
        .project(&[
            "i",
            "j",
            ROW_ID,
            ROW_CREATED_AT_VERSION,
            ROW_LAST_UPDATED_AT_VERSION,
        ])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut out = BTreeMap::new();
    for batch in batches {
        let keys = batch["i"].as_primitive::<Int32Type>();
        let vals = batch["j"].as_primitive::<Int32Type>();
        let ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        let created = batch[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
        let updated = batch[ROW_LAST_UPDATED_AT_VERSION].as_primitive::<UInt64Type>();
        for row in 0..batch.num_rows() {
            let prev = out.insert(
                keys.value(row),
                (
                    vals.value(row),
                    ids.value(row),
                    created.value(row),
                    updated.value(row),
                ),
            );
            assert!(prev.is_none(), "duplicate key {}", keys.value(row));
        }
    }
    out
}

fn is_read_method(method: &str) -> bool {
    matches!(
        method,
        "get" | "get_opts" | "get_range" | "get_ranges" | "head" | "open_file" | "read"
    )
}

fn is_write_method(method: &str) -> bool {
    matches!(method, "put" | "put_opts" | "put_part" | "put_multipart")
}

/// Split an `UpdateBuilder::execute()` request trace at the transaction write
/// boundary (`_transactions/`), separating staging I/O from commit I/O.
fn split_staging_and_commit_requests(
    requests: &[IoRequestRecord],
    expect_commit: bool,
) -> (&[IoRequestRecord], &[IoRequestRecord]) {
    let tx_idx = requests
        .iter()
        .position(|r| r.path.as_ref().contains("_transactions/"));
    if expect_commit {
        let idx = tx_idx.unwrap_or_else(|| {
            panic!(
                "expected non-empty update to write a _transactions/ file; requests={requests:?}"
            )
        });
        requests.split_at(idx)
    } else {
        assert!(
            tx_idx.is_none(),
            "zero-row no-op should not write a _transactions/ file; requests={requests:?}"
        );
        (requests, &[])
    }
}

fn matching_carrier_reads<'a>(
    requests: &'a [IoRequestRecord],
    carrier_paths: &BTreeSet<String>,
) -> Vec<&'a IoRequestRecord> {
    requests
        .iter()
        .filter(|req| {
            is_read_method(req.method)
                && carrier_paths
                    .iter()
                    .any(|carrier| req.path.as_ref().ends_with(carrier))
        })
        .collect()
}

fn assert_touched_and_untouched_staging_io(
    requests: &[IoRequestRecord],
    carriers: &BTreeMap<u64, Vec<String>>,
    touched_frags: &BTreeSet<u64>,
    expect_commit: bool,
    expect_zero_commit_touched_reads: bool,
    context: &str,
) -> usize {
    let (staging_reqs, commit_reqs) = split_staging_and_commit_requests(requests, expect_commit);

    let mut untouched_carrier_paths = BTreeSet::new();
    let mut touched_carrier_paths = BTreeSet::new();
    for (fid, paths) in carriers {
        if touched_frags.contains(fid) {
            touched_carrier_paths.extend(paths.iter().cloned());
        } else {
            untouched_carrier_paths.extend(paths.iter().cloned());
        }
    }
    assert!(
        !untouched_carrier_paths.is_empty(),
        "{context}: test must have untouched carrier files"
    );

    let staging_untouched = matching_carrier_reads(staging_reqs, &untouched_carrier_paths);
    assert!(
        staging_untouched.is_empty(),
        "{context}: expected 0 staging reads on untouched carriers, observed {}: {staging_untouched:?}",
        staging_untouched.len()
    );

    let commit_untouched = matching_carrier_reads(commit_reqs, &untouched_carrier_paths);
    assert!(
        commit_untouched.is_empty(),
        "{context}: expected 0 commit reads on untouched carriers, observed {}: {commit_untouched:?}",
        commit_untouched.len()
    );

    let staging_touched = matching_carrier_reads(staging_reqs, &touched_carrier_paths);
    if expect_commit {
        assert!(
            !touched_carrier_paths.is_empty(),
            "{context}: expected non-empty touched carrier paths"
        );
        // Positive assertion: staging must read every touched fragment's spilled carrier(s).
        for fid in touched_frags {
            let frag_paths: BTreeSet<String> = carriers[fid].iter().cloned().collect();
            let frag_reads = matching_carrier_reads(staging_reqs, &frag_paths);
            assert!(
                !frag_reads.is_empty(),
                "{context}: expected positive staging carrier read for touched fragment {fid} ({frag_paths:?})"
            );
        }
        if expect_zero_commit_touched_reads {
            let commit_touched = matching_carrier_reads(commit_reqs, &touched_carrier_paths);
            assert!(
                commit_touched.is_empty(),
                "{context}: expected 0 commit reads on touched carriers after writer placement, observed {}: {commit_touched:?}",
                commit_touched.len()
            );
        }
    } else {
        assert!(
            staging_touched.is_empty(),
            "{context}: zero-row update must read 0 carriers, observed {staging_touched:?}"
        );
    }

    staging_touched.len()
}

#[rstest]
#[case::single_row_spilled_out("i = 55", Some("0"), 1)]
#[case::multi_frag_spilled_out("i >= 45 AND i < 55", Some("0"), 10)]
#[case::full_frag_removed_spilled_out("i >= 50 AND i < 60", Some("0"), 10)]
#[case::zero_row_noop("i < 0", Some("0"), 0)]
#[case::multi_frag_inline_out("i >= 45 AND i < 55", Some("10000000"), 10)]
#[case::multi_frag_spill_disabled("i >= 45 AND i < 55", None, 10)]
#[tokio::test]
async fn test_update_staging_reads_zero_untouched_spilled_carriers(
    #[case] predicate: &str,
    #[case] inline_max_bytes: Option<&str>,
    #[case] expected_updated: u64,
) {
    let dir = TempStrDir::default();
    let (mut ds, carriers) = make_spilled_srid_dataset(dir.as_str(), 6, 10).await;
    assert_eq!(carriers.len(), 6);
    if let Some(limit) = inline_max_bytes {
        ds.update_config([(INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, limit)])
            .await
            .unwrap();
    } else {
        ds.update_config([(SPILL_ROW_LINEAGE_CONFIG_KEY, "false")])
            .await
            .unwrap();
    }
    let before = read_all_rows_with_lineage(&ds).await;
    let base_version = ds.version().version;

    // Fresh session so every carrier read is cold and tracked.
    let (tracked_ds, tracker) =
        open_tracked_dataset(dir.as_str(), Arc::new(Session::default())).await;
    let _ = tracker.incremental_stats();

    let result = UpdateBuilder::new(tracked_ds)
        .update_where(predicate)
        .unwrap()
        .set("j", "i + 1000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let stats = tracker.incremental_stats();
    assert_eq!(result.rows_updated, expected_updated);

    // Touched fragments = updated_fragments U removed_fragment_ids from the committed transaction.
    let touched_frags: BTreeSet<u64> = if expected_updated == 0 {
        BTreeSet::new()
    } else {
        let tx = result
            .new_dataset
            .read_transaction()
            .await
            .unwrap()
            .unwrap();
        match tx.operation {
            Operation::Update {
                updated_fragments,
                removed_fragment_ids,
                ..
            } => updated_fragments
                .iter()
                .map(|f| f.id)
                .chain(removed_fragment_ids.iter().copied())
                .collect(),
            other => panic!("expected Update operation, got {other:?}"),
        }
    };

    assert_touched_and_untouched_staging_io(
        &stats.requests,
        &carriers,
        &touched_frags,
        expected_updated > 0,
        inline_max_bytes == Some("0"),
        &format!("predicate='{predicate}', inline_max={inline_max_bytes:?}"),
    );

    // Verify exact values, unique stable row IDs, created_at, and last_updated_at.
    let after = read_all_rows_with_lineage(&result.new_dataset).await;
    assert_eq!(after.len(), before.len());
    let new_version = result.new_dataset.version().version;
    let mut seen_row_ids = BTreeSet::new();
    let mut changed_count = 0u64;
    for (k, (old_val, old_rid, old_created, old_updated)) in &before {
        let (new_val, new_rid, new_created, new_updated) = after[k];
        assert!(
            seen_row_ids.insert(new_rid),
            "duplicate stable row id {new_rid}"
        );
        assert_eq!(new_rid, *old_rid, "row id changed for key {k}");
        assert_eq!(new_created, *old_created, "created_at changed for key {k}");
        if new_val != *old_val {
            assert_eq!(new_val, k + 1000);
            assert_eq!(new_updated, new_version);
            assert!(new_version > base_version);
            changed_count += 1;
        } else {
            assert_eq!(new_updated, *old_updated);
        }
    }
    assert_eq!(changed_count, expected_updated);
}

#[tokio::test]
async fn test_update_staging_btree_indexed_and_system_column_filters() {
    let dir = TempStrDir::default();
    let (mut ds, carriers) = make_spilled_srid_dataset(dir.as_str(), 6, 10).await;
    ds.create_index(
        &["i"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();

    // 1. BTree-indexed selective update: 0 untouched carrier reads.
    let (tracked_ds, tracker) =
        open_tracked_dataset(dir.as_str(), Arc::new(Session::default())).await;
    let _ = tracker.incremental_stats();
    let res = UpdateBuilder::new(tracked_ds)
        .update_where("i = 55")
        .unwrap()
        .set("j", "777")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let stats = tracker.incremental_stats();
    assert_eq!(res.rows_updated, 1);

    let tx = res.new_dataset.read_transaction().await.unwrap().unwrap();
    let touched: BTreeSet<u64> = match tx.operation {
        Operation::Update {
            updated_fragments,
            removed_fragment_ids,
            ..
        } => updated_fragments
            .iter()
            .map(|f| f.id)
            .chain(removed_fragment_ids)
            .collect(),
        _ => unreachable!(),
    };
    assert_eq!(touched.len(), 1);
    assert_touched_and_untouched_staging_io(
        &stats.requests,
        &carriers,
        &touched,
        true,
        true,
        "btree-indexed selective update",
    );

    // 2. System-column predicates: _rowid =, _rowid IN, _rowid > AND i <, _rowaddr =, _rowoffset <.
    let ds = res.new_dataset;
    let sample = ds
        .scan()
        .project(&["i", ROW_ID, ROW_ADDR])
        .unwrap()
        .filter("i IN (12, 23, 34)")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let rids = sample[ROW_ID].as_primitive::<UInt64Type>();
    let addrs = sample[ROW_ADDR].as_primitive::<UInt64Type>();
    let target_rid0 = rids.value(0);
    let target_rid1 = rids.value(1);
    let target_addr2 = addrs.value(2);

    let ds = UpdateBuilder::new(ds)
        .update_where(&format!("_rowid = {target_rid0}"))
        .unwrap()
        .set("j", "2001")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    let ds = UpdateBuilder::new(ds)
        .update_where(&format!("_rowid IN ({target_rid0}, {target_rid1})"))
        .unwrap()
        .set("j", "2002")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    let ds = UpdateBuilder::new(ds)
        .update_where(&format!("_rowaddr = {target_addr2}"))
        .unwrap()
        .set("j", "2003")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    let ds = UpdateBuilder::new(ds)
        .update_where("_rowid >= 0 AND i = 5")
        .unwrap()
        .set("j", "2004")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    let ds = UpdateBuilder::new(ds)
        .update_where("_rowoffset < 2")
        .unwrap()
        .set("j", "2005")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    let rows = read_all_rows_with_lineage(&ds).await;
    assert_eq!(rows.len(), 60);
    assert_eq!(rows[&55].0, 777);
    assert_eq!(rows[&12].0, 2002);
    assert_eq!(rows[&23].0, 2002);
    assert_eq!(rows[&34].0, 2003);
    assert_eq!(rows[&5].0, 2004);
    assert_eq!(rows[&0].0, 2005);
    assert_eq!(rows[&1].0, 2005);
}

#[tokio::test]
async fn test_update_staging_partial_cache_hit_and_concurrent_cold_rebase() {
    let dir = TempStrDir::default();
    let (ds, carriers) = make_spilled_srid_dataset(dir.as_str(), 4, 10).await;
    let before = read_all_rows_with_lineage(&ds).await;

    // Partial cache hit: warm only row_id_sequence of fragment 3 on a shared session,
    // leaving created_at cold and all other fragments cold.
    let session = Arc::new(Session::default());
    let (tracked_ds, tracker) = open_tracked_dataset(dir.as_str(), session.clone()).await;
    let last_frag = tracked_ds.manifest.fragments.last().unwrap().clone();
    let _ = load_row_id_sequence(&tracked_ds, &last_frag).await.unwrap();
    let _ = tracker.incremental_stats();

    let res = UpdateBuilder::new(tracked_ds.clone())
        .update_where("i = 35")
        .unwrap()
        .set("j", "5001")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let stats = tracker.incremental_stats();
    assert_eq!(res.rows_updated, 1);
    let last_frag_set = BTreeSet::from([last_frag.id]);
    let partial_staging_touched = assert_touched_and_untouched_staging_io(
        &stats.requests,
        &carriers,
        &last_frag_set,
        true,
        true,
        "partial-cache update",
    );
    assert!(partial_staging_touched > 0);
    // Verify created_at is now also cached for last_frag.
    let _ = tracker.incremental_stats();
    let _ = load_row_version_sequence(&tracked_ds, &last_frag, RowVersionKind::CreatedAt)
        .await
        .unwrap();
    assert_eq!(tracker.incremental_stats().read_iops, 0);

    // Single-load cold control on a fresh tracked session to establish exact 1x carrier read count.
    let (control_ds, control_tracker) =
        open_tracked_dataset(dir.as_str(), Arc::new(Session::default())).await;
    let _ = control_tracker.incremental_stats();
    let control_res = UpdateBuilder::new(control_ds)
        .update_where("i = 31")
        .unwrap()
        .set("j", "6000")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(control_res.rows_updated, 1);
    let control_stats = control_tracker.incremental_stats();
    let single_load_carrier_reads = assert_touched_and_untouched_staging_io(
        &control_stats.requests,
        &carriers,
        &last_frag_set,
        true,
        true,
        "single-load cold control",
    );
    assert!(
        single_load_carrier_reads > 0,
        "single-load cold control must read last_frag's spilled carrier"
    );

    // Concurrent cold updates on disjoint rows in the same spilled fragment sharing one tracked
    // Session: cache coalescing must keep carrier reads equal to the single-load control (1x, not 2x).
    let (ds_a, conc_tracker) =
        open_tracked_dataset(dir.as_str(), Arc::new(Session::default())).await;
    let ds_b = ds_a.clone();
    let _ = conc_tracker.incremental_stats();
    let (res_a, res_b) = tokio::try_join!(
        UpdateBuilder::new(ds_a)
            .update_where("i = 32")
            .unwrap()
            .set("j", "6001")
            .unwrap()
            .build()
            .unwrap()
            .execute(),
        UpdateBuilder::new(ds_b)
            .update_where("i = 33")
            .unwrap()
            .set("j", "6002")
            .unwrap()
            .build()
            .unwrap()
            .execute(),
    )
    .unwrap();
    let conc_stats = conc_tracker.incremental_stats();
    assert_eq!(res_a.rows_updated, 1);
    assert_eq!(res_b.rows_updated, 1);

    let last_frag_paths: BTreeSet<String> = carriers[&last_frag.id].iter().cloned().collect();
    let untouched_paths: BTreeSet<String> = carriers
        .iter()
        .filter(|(fid, _)| **fid != last_frag.id)
        .flat_map(|(_, paths)| paths.iter().cloned())
        .collect();
    let conc_untouched = matching_carrier_reads(&conc_stats.requests, &untouched_paths);
    assert!(
        conc_untouched.is_empty(),
        "concurrent cold updates read untouched carriers: {conc_untouched:?}"
    );
    let conc_touched = matching_carrier_reads(&conc_stats.requests, &last_frag_paths);
    assert_eq!(
        conc_touched.len(),
        single_load_carrier_reads,
        "two concurrent cold updates on the same spilled fragment must coalesce into 1x carrier load \
         (control={single_load_carrier_reads}, observed={})",
        conc_touched.len()
    );

    // Also verify direct simultaneous cold `load_touched_fragment_lineage` calls coalesce to 1x.
    let (ds_c, direct_tracker) =
        open_tracked_dataset(dir.as_str(), Arc::new(Session::default())).await;
    let _ = direct_tracker.incremental_stats();
    let last_frag_ids = [last_frag.id];
    let (loaded_a, loaded_b) = tokio::try_join!(
        load_touched_fragment_lineage(&ds_c, &last_frag_ids, true),
        load_touched_fragment_lineage(&ds_c, &last_frag_ids, true),
    )
    .unwrap();
    assert!(loaded_a.contains_key(&(last_frag.id as u32)));
    assert!(loaded_b.contains_key(&(last_frag.id as u32)));
    let direct_stats = direct_tracker.incremental_stats();
    let direct_touched = matching_carrier_reads(&direct_stats.requests, &last_frag_paths);
    assert_eq!(
        direct_touched.len(),
        single_load_carrier_reads,
        "direct concurrent load_touched_fragment_lineage calls must coalesce to 1x carrier load \
         (control={single_load_carrier_reads}, observed={})",
        direct_touched.len()
    );

    let latest = Dataset::open(dir.as_str()).await.unwrap();
    let after = read_all_rows_with_lineage(&latest).await;
    assert_eq!(after.len(), before.len());
    assert_eq!(after[&35].0, 5001);
    assert_eq!(after[&31].0, 6000);
    assert_eq!(after[&32].0, 6001);
    assert_eq!(after[&33].0, 6002);
    for (k, (_, old_rid, old_created, _)) in &before {
        assert_eq!(after[k].1, *old_rid);
        assert_eq!(after[k].2, *old_created);
    }
}

#[tokio::test]
async fn test_update_staging_with_deletions_and_overlay_markers() {
    let dir = TempStrDir::default();
    let (mut ds, _carriers) = make_spilled_srid_dataset(dir.as_str(), 4, 10).await;

    // Create deletion vectors in fragment 2 and 3.
    ds.delete("i IN (21, 22, 30, 39)").await.unwrap();

    // Also stage a DataOverlay on key 33 to verify overlays + update coexist cleanly.
    let overlay_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new("j", DataType::Int32, false),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![9999])),
            Arc::new(arrow_array::UInt64Array::from(vec![
                ds.scan()
                    .with_row_address()
                    .filter("i = 33")
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap()[ROW_ADDR]
                    .as_primitive::<UInt64Type>()
                    .value(0),
            ])),
        ],
    )
    .unwrap();
    let target_frag = ds
        .manifest
        .fragments
        .iter()
        .find(|f| {
            let addr_val = overlay_batch[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .value(0);
            f.id == u64::from(RowAddress::from(addr_val).fragment_id())
        })
        .unwrap()
        .clone();
    let mut writer = ds
        .get_fragment(target_frag.id as usize)
        .unwrap()
        .write_overlay(&ds.schema().project(&["j"]).unwrap())
        .await
        .unwrap();
    writer.write_batch(&overlay_batch).await.unwrap();
    let overlay_group = writer.finish().await.unwrap().unwrap();
    let overlay_tx = Transaction::new(
        ds.version().version,
        Operation::DataOverlay {
            groups: vec![overlay_group],
        },
        None,
    );
    let ds = Arc::new(
        CommitBuilder::new(Arc::new(ds))
            .execute(overlay_tx)
            .await
            .unwrap(),
    );

    // Also stage a RewriteColumns update on key 34 (in the same spilled fragment) so
    // `_row_last_updated_at_version` diverges from `_row_created_at_version` via RewriteColumns.
    let target_34_row = ds
        .scan()
        .project(&["i", ROW_ID])
        .unwrap()
        .filter("i = 34")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let rid_34 = target_34_row[ROW_ID].as_primitive::<UInt64Type>().value(0);
    let rc_schema = Arc::new(ArrowSchema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new("j", DataType::Int32, false),
    ]));
    let rc_batch = RecordBatch::try_new(
        rc_schema.clone(),
        vec![
            Arc::new(arrow_array::UInt64Array::from(vec![rid_34])),
            Arc::new(Int32Array::from(vec![8888])),
        ],
    )
    .unwrap();
    let rc_reader: Box<dyn arrow_array::RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new(vec![Ok(rc_batch)], rc_schema));
    let rc_out = ds
        .get_fragment(target_frag.id as usize)
        .unwrap()
        .update_columns_with_offsets(rc_reader, ROW_ID, ROW_ID)
        .await
        .unwrap();
    let rc_frag_id = rc_out.fragment.id;
    let rc_tx = Transaction::new(
        ds.version().version,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![rc_out.fragment],
            new_fragments: vec![],
            fields_modified: rc_out.fields_modified,
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                rc_frag_id,
                rc_out.matched_offsets,
            )]))),
        },
        None,
    );
    let ds = Arc::new(CommitBuilder::new(ds).execute(rc_tx).await.unwrap());

    let before = read_all_rows_with_lineage(&ds).await;
    assert_eq!(before[&33].0, 9999);
    assert_eq!(before[&34].0, 8888);
    assert!(
        before[&34].3 > before[&34].2,
        "RewriteColumns must advance last_updated_at beyond created_at"
    );

    let res = UpdateBuilder::new(ds)
        .update_where("i >= 20 AND i < 36")
        .unwrap()
        .set("j", "j + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let after = read_all_rows_with_lineage(&res.new_dataset).await;
    assert_eq!(after.len(), before.len());
    assert_eq!(after[&33].0, 10000);
    assert_eq!(after[&34].0, 8889);
    for (k, (old_val, old_rid, old_created, old_updated)) in &before {
        let (new_val, new_rid, new_created, new_updated) = after[k];
        assert_eq!(new_rid, *old_rid);
        assert_eq!(new_created, *old_created);
        if (20..36).contains(k) {
            assert_eq!(new_val, old_val + 1);
            assert_eq!(new_updated, res.new_dataset.version().version);
        } else {
            assert_eq!(new_val, *old_val);
            assert_eq!(new_updated, *old_updated);
        }
    }

    // Bitmap deletion vector control (> BITMAP_THRESHOLD = 5,000 deleted rows in one fragment).
    let bmp_dir = TempStrDir::default();
    let (mut bmp_ds, bmp_carriers) = make_spilled_srid_dataset(bmp_dir.as_str(), 2, 6_000).await;
    bmp_ds.delete("i >= 6000 AND i < 11100").await.unwrap();
    let bmp_frag = bmp_ds.manifest.fragments.last().unwrap();
    let del_file = bmp_frag
        .deletion_file
        .as_ref()
        .expect("fragment 1 must have a deletion file");
    assert!(
        matches!(del_file.file_type, DeletionFileType::Bitmap),
        "expected DeletionFileType::Bitmap for 5,100 deletions, got {:?}",
        del_file.file_type
    );
    let bmp_before = read_all_rows_with_lineage(&bmp_ds).await;
    assert_eq!(bmp_before.len(), 6_900);

    let (tracked_bmp, bmp_tracker) =
        open_tracked_dataset(bmp_dir.as_str(), Arc::new(Session::default())).await;
    let _ = bmp_tracker.incremental_stats();
    let bmp_res = UpdateBuilder::new(tracked_bmp)
        .update_where("i >= 11500 AND i < 11600")
        .unwrap()
        .set("j", "j + 7")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let bmp_stats = bmp_tracker.incremental_stats();
    assert_eq!(bmp_res.rows_updated, 100);
    let bmp_touched = BTreeSet::from([bmp_frag.id]);
    assert_touched_and_untouched_staging_io(
        &bmp_stats.requests,
        &bmp_carriers,
        &bmp_touched,
        true,
        true,
        "bitmap deletion vector selective update",
    );
    let bmp_after = read_all_rows_with_lineage(&bmp_res.new_dataset).await;
    assert_eq!(bmp_after.len(), bmp_before.len());
    for (k, (old_val, old_rid, old_created, old_updated)) in &bmp_before {
        let (new_val, new_rid, new_created, new_updated) = bmp_after[k];
        assert_eq!(new_rid, *old_rid);
        assert_eq!(new_created, *old_created);
        if (11_500..11_600).contains(k) {
            assert_eq!(new_val, old_val + 7);
            assert_eq!(new_updated, bmp_res.new_dataset.version().version);
        } else {
            assert_eq!(new_val, *old_val);
            assert_eq!(new_updated, *old_updated);
        }
    }
}

async fn read_all_blob_rows_with_lineage(
    dataset: &Dataset,
) -> BTreeMap<i64, (String, Option<Vec<u8>>, u64, u64, u64)> {
    let mut scanner = dataset.scan();
    scanner
        .blob_handling(BlobHandling::AllBinary)
        .project(&[
            "id",
            "label",
            "payload",
            ROW_ID,
            ROW_CREATED_AT_VERSION,
            ROW_LAST_UPDATED_AT_VERSION,
        ])
        .unwrap();
    let batches = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut out = BTreeMap::new();
    for batch in batches {
        let ids = batch["id"].as_primitive::<arrow_array::types::Int64Type>();
        let labels = batch["label"].as_string::<i32>();
        let payloads = batch["payload"].as_binary::<i64>();
        let rids = batch[ROW_ID].as_primitive::<UInt64Type>();
        let created = batch[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
        let updated = batch[ROW_LAST_UPDATED_AT_VERSION].as_primitive::<UInt64Type>();
        for row in 0..batch.num_rows() {
            let payload = if payloads.is_null(row) {
                None
            } else {
                Some(payloads.value(row).to_vec())
            };
            let prev = out.insert(
                ids.value(row),
                (
                    labels.value(row).to_string(),
                    payload,
                    rids.value(row),
                    created.value(row),
                    updated.value(row),
                ),
            );
            assert!(prev.is_none(), "duplicate blob row id {}", ids.value(row));
        }
    }
    out
}

#[tokio::test]
async fn test_update_staging_blob_v2_srid_zero_untouched_carriers() {
    let dir = TempStrDir::default();
    std::fs::create_dir_all(format!("{}/external/objects", dir.as_str())).unwrap();
    let dataset_uri = format!("{}/dataset", dir.as_str());
    let ext_12_path = format!("{}/external/objects/ext-12.bin", dir.as_str());
    let ext_14_path = format!("{}/external/objects/ext-14.bin", dir.as_str());
    let ext_14_new_path = format!("{}/external/objects/ext-14-new.bin", dir.as_str());
    std::fs::write(&ext_12_path, b"external-blob-12").unwrap();
    std::fs::write(&ext_14_path, b"xxSLICEyy").unwrap();
    std::fs::write(&ext_14_new_path, b"updated-external-blob-14").unwrap();
    let ext_12_uri = format!("file://{ext_12_path}");
    let ext_14_uri = format!("file://{ext_14_path}");
    let ext_14_new_uri = format!("file://{ext_14_new_path}");

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
        blob_field("payload", true),
    ]));
    let ext_base_uri = format!("file://{}/external", dir.as_str());
    let mut batches = Vec::new();
    for f in 0..4_i64 {
        let mut blobs = BlobArrayBuilder::new(4);
        let mut ids = Vec::new();
        let mut labels = Vec::new();
        for r in 0..4_i64 {
            let k = f * 4 + r;
            ids.push(k);
            labels.push(format!("lbl-{k}"));
            if k % 5 == 0 {
                blobs.push_null().unwrap();
            } else {
                blobs.push_bytes(format!("blob-{k}").as_bytes()).unwrap();
            }
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(labels)),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        batches.push(Ok(batch));
    }
    let _ = Dataset::write(
        RecordBatchIterator::new(batches, schema.clone()),
        &dataset_uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 4,
            mode: WriteMode::Create,
            initial_bases: Some(vec![BasePath::new(
                1,
                ext_base_uri.clone(),
                Some("external".to_string()),
                false,
            )]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Reopen with explicit external base grant, spill all initial fragments (which also sets
    // spill_row_lineage=true and inline_max_bytes=0 so subsequent updates spill their carriers),
    // then seed external blob v2 references on id = 12 (full URI) and id = 14 (range slice).
    let mut ds = DatasetBuilder::from_uri(&dataset_uri)
        .with_base_store_params(&ext_base_uri, ObjectStoreParams::default())
        .load()
        .await
        .unwrap();
    assert_eq!(ds.manifest.fragments.len(), 4);
    let _ = force_spill_all_fragments(&mut ds).await;

    let ds = UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 12")
        .unwrap()
        .set("payload", &format!("named_struct('uri', '{ext_12_uri}')"))
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    let ds = UpdateBuilder::new(ds)
        .update_where("id = 14")
        .unwrap()
        .set(
            "payload",
            &format!("named_struct('uri', '{ext_14_uri}', 'position', 2, 'size', 5)"),
        )
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    let mut carriers = BTreeMap::new();
    for frag in ds.manifest.fragments.iter() {
        assert!(matches!(frag.row_id_meta, Some(RowIdMeta::Column)));
        assert!(matches!(
            frag.created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        ));
        let mut files = BTreeSet::new();
        for fid in [ROW_ID_FIELD_ID, ROW_CREATED_AT_VERSION_FIELD_ID] {
            if let Some(df) = frag.row_lineage_file(fid).unwrap() {
                files.insert(df.path.clone());
            }
        }
        assert!(!files.is_empty());
        carriers.insert(frag.id, files.into_iter().collect::<Vec<_>>());
    }
    let before = read_all_blob_rows_with_lineage(&ds).await;
    assert_eq!(before.len(), 16);
    assert_eq!(
        before[&12].1.as_deref(),
        Some(b"external-blob-12".as_slice())
    );
    assert_eq!(before[&14].1.as_deref(), Some(b"SLICE".as_slice()));

    // 1. Update non-blob column `label` on both an external-ref row (id=12) and inline row (id=13).
    let tracker = Arc::new(IOTracker::default());
    let tracked_ds = Arc::new(
        DatasetBuilder::from_uri(&dataset_uri)
            .with_session(Arc::new(Session::default()))
            .with_store_params(ObjectStoreParams {
                object_store_wrapper: Some(tracker.clone()),
                ..Default::default()
            })
            .with_base_store_params(&ext_base_uri, ObjectStoreParams::default())
            .load()
            .await
            .unwrap(),
    );
    let _ = tracker.incremental_stats();
    let res1 = UpdateBuilder::new(tracked_ds)
        .update_where("id IN (12, 13)")
        .unwrap()
        .set("label", "concat('updated-', cast(id as string))")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let stats1 = tracker.incremental_stats();
    assert_eq!(res1.rows_updated, 2);
    let tx1 = res1.new_dataset.read_transaction().await.unwrap().unwrap();
    let touched1: BTreeSet<u64> = match tx1.operation {
        Operation::Update {
            updated_fragments,
            removed_fragment_ids,
            ..
        } => updated_fragments
            .iter()
            .map(|f| f.id)
            .chain(removed_fragment_ids)
            .collect(),
        _ => unreachable!(),
    };
    assert_touched_and_untouched_staging_io(
        &stats1.requests,
        &carriers,
        &touched1,
        true,
        true,
        "blob v2 SRID non-blob update (inline + external refs)",
    );

    // 2. Update the blob column itself on id = 14 to a new external blob reference.
    let tracker2 = Arc::new(IOTracker::default());
    let tracked_ds2 = Arc::new(
        DatasetBuilder::from_uri(&dataset_uri)
            .with_session(Arc::new(Session::default()))
            .with_store_params(ObjectStoreParams {
                object_store_wrapper: Some(tracker2.clone()),
                ..Default::default()
            })
            .with_base_store_params(&ext_base_uri, ObjectStoreParams::default())
            .load()
            .await
            .unwrap(),
    );
    let _ = tracker2.incremental_stats();
    let res2 = UpdateBuilder::new(tracked_ds2)
        .update_where("id = 14")
        .unwrap()
        .set(
            "payload",
            &format!("named_struct('uri', '{ext_14_new_uri}')"),
        )
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let stats2 = tracker2.incremental_stats();
    assert_eq!(res2.rows_updated, 1);
    let tx2 = res2.new_dataset.read_transaction().await.unwrap().unwrap();
    let touched2: BTreeSet<u64> = match tx2.operation {
        Operation::Update {
            updated_fragments,
            removed_fragment_ids,
            ..
        } => updated_fragments
            .iter()
            .map(|f| f.id)
            .chain(removed_fragment_ids)
            .collect(),
        _ => unreachable!(),
    };
    assert_touched_and_untouched_staging_io(
        &stats2.requests,
        &carriers,
        &touched2,
        true,
        true,
        "blob v2 SRID external blob column reassignment",
    );

    // Verify ALL 16 rows preserve stable `_rowid` and `_row_created_at_version`,
    // advance `_row_last_updated_at_version` accurately, and retain inline + external blobs.
    let after = read_all_blob_rows_with_lineage(&res2.new_dataset).await;
    assert_eq!(after.len(), before.len());
    let v1 = res1.new_dataset.version().version;
    let v2 = res2.new_dataset.version().version;
    let mut seen_rids = BTreeSet::new();
    for (id, (old_label, old_payload, old_rid, old_created, old_updated)) in &before {
        let (new_label, new_payload, new_rid, new_created, new_updated) = &after[id];
        assert!(
            seen_rids.insert(*new_rid),
            "duplicate stable row id {new_rid}"
        );
        assert_eq!(
            *new_rid, *old_rid,
            "stable row id changed for blob row {id}"
        );
        assert_eq!(
            *new_created, *old_created,
            "created_at version changed for blob row {id}"
        );
        match *id {
            12 => {
                assert_eq!(new_label, "updated-12");
                assert_eq!(new_payload.as_deref(), Some(b"external-blob-12".as_slice()));
                assert_eq!(*new_updated, v1);
            }
            13 => {
                assert_eq!(new_label, "updated-13");
                assert_eq!(new_payload.as_deref(), Some(b"blob-13".as_slice()));
                assert_eq!(*new_updated, v1);
            }
            14 => {
                assert_eq!(new_label, old_label);
                assert_eq!(
                    new_payload.as_deref(),
                    Some(b"updated-external-blob-14".as_slice())
                );
                assert_eq!(*new_updated, v2);
            }
            _ => {
                assert_eq!(new_label, old_label);
                assert_eq!(new_payload, old_payload);
                assert_eq!(*new_updated, *old_updated);
            }
        }
    }
}

#[tokio::test]
async fn test_update_staging_btree_indexed_legacy_v1_srid_regression() {
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(0..30)),
            Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                "foo", 30,
            ))),
        ],
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 10,
            data_storage_version: Some(LanceFileVersion::Legacy),
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["id"],
        IndexType::Scalar,
        None,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        false,
    )
    .await
    .unwrap();

    // Must preserve Legacy V1 staging path without panicking in scalar_indexed_scan -> take.rs:688.
    let res = UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 15")
        .unwrap()
        .set("name", "'bar'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(res.rows_updated, 1);
    let updated = res
        .new_dataset
        .scan()
        .filter("id = 15")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(updated["name"].as_string::<i32>().value(0), "bar");
}

#[tokio::test]
async fn test_update_staging_empty_scan_schema_and_post_write_cleanup_on_corrupt_carrier() {
    let dir = TempStrDir::default();
    // 1. Empty scan_schema (single column, assigned whole) on V2 SRID.
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "j",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..10))],
    )
    .unwrap();
    let ds = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 5,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let res = UpdateBuilder::new(ds)
        .update_where("j >= 7")
        .unwrap()
        .set("j", "42")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    assert_eq!(res.rows_updated, 3);
    assert_eq!(
        res.new_dataset
            .count_rows(Some("j = 42".to_string()))
            .await
            .unwrap(),
        3
    );

    // 2. Post-write carrier corruption must fail closed with the specific missing-carrier error,
    // after actually writing the new data file(s), and then clean up every newly written orphan.
    let corrupt_dir = TempStrDir::default();
    let (ds, carriers) = make_spilled_srid_dataset(corrupt_dir.as_str(), 3, 10).await;
    let last_frag_id = ds.manifest.fragments.last().unwrap().id;
    let data_dir = std::path::Path::new(corrupt_dir.as_str()).join("data");
    let deleted_carriers = carriers[&last_frag_id].clone();
    for carrier_path in &deleted_carriers {
        std::fs::remove_file(data_dir.join(carrier_path)).unwrap();
    }
    let files_before: BTreeSet<String> = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();

    // Open fresh tracked session so carrier load hits disk after new_fragments are written.
    let (fresh, tracker) =
        open_tracked_dataset(corrupt_dir.as_str(), Arc::new(Session::default())).await;
    let _ = tracker.incremental_stats();
    let err = UpdateBuilder::new(fresh)
        .update_where("i = 25")
        .unwrap()
        .set("j", "999")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap_err();
    let stats = tracker.incremental_stats();
    let err_msg = err.to_string();
    assert!(
        deleted_carriers.iter().any(|p| err_msg.contains(p)),
        "expected error naming deleted carrier {deleted_carriers:?}, got: {err_msg}"
    );
    assert!(
        err_msg.contains("Not found")
            || err_msg.contains("not found")
            || err_msg.contains("No such file"),
        "expected missing-file error, got: {err_msg}"
    );
    assert!(
        !stats
            .requests
            .iter()
            .any(|r| r.path.as_ref().contains("_transactions/")),
        "post-write staging failure must abort before writing a transaction"
    );

    // Prove write_fragments actually wrote new data file(s) before carrier loading failed,
    // and that cleanup_data_fragments deleted every one of those newly written files.
    let written_new_data_files: BTreeSet<String> = stats
        .requests
        .iter()
        .filter(|r| is_write_method(r.method) && r.path.as_ref().contains("data/"))
        .filter_map(|r| r.path.as_ref().rsplit('/').next().map(str::to_string))
        .filter(|name| name.ends_with(".lance") && !files_before.contains(name))
        .collect();
    assert!(
        !written_new_data_files.is_empty(),
        "expected staging to write at least one new data/*.lance file before failing; requests={:?}",
        stats.requests
    );
    let deleted_data_files: BTreeSet<String> = stats
        .requests
        .iter()
        .filter(|r| r.method == "delete" && r.path.as_ref().contains("data/"))
        .filter_map(|r| r.path.as_ref().rsplit('/').next().map(str::to_string))
        .collect();
    for new_file in &written_new_data_files {
        assert!(
            deleted_data_files.contains(new_file),
            "cleanup_data_fragments did not delete newly written orphan {new_file}; deleted={deleted_data_files:?}"
        );
    }

    let files_after: BTreeSet<String> = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        files_after, files_before,
        "post-write lineage failure leaked orphan data files"
    );
}

#[test]
fn gather_carried_lineage_rejects_duplicate_stable_row_ids_across_paths() {
    // 1. Duplicate within one pending buffer (exact [7, 7, 9] counterexample):
    // must fail closed before RowIdSequence::from could silently rewrite [7, 7, 9] -> [7, 8, 9].
    let mut loaded = HashMap::new();
    loaded.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(0..10)),
            created_at: None,
        },
    );
    loaded.insert(
        1,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(0..10)),
            created_at: None,
        },
    );
    let mut captured_pending = CapturedRowAddrs::default();
    captured_pending.capture(&[addr(0, 7), addr(1, 7), addr(1, 9)]);
    let err = gather_carried_lineage(&captured_pending, &loaded, false)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("Duplicate live stable row ID"),
        "expected duplicate live stable row ID error (pending path), got: {err}"
    );

    // 2. Duplicate across a 64K pending flush boundary (non-Range bitmap segment).
    let total_rows = PENDING_ROW_ID_FLUSH_LEN + 64;
    let frag0_bitmap: Vec<u64> = (0..(total_rows as u64)).map(|i| i * 2).collect();
    let frag0_seq = RowIdSequence::from(frag0_bitmap.as_slice());
    assert!(matches!(
        frag0_seq.segments(),
        [U64Segment::RangeWithBitmap { .. }]
    ));
    let mut loaded_flush = HashMap::new();
    loaded_flush.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(frag0_seq),
            created_at: None,
        },
    );
    loaded_flush.insert(
        1,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from([0u64, 10, 42].as_slice())),
            created_at: None,
        },
    );
    let mut captured_flush = CapturedRowAddrs::default();
    let mut addrs: Vec<u64> = (0..total_rows).map(|o| addr(0, o as u32)).collect();
    addrs.push(addr(1, 2)); // row_id 42 was already flushed before the 64K boundary
    captured_flush.capture(&addrs);
    let err_flush = gather_carried_lineage(&captured_flush, &loaded_flush, false)
        .unwrap_err()
        .to_string();
    assert!(
        err_flush.contains("Duplicate live stable row ID 42"),
        "expected cross-flush duplicate error, got: {err_flush}"
    );

    // 3. Duplicate across direct Range (>= DIRECT_RANGE_MIN_LEN) runs and Range vs pending.
    let direct_len = (DIRECT_RANGE_MIN_LEN + 100) as u64;
    let overlap_start = direct_len - 50;
    let mut loaded_direct = HashMap::new();
    loaded_direct.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(100..(100 + direct_len + 100))),
            created_at: None,
        },
    );
    loaded_direct.insert(
        1,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(
                (100 + overlap_start)..(100 + overlap_start + direct_len + 100),
            )),
            created_at: None,
        },
    );
    // Direct range followed by overlapping direct range.
    let mut cap_direct_direct = CapturedRowAddrs::default();
    let dd_addrs: Vec<u64> = (0..direct_len as u32)
        .map(|o| addr(0, o))
        .chain((0..direct_len as u32).map(|o| addr(1, o)))
        .collect();
    cap_direct_direct.capture(&dd_addrs);
    let err_dd = gather_carried_lineage(&cap_direct_direct, &loaded_direct, false)
        .unwrap_err()
        .to_string();
    assert!(
        err_dd.contains("Duplicate live stable row ID"),
        "expected direct-range overlap error, got: {err_dd}"
    );

    // Pending short range (5 rows) followed by overlapping direct range (>= DIRECT_RANGE_MIN_LEN).
    let mut cap_pending_direct = CapturedRowAddrs::default();
    let pd_addrs: Vec<u64> = (0..5)
        .map(|o| addr(1, o))
        .chain((0..direct_len as u32).map(|o| addr(0, o)))
        .collect();
    cap_pending_direct.capture(&pd_addrs);
    let err_pd = gather_carried_lineage(&cap_pending_direct, &loaded_direct, false)
        .unwrap_err()
        .to_string();
    assert!(
        err_pd.contains("Duplicate live stable row ID"),
        "expected pending-then-direct overlap error, got: {err_pd}"
    );
}

#[test]
fn gather_carried_lineage_keeps_gapped_and_widely_separated_runs_under_inline_limit() {
    let base: u64 = 1 << 21;

    // 1. Closely spaced runs (Xuanwo's 64 of every 65 rows across 1,048,576 selected rows):
    // small 1-ID gaps stay buffered in pending so holes compact to ~36 KiB (< 200 KiB limit).
    let num_groups_64: u32 = 16_384; // 16,384 * 64 = 1,048,576 selected rows
    let total_frag_64 = u64::from(num_groups_64) * 65;
    let mut loaded_64 = HashMap::new();
    loaded_64.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + total_frag_64))),
            created_at: None,
        },
    );
    let mut captured_64 = CapturedRowAddrs::default();
    let mut batch = Vec::with_capacity(64);
    for g in 0..num_groups_64 {
        batch.clear();
        let start = g * 65;
        for off in start..(start + 64) {
            batch.push(addr(0, off));
        }
        captured_64.capture(&batch);
    }
    assert_eq!(captured_64.row_count(), 1_048_576);
    let (gathered_64, _) = gather_carried_lineage(&captured_64, &loaded_64, false).unwrap();
    assert_eq!(gathered_64.len(), 1_048_576);
    let bytes_64 = write_row_ids(&gathered_64).len();
    assert!(
        bytes_64 < 64 * 1024,
        "expected compact hole encoding for 64-of-65 (< 64 KiB), got {bytes_64} bytes"
    );
    assert_eq!(gathered_64.iter().next(), Some(base));
    assert_eq!(gathered_64.iter().nth(63), Some(base + 63));
    assert_eq!(gathered_64.iter().nth(64), Some(base + 65));
    assert_eq!(
        gathered_64.iter().last(),
        Some(base + u64::from(num_groups_64 - 1) * 65 + 63)
    );

    // 2. Widely separated runs (4,096 of every 16,384 rows across 1,048,576 selected rows):
    // wide 12,288-ID gaps flush pending so each 4,096-row run stays a 14-byte Range (~3.5 KiB
    // instead of ~330 KiB of bitmaps).
    let num_groups_4k: u32 = 256; // 256 * 4,096 = 1,048,576 selected rows
    let total_frag_4k = u64::from(num_groups_4k) * 16_384;
    let mut loaded_4k = HashMap::new();
    loaded_4k.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + total_frag_4k))),
            created_at: None,
        },
    );
    let mut captured_4k = CapturedRowAddrs::default();
    for g in 0..num_groups_4k {
        let start = g * 16_384;
        let run_addrs: Vec<u64> = (start..(start + 4_096)).map(|o| addr(0, o)).collect();
        captured_4k.capture(&run_addrs);
    }
    assert_eq!(captured_4k.row_count(), 1_048_576);
    let (gathered_4k, _) = gather_carried_lineage(&captured_4k, &loaded_4k, false).unwrap();
    assert_eq!(gathered_4k.len(), 1_048_576);
    let bytes_4k = write_row_ids(&gathered_4k).len();
    assert!(
        bytes_4k < 8 * 1024,
        "expected compact Range encoding for 4096-of-16384 (< 8 KiB), got {bytes_4k} bytes"
    );
    assert!(
        gathered_4k
            .segments()
            .iter()
            .all(|s| matches!(s, U64Segment::Range(_))),
        "expected all Range segments for widely separated 4K runs"
    );
    assert_eq!(gathered_4k.iter().next(), Some(base));
    assert_eq!(gathered_4k.iter().nth(4_095), Some(base + 4_095));
    assert_eq!(gathered_4k.iter().nth(4_096), Some(base + 16_384));
    assert_eq!(
        gathered_4k.iter().last(),
        Some(base + u64::from(num_groups_4k - 1) * 16_384 + 4_095)
    );

    // 3. Medium-stride runs (128 of every 256 rows across 1,048,576 selected rows):
    // bitmap cost includes both selected and gap bits (~262 KiB > 200 KiB), so exact wire-size
    // selection picks disjoint Range segments (~114 KiB < 200 KiB inline limit).
    let num_groups_128: u32 = 8_192; // 8,192 * 128 = 1,048,576 selected rows
    let total_frag_128 = u64::from(num_groups_128) * 256;
    let mut loaded_128 = HashMap::new();
    loaded_128.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + total_frag_128))),
            created_at: None,
        },
    );
    let mut captured_128 = CapturedRowAddrs::default();
    let mut batch_128 = Vec::with_capacity(128);
    for g in 0..num_groups_128 {
        batch_128.clear();
        let start = g * 256;
        for off in start..(start + 128) {
            batch_128.push(addr(0, off));
        }
        captured_128.capture(&batch_128);
    }
    assert_eq!(captured_128.row_count(), 1_048_576);
    let (gathered_128, _) = gather_carried_lineage(&captured_128, &loaded_128, false).unwrap();
    assert_eq!(gathered_128.len(), 1_048_576);
    let bytes_128 = write_row_ids(&gathered_128).len();
    assert!(
        bytes_128 < 128 * 1024,
        "expected compact Range encoding for 128-of-256 (< 128 KiB, below 200 KiB inline limit), got {bytes_128} bytes"
    );
    assert_eq!(gathered_128.iter().next(), Some(base));
    assert_eq!(gathered_128.iter().nth(127), Some(base + 127));
    assert_eq!(gathered_128.iter().nth(128), Some(base + 256));
    assert_eq!(
        gathered_128.iter().last(),
        Some(base + u64::from(num_groups_128 - 1) * 256 + 127)
    );

    // 4. Mixed shifted-boundary pattern (initial 8,192 consecutive IDs followed by 127 groups
    // spaced 65,536 apart, each having 4,096 consecutive IDs + 128 runs of 32-of-33 = 1,048,576
    // selected rows): splitting at large gaps keeps each gapped half-batch compact (~36 KiB << 200 KiB).
    let num_mixed_groups: u32 = 127;
    let total_frag_mixed = 8_192 + u64::from(num_mixed_groups) * 65_536;
    let mut loaded_mixed = HashMap::new();
    loaded_mixed.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + total_frag_mixed))),
            created_at: None,
        },
    );
    let mut captured_mixed = CapturedRowAddrs::default();
    let initial_8k: Vec<u64> = (0..8_192u32).map(|o| addr(0, o)).collect();
    captured_mixed.capture(&initial_8k);
    for i in 0..num_mixed_groups {
        let a = 8_192 + i * 65_536;
        let contig: Vec<u64> = (a..(a + 4_096)).map(|o| addr(0, o)).collect();
        captured_mixed.capture(&contig);
        let mut gapped = Vec::with_capacity(4_096);
        for k in 0..128u32 {
            let start = a + 4_097 + 33 * k;
            for off in start..(start + 32) {
                gapped.push(addr(0, off));
            }
        }
        captured_mixed.capture(&gapped);
    }
    assert_eq!(captured_mixed.row_count(), 1_048_576);
    let (gathered_mixed, _) =
        gather_carried_lineage(&captured_mixed, &loaded_mixed, false).unwrap();
    assert_eq!(gathered_mixed.len(), 1_048_576);
    let bytes_mixed = write_row_ids(&gathered_mixed).len();
    assert!(
        bytes_mixed < 64 * 1024,
        "expected gap-split compact encoding for mixed shifted-boundary pattern (< 64 KiB, well below 200 KiB), got {bytes_mixed} bytes"
    );
    assert_eq!(gathered_mixed.iter().next(), Some(base));
    assert_eq!(gathered_mixed.iter().nth(12_287), Some(base + 12_287));
    assert_eq!(
        gathered_mixed.iter().nth(12_288),
        Some(base + 8_192 + 4_097)
    );
    assert_eq!(
        gathered_mixed.iter().last(),
        Some(base + 8_192 + (u64::from(num_mixed_groups) - 1) * 65_536 + 4_097 + 33 * 127 + 31)
    );

    // 5. Sparse isolated rows (1 of every 10,000 rows, 1,000 rows): stays buffered in a single
    // SortedArray instead of emitting 1,000 individual 14-byte Range segments.
    let mut loaded_sparse = HashMap::new();
    loaded_sparse.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + 10_000_000))),
            created_at: None,
        },
    );
    let mut captured_sparse = CapturedRowAddrs::default();
    let sparse_addrs: Vec<u64> = (0..1_000u32).map(|k| addr(0, k * 10_000)).collect();
    captured_sparse.capture(&sparse_addrs);
    let (gathered_sparse, _) =
        gather_carried_lineage(&captured_sparse, &loaded_sparse, false).unwrap();
    assert_eq!(gathered_sparse.len(), 1_000);
    assert!(
        matches!(gathered_sparse.segments(), [U64Segment::SortedArray(_)]),
        "expected single SortedArray for 1-of-10000 sparse selection, got {:?}",
        gathered_sparse.segments()
    );

    // 4. Out-of-order 4,096-row runs across two fragments stay two compact Ranges (~28 B)
    // instead of falling back to an unsorted Array (~32 KiB).
    let mut loaded_ooo = HashMap::new();
    loaded_ooo.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + 4_096))),
            created_at: None,
        },
    );
    loaded_ooo.insert(
        1,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from((base + 1_000_000)..(base + 1_004_096))),
            created_at: None,
        },
    );
    let mut captured_ooo = CapturedRowAddrs::default();
    let ooo_addrs: Vec<u64> = (0..4_096u32)
        .map(|o| addr(1, o))
        .chain((0..4_096u32).map(|o| addr(0, o)))
        .collect();
    captured_ooo.capture(&ooo_addrs);
    let (gathered_ooo, _) = gather_carried_lineage(&captured_ooo, &loaded_ooo, false).unwrap();
    assert_eq!(gathered_ooo.len(), 8_192);
    assert!(
        matches!(
            gathered_ooo.segments(),
            [U64Segment::Range(_), U64Segment::Range(_)]
        ),
        "expected two Range segments for out-of-order 4K runs, got {:?}",
        gathered_ooo.segments()
    );
    assert!(write_row_ids(&gathered_ooo).len() < 64);

    // 7. Out-of-order gapped fragments with singleton reversal boundaries (256 fragments,
    // fragment f assigned IDs starting at 2^21 + (f ^ 1) * 8,192, selecting offset 0 then
    // 2..4,097 = 1,048,576 rows): flushing sorted `pending` on reversal keeps each fragment
    // a compact RangeWithHoles (~7 KiB total vs ~2.1 MB unsorted Array).
    let mut loaded_ooo_gapped = HashMap::new();
    let mut captured_ooo_gapped = CapturedRowAddrs::default();
    for f in 0..256u32 {
        let frag_base = base + u64::from(f ^ 1) * 8_192;
        loaded_ooo_gapped.insert(
            f,
            LoadedFragmentLineage {
                row_ids: Arc::new(RowIdSequence::from(frag_base..(frag_base + 4_097))),
                created_at: None,
            },
        );
        let mut addrs = Vec::with_capacity(4_096);
        addrs.push(addr(f, 0));
        addrs.extend((2..4_097u32).map(|o| addr(f, o)));
        captured_ooo_gapped.capture(&addrs);
    }
    assert_eq!(captured_ooo_gapped.row_count(), 1_048_576);
    let (gathered_ooo_gapped, _) =
        gather_carried_lineage(&captured_ooo_gapped, &loaded_ooo_gapped, false).unwrap();
    assert_eq!(gathered_ooo_gapped.len(), 1_048_576);
    let bytes_ooo_gapped = write_row_ids(&gathered_ooo_gapped).len();
    assert!(
        bytes_ooo_gapped < 16 * 1024,
        "expected compact sorted segments across singleton reversals (< 16 KiB), got {bytes_ooo_gapped} bytes"
    );
    assert_eq!(gathered_ooo_gapped.iter().next(), Some(base + 8_192));
    assert_eq!(gathered_ooo_gapped.iter().nth(1), Some(base + 8_194));
    assert_eq!(gathered_ooo_gapped.iter().nth(4_096), Some(base));

    // 8. Genuinely unordered IDs (descending singletons, 1,000 rows) batch into a single Array.
    let mut loaded_desc = HashMap::new();
    loaded_desc.insert(
        0,
        LoadedFragmentLineage {
            row_ids: Arc::new(RowIdSequence::from(base..(base + 1_000))),
            created_at: None,
        },
    );
    let mut captured_desc = CapturedRowAddrs::default();
    let desc_addrs: Vec<u64> = (0..1_000u32).rev().map(|o| addr(0, o)).collect();
    captured_desc.capture(&desc_addrs);
    let (gathered_desc, _) = gather_carried_lineage(&captured_desc, &loaded_desc, false).unwrap();
    assert_eq!(gathered_desc.len(), 1_000);
    assert!(
        matches!(gathered_desc.segments(), [U64Segment::Array(_)]),
        "expected single Array segment for genuinely unordered IDs, got {:?}",
        gathered_desc.segments()
    );
}

#[rstest]
#[case::duplicate_live(false)]
#[case::deleted_old_copy(true)]
#[tokio::test]
async fn test_update_staging_duplicate_live_row_ids_rejected_and_deleted_old_copy_preserved(
    #[case] deleted_old: bool,
) {
    let dir = TempStrDir::default();
    let (mut ds, _carriers) = make_spilled_srid_dataset(dir.as_str(), 2, 10).await;
    if deleted_old {
        // Delete row i = 7 in fragment 0 so only fragment 1's copy of row ID 7 is live.
        ds.delete("i = 7").await.unwrap();
    }

    // Reproduce the accepted `Operation::Merge` overlapping-lineage fixture from
    // `dataset::rowids::resolve::tests::all_fragment_candidates_validate_live_copies`:
    // fragment 0 holds row IDs 0..10; overwrite fragment 1's row IDs with 0..10 too.
    let mut fragments = ds.manifest.fragments.as_ref().clone();
    // Strip the previous spilled lineage carrier file(s) from fragment 1 before placing the
    // overlapping lineage carrier so fragment 1 carries a single valid lineage file per field.
    fragments[1]
        .files
        .retain(|file| !file.fields.iter().all(|&fid| fid.get() < 0));
    let dup_lineage = RowLineage {
        row_ids: RowIdSequence::from(0..10),
        created_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
        last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
    };
    place_row_lineage(&ds, &dup_lineage)
        .await
        .unwrap()
        .apply(&mut fragments[1]);
    let merge_tx = Transaction::new_from_version(
        ds.version().version,
        Operation::Merge {
            fragments,
            schema: ds.schema().clone(),
            preserves_nullability: true,
        },
    );
    ds = CommitBuilder::new(Arc::new(ds))
        .execute(merge_tx)
        .await
        .unwrap();
    let version_before = ds.version().version;

    let data_dir = std::path::Path::new(dir.as_str()).join("data");
    let files_before: BTreeSet<String> = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();

    let (tracked_ds, tracker) =
        open_tracked_dataset(dir.as_str(), Arc::new(Session::default())).await;
    let _ = tracker.incremental_stats();

    let res = UpdateBuilder::new(tracked_ds)
        .update_where("i IN (7, 17, 19)")
        .unwrap()
        .set("j", "j + 500")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await;
    let stats = tracker.incremental_stats();

    if deleted_old {
        let out = res.expect("deleted old copy must succeed cleanly");
        assert_eq!(out.rows_updated, 2);
        let after = read_all_rows_with_lineage(&out.new_dataset).await;
        assert!(!after.contains_key(&7));
        assert_eq!(after[&17].0, 517);
        assert_eq!(after[&17].1, 7, "live row 17 must preserve stable row ID 7");
        assert_eq!(after[&17].2, 1);
        assert_eq!(after[&19].0, 519);
        assert_eq!(after[&19].1, 9, "live row 19 must preserve stable row ID 9");
        assert_eq!(after[&19].2, 1);
    } else {
        let err = res.unwrap_err().to_string();
        assert!(
            err.contains("Duplicate live stable row ID"),
            "expected duplicate live stable row ID failure, got: {err}"
        );
        assert!(
            !stats
                .requests
                .iter()
                .any(|r| r.path.as_ref().contains("_transactions/")),
            "duplicate-ID staging failure must abort before committing"
        );
        let written_new_data_files: BTreeSet<String> = stats
            .requests
            .iter()
            .filter(|r| is_write_method(r.method) && r.path.as_ref().contains("data/"))
            .filter_map(|r| r.path.as_ref().rsplit('/').next().map(str::to_string))
            .filter(|name| name.ends_with(".lance") && !files_before.contains(name))
            .collect();
        assert!(
            !written_new_data_files.is_empty(),
            "expected staging to write new data file(s) before failing on duplicate row IDs"
        );
        let deleted_data_files: BTreeSet<String> = stats
            .requests
            .iter()
            .filter(|r| r.method == "delete" && r.path.as_ref().contains("data/"))
            .filter_map(|r| r.path.as_ref().rsplit('/').next().map(str::to_string))
            .collect();
        for new_file in &written_new_data_files {
            assert!(
                deleted_data_files.contains(new_file),
                "cleanup_data_fragments did not delete orphan {new_file}"
            );
        }
        let files_after: BTreeSet<String> = std::fs::read_dir(&data_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            files_after, files_before,
            "duplicate-ID failure leaked orphan data files"
        );
        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(reopened.version().version, version_before);
    }
}
