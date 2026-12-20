// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::Int32Array;
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use lance::dataset::mem_wal::memtable::batch_store::*;
use lance::utils::test::internals::mem_wal::StoredBatchInternals;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier};

fn create_test_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Int32, false),
    ]))
}

fn create_test_batch(num_rows: usize) -> RecordBatch {
    let schema = create_test_schema();
    let ids: Vec<i32> = (0..num_rows as i32).collect();
    let values: Vec<i32> = ids.iter().map(|id| id * 10).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(values)),
        ],
    )
    .unwrap()
}

#[test]
fn test_create_store() {
    let store = BatchStore::with_capacity(10);
    assert_eq!(store.capacity(), 10);
    assert_eq!(store.len(), 0);
    assert!(store.is_empty());
    assert!(!store.is_full());
    assert_eq!(store.remaining_capacity(), 10);
}

#[test]
fn test_append_single() {
    let store = BatchStore::with_capacity(10);
    let batch = create_test_batch(100);

    let (id, row_offset, _size) = store.append(batch).unwrap();
    assert_eq!(id, 0);
    assert_eq!(row_offset, 0); // First batch starts at row 0
    assert_eq!(store.len(), 1);
    assert!(!store.is_empty());
    assert_eq!(store.total_rows(), 100);
}

#[test]
fn test_append_multiple() {
    let store = BatchStore::with_capacity(10);

    let mut expected_row_offset = 0u64;
    for i in 0..5 {
        let num_rows = 10 * (i + 1);
        let batch = create_test_batch(num_rows);
        let (id, row_offset, _size) = store.append(batch).unwrap();
        assert_eq!(id, i);
        assert_eq!(row_offset, expected_row_offset);
        expected_row_offset += num_rows as u64;
    }

    assert_eq!(store.len(), 5);
    assert_eq!(store.total_rows(), 10 + 20 + 30 + 40 + 50);
}

#[test]
fn test_capacity_limit() {
    let store = BatchStore::with_capacity(3);

    store.append(create_test_batch(10)).unwrap();
    store.append(create_test_batch(10)).unwrap();
    store.append(create_test_batch(10)).unwrap();

    assert!(store.is_full());
    assert_eq!(store.remaining_capacity(), 0);

    let result = store.append(create_test_batch(10));
    assert!(result.is_err());
    assert_eq!(result.unwrap_err(), StoreFull);
}

#[test]
fn test_get_batch() {
    let store = BatchStore::with_capacity(10);

    let batch1 = create_test_batch(10);
    let batch2 = create_test_batch(20);

    store.append(batch1).unwrap();
    store.append(batch2).unwrap();

    let retrieved1 = store.get(0).unwrap();
    assert_eq!(retrieved1.num_rows, 10);
    assert_eq!(retrieved1.row_offset, 0);

    let retrieved2 = store.get(1).unwrap();
    assert_eq!(retrieved2.num_rows, 20);
    assert_eq!(retrieved2.row_offset, 10); // After first batch

    // Out of bounds
    assert!(store.get(2).is_none());
    assert!(store.get(100).is_none());
}

#[test]
fn test_iter() {
    let store = BatchStore::with_capacity(10);

    for _ in 0..5 {
        store.append(create_test_batch(10)).unwrap();
    }

    let batches: Vec<_> = store.iter().collect();
    assert_eq!(batches.len(), 5);
}

#[test]
fn test_visibility_filtering() {
    let store = BatchStore::with_capacity(10);

    store.append(create_test_batch(10)).unwrap(); // position 0
    store.append(create_test_batch(10)).unwrap(); // position 1
    store.append(create_test_batch(10)).unwrap(); // position 2
    store.append(create_test_batch(10)).unwrap(); // position 3
    store.append(create_test_batch(10)).unwrap(); // position 4

    // A count of N exposes the prefix [0, N).
    assert_eq!(store.visible_batch_positions(3), vec![0, 1, 2]);
    assert_eq!(store.visible_batch_positions(5), vec![0, 1, 2, 3, 4]);

    // A count of 0 exposes nothing. Under the old inclusive cursor this
    // case was indistinguishable from "batch 0 is visible", so every
    // memtable leaked its first batch before it was indexed or durable.
    assert!(store.visible_batch_positions(0).is_empty());

    // Beyond the committed range, clamp.
    assert_eq!(store.visible_batch_positions(99), vec![0, 1, 2, 3, 4]);
}

/// The zero of the visibility cursor must be unambiguous.
///
/// `BatchStore::append` publishes `committed_len` on the put path, under the
/// state lock, *before* the WAL flush that indexes the batch is even
/// triggered — and that flush is a ~100ms S3 PUT on another task. So batch 0
/// sits committed and readable for a full round-trip before it is indexed or
/// durable. As an inclusive position, a cursor of 0 meant both "nothing is
/// visible" and "batch 0 is visible", so every read arm backed by the batch
/// store served that batch while the index-backed arms did not — the tiers
/// actively disagreed. An exclusive count makes the state inexpressible.
#[test]
fn test_zero_cursor_hides_the_committed_but_unindexed_prefix() {
    let store = BatchStore::with_capacity(4);
    store.append(create_test_batch(10)).unwrap();
    store.append(create_test_batch(10)).unwrap();

    // Committed, but nothing indexed yet: every visibility query must agree
    // that there is nothing to read.
    assert!(store.visible_batches(0).is_empty());
    assert!(store.visible_batch_positions(0).is_empty());
    assert!(store.visible_record_batches(0).is_empty());
    assert!(store.visible_batches_with_offsets(0).is_empty());
    assert!(!store.is_batch_visible(0, 0));
    assert_eq!(store.max_visible_row(0), None);

    // The batches are there — they are simply not yet published.
    assert_eq!(store.len(), 2);

    // Indexing batch 0 publishes exactly batch 0.
    assert_eq!(store.visible_batches(1).len(), 1);
    assert!(store.is_batch_visible(0, 1));
    assert!(!store.is_batch_visible(1, 1));
    assert_eq!(store.max_visible_row(1), Some(9));
}

#[test]
fn test_is_batch_visible() {
    let store = BatchStore::with_capacity(10);

    store.append(create_test_batch(10)).unwrap(); // position 0
    store.append(create_test_batch(10)).unwrap(); // position 1
    store.append(create_test_batch(10)).unwrap(); // position 2

    // A count of 0 means *nothing* is visible — including batch 0. As an
    // inclusive position this case was indistinguishable from "batch 0 is
    // visible", so a batch that was committed to the store but not yet
    // indexed or WAL-durable was readable for a full PUT round-trip.
    assert!(!store.is_batch_visible(0, 0));

    // Batch i is visible once the count exceeds i.
    assert!(store.is_batch_visible(0, 1));
    assert!(store.is_batch_visible(0, 2));
    assert!(!store.is_batch_visible(2, 1));
    assert!(!store.is_batch_visible(2, 2));
    assert!(store.is_batch_visible(2, 3));

    // Batch 3 doesn't exist
    assert!(!store.is_batch_visible(3, 10));
}

#[test]
fn test_max_visible_row() {
    // (1) Empty store: no rows are visible at any count.
    let store = BatchStore::with_capacity(10);
    assert_eq!(store.max_visible_row(0), None);
    assert_eq!(store.max_visible_row(100), None);

    // Three batches → rows [0,10) [10,30) [30,60); row_offsets 0, 10, 30.
    store.append(create_test_batch(10)).unwrap(); // position 0
    store.append(create_test_batch(20)).unwrap(); // position 1
    store.append(create_test_batch(30)).unwrap(); // position 2

    // (2) A count of 0 means nothing is visible — not "batch 0 is visible".
    assert_eq!(store.max_visible_row(0), None);

    // (3) A count of N yields the inclusive last row of the prefix [0, N).
    assert_eq!(store.max_visible_row(1), Some(9)); // batch 0: 0..10
    assert_eq!(store.max_visible_row(2), Some(29)); // + batch 1: 10..30
    assert_eq!(store.max_visible_row(3), Some(59)); // + batch 2: 30..60

    // (4) A count beyond the committed range clamps to the last batch.
    assert_eq!(store.max_visible_row(100), Some(59));

    // (5) An empty leading batch contributes no rows, so a prefix covering
    // only it still yields None, while a later non-empty batch is reported.
    let store = BatchStore::with_capacity(10);
    store.append(create_test_batch(0)).unwrap(); // position 0: rows [0,0)
    store.append(create_test_batch(5)).unwrap(); // position 1: rows [0,5)
    assert_eq!(store.max_visible_row(1), None); // empty prefix → no rows
    assert_eq!(store.max_visible_row(2), Some(4)); // through batch 1
}

#[test]
fn test_recommended_capacity() {
    // 64MB memtable, 64KB avg batch = 1024 batches * 1.2 = ~1228
    let cap = BatchStore::recommended_capacity(64 * 1024 * 1024);
    assert!(
        (1200..=1300).contains(&cap),
        "capacity should be around 1200, got {}",
        cap
    );

    // Very small memtable should get minimum capacity
    let cap = BatchStore::recommended_capacity(1024);
    assert_eq!(cap, 16); // minimum
}

#[test]
fn test_estimated_size_is_slice_aware() {
    // A batch that is a zero-copy slice of a larger parent must contribute
    // only its own window to the estimate, not the whole shared buffer.
    // `get_array_memory_size` counts every buffer's full capacity regardless
    // of offset/length, so N slices tiling one parent each report the
    // parent's size and inflate the memtable estimate ~N×, tripping the
    // flush threshold far below the configured size.
    let chunk = 1_000;
    let num_slices = 100;
    let parent = create_test_batch(chunk * num_slices);

    // One window vs an equivalently-sized owned batch should track each
    // other; the buggy per-slice estimate would be ~num_slices× larger.
    let slice_est = StoredBatch::estimate_batch_size(&parent.slice(0, chunk));
    let owned_est = StoredBatch::estimate_batch_size(&create_test_batch(chunk));
    assert!(
        slice_est <= owned_est * 2,
        "slice estimate {slice_est} should track its own window (~{owned_est}), not the parent"
    );

    // End-to-end: tiling the parent with zero-copy slices must not multiply
    // the store's running estimate. Track what the old full-buffer behavior
    // would have summed to for contrast.
    let store = BatchStore::with_capacity(num_slices);
    let mut over_counting_sum = 0usize;
    for k in 0..num_slices {
        let s = parent.slice(k * chunk, chunk);
        over_counting_sum += s
            .columns()
            .iter()
            .map(|col| col.get_array_memory_size())
            .sum::<usize>()
            + std::mem::size_of::<RecordBatch>();
        store.append(s).unwrap();
    }

    // Two non-nullable Int32 columns → exactly 4 bytes/row/col of payload.
    let payload_bytes = num_slices * chunk * 2 * std::mem::size_of::<i32>();
    let estimated = store.row_bytes();
    assert!(
        estimated >= payload_bytes,
        "estimate {estimated} should cover the actual payload {payload_bytes}"
    );
    // The old behavior over-counts by ~num_slices×; the fix must be far
    // below it (generous 10× margin against struct/alignment overhead).
    assert!(
        estimated * 10 < over_counting_sum,
        "estimate {estimated} should be far below the over-counting sum {over_counting_sum}"
    );
}

/// `row_bytes` and `retained_bytes` answer different questions about the
/// same slices, and a memory ceiling needs the second one.
#[test]
fn test_retained_bytes_counts_pinned_parents_once() {
    let chunk = 100_000;

    // Sixteen one-row slices, each off its own parent. The windows are
    // trivial, but every parent stays alive in full for as long as the
    // store does — this is the shape that lets a window-based ledger admit
    // an unbounded footprint.
    let distinct = BatchStore::with_capacity(16);
    for _ in 0..16 {
        distinct
            .append(create_test_batch(chunk).slice(0, 1))
            .unwrap();
    }
    // Two non-nullable Int32 columns.
    let parent_payload = 16 * chunk * 2 * std::mem::size_of::<i32>();
    assert!(
        distinct.retained_bytes() >= parent_payload,
        "retained {} must cover the {parent_payload} bytes of pinned parents",
        distinct.retained_bytes()
    );
    assert!(
        distinct.row_bytes() * 1_000 < distinct.retained_bytes(),
        "row_bytes {} measures the windows and is nowhere near the retained {}",
        distinct.row_bytes(),
        distinct.retained_bytes()
    );

    // Sixteen slices of *one* parent pin one allocation, so the ledger must
    // charge it once — the failure this shares with a naive full-capacity
    // sum, which would report ~16×.
    let parent = create_test_batch(chunk);
    let shared = BatchStore::with_capacity(16);
    for k in 0..16 {
        shared
            .append(parent.slice(k * (chunk / 16), chunk / 16))
            .unwrap();
    }
    assert!(
        shared.retained_bytes() * 8 < distinct.retained_bytes(),
        "one shared parent ({}) must not be charged like sixteen ({})",
        shared.retained_bytes(),
        distinct.retained_bytes()
    );
}

#[test]
fn test_estimated_size_counts_view_data_buffers() {
    // Long Utf8View/BinaryView values live in variadic data buffers that
    // `get_slice_memory_size` ignores (returning ~16 * rows). The estimate
    // must include them, both for a top-level view column and for a view
    // array nested in a container, which is only reached via child_data
    // recursion.
    use arrow_array::{Array, ArrayRef, StringViewArray, StructArray};

    let num_rows = 1_000;
    // Each value exceeds the 12-byte inline limit, so it spills to a data buffer.
    let long_value = "x".repeat(64);
    let payload_bytes = num_rows * long_value.len();
    // What the slice-aware call alone reports: just the 16-byte view entries.
    let view_entries_only = num_rows * 16;

    let make_views = || {
        StringViewArray::from(
            (0..num_rows)
                .map(|_| Some(long_value.as_str()))
                .collect::<Vec<_>>(),
        )
    };
    let assert_covers = |batch: &RecordBatch| {
        let estimated = StoredBatch::estimate_batch_size(batch);
        assert!(
            estimated >= payload_bytes,
            "estimate {estimated} should cover the view data-buffer payload {payload_bytes}"
        );
        assert!(
            estimated > view_entries_only * 2,
            "estimate {estimated} must exceed the ~{view_entries_only}-byte view-entry-only undercount"
        );
    };

    // Top-level view column.
    let flat = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )])),
        vec![Arc::new(make_views())],
    )
    .unwrap();
    assert_covers(&flat);

    // View nested inside a struct — reachable only through child_data recursion.
    let nested = StructArray::from(vec![(
        Arc::new(Field::new("s", DataType::Utf8View, false)),
        Arc::new(make_views()) as ArrayRef,
    )]);
    let nested = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![Field::new(
            "st",
            nested.data_type().clone(),
            false,
        )])),
        vec![Arc::new(nested)],
    )
    .unwrap();
    assert_covers(&nested);
}

#[test]
fn test_to_vec() {
    let store = BatchStore::with_capacity(10);

    let batch1 = create_test_batch(10);
    let batch2 = create_test_batch(20);

    store.append(batch1).unwrap();
    store.append(batch2).unwrap();

    let vec = store.to_vec();
    assert_eq!(vec.len(), 2);
    assert_eq!(vec[0].num_rows(), 10);
    assert_eq!(vec[1].num_rows(), 20);
}

#[test]
fn test_to_vec_reversed() {
    let store = BatchStore::with_capacity(10);

    // Create batches with identifiable values
    // batch1: ids [0, 1, 2, ..., 9], values [0, 10, 20, ..., 90]
    let batch1 = create_test_batch(10);
    // batch2: ids [0, 1, 2, ..., 4], values [0, 10, 20, 30, 40]
    let batch2 = create_test_batch(5);

    store.append(batch1).unwrap();
    store.append(batch2).unwrap();

    // Forward order: batches in insertion order, rows in original order
    let forward = store.to_vec();
    assert_eq!(forward.len(), 2);
    assert_eq!(forward[0].num_rows(), 10);
    assert_eq!(forward[1].num_rows(), 5);

    // Verify first row of first batch is id=0
    let ids = forward[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(ids.value(0), 0);
    assert_eq!(ids.value(9), 9);

    // Reversed order: batches in reverse order, rows within each batch also reversed
    let reversed = store.to_vec_reversed().unwrap();
    assert_eq!(reversed.len(), 2);
    assert_eq!(reversed[0].num_rows(), 5); // batch2 comes first
    assert_eq!(reversed[1].num_rows(), 10); // batch1 comes second

    // Verify batch2 rows are reversed: [4, 3, 2, 1, 0] instead of [0, 1, 2, 3, 4]
    let ids = reversed[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(ids.value(0), 4); // Was last, now first
    assert_eq!(ids.value(4), 0); // Was first, now last

    // Verify batch1 rows are reversed: [9, 8, ..., 0] instead of [0, 1, ..., 9]
    let ids = reversed[1]
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(ids.value(0), 9); // Was last, now first
    assert_eq!(ids.value(9), 0); // Was first, now last
}

#[test]
fn test_iter_reversed() {
    let store = BatchStore::with_capacity(10);

    for i in 0..5 {
        store.append(create_test_batch(10 * (i + 1))).unwrap();
    }

    // Forward iteration: batch positions 0, 1, 2, 3, 4
    let forward: Vec<_> = store.iter().map(|b| b.batch_position).collect();
    assert_eq!(forward, vec![0, 1, 2, 3, 4]);

    // Reversed iteration: batch positions 4, 3, 2, 1, 0 (newest first)
    let reversed: Vec<_> = store.iter_reversed().map(|b| b.batch_position).collect();
    assert_eq!(reversed, vec![4, 3, 2, 1, 0]);

    // Verify row counts match
    let forward_rows: Vec<_> = store.iter().map(|b| b.num_rows).collect();
    let reversed_rows: Vec<_> = store.iter_reversed().map(|b| b.num_rows).collect();
    assert_eq!(forward_rows, vec![10, 20, 30, 40, 50]);
    assert_eq!(reversed_rows, vec![50, 40, 30, 20, 10]);
}

#[test]
fn test_iter_reversed_empty() {
    let store = BatchStore::with_capacity(10);

    let reversed: Vec<_> = store.iter_reversed().collect();
    assert!(reversed.is_empty());
}

#[test]
fn test_concurrent_readers() {
    use std::sync::Arc;
    use std::thread;

    let store = Arc::new(BatchStore::with_capacity(100));

    // Pre-populate with some batches
    for _ in 0..50 {
        store.append(create_test_batch(10)).unwrap();
    }

    // Spawn multiple reader threads
    let readers: Vec<_> = (0..4)
        .map(|_| {
            let reader_store = store.clone();
            thread::spawn(move || {
                for _ in 0..100 {
                    let len = reader_store.len();
                    assert_eq!(len, 50);

                    // Verify we can read all batches
                    for i in 0..len {
                        let batch = reader_store.get(i);
                        assert!(batch.is_some());
                        assert_eq!(batch.unwrap().num_rows, 10);
                    }

                    // Verify iterator
                    let count = reader_store.iter().count();
                    assert_eq!(count, 50);

                    thread::yield_now();
                }
            })
        })
        .collect();

    for r in readers {
        r.join().unwrap();
    }
}

#[test]
fn test_concurrent_writers_are_serialized() {
    const NUM_WRITERS: usize = 8;
    const BATCHES_PER_WRITER: usize = 50;
    let expected_batches = NUM_WRITERS * BATCHES_PER_WRITER;
    let store = Arc::new(BatchStore::with_capacity(expected_batches));
    let start = Arc::new(Barrier::new(NUM_WRITERS));

    let writers: Vec<_> = (0..NUM_WRITERS)
        .map(|_| {
            let writer_store = store.clone();
            let writer_start = start.clone();
            std::thread::spawn(move || {
                writer_start.wait();
                for _ in 0..BATCHES_PER_WRITER {
                    writer_store.append(create_test_batch(1)).unwrap();
                    std::thread::yield_now();
                }
            })
        })
        .collect();

    for writer in writers {
        writer.join().unwrap();
    }

    assert_eq!(store.len(), expected_batches);
    assert_eq!(store.total_rows(), expected_batches);
    let mut expected_row_offset = 0;
    for (batch_position, batch) in store.iter().enumerate() {
        assert_eq!(batch.batch_position, batch_position);
        assert_eq!(batch.row_offset, expected_row_offset);
        expected_row_offset += batch.num_rows as u64;
    }
}

#[test]
fn test_append_batches() {
    let store = BatchStore::with_capacity(10);

    let batches: Vec<_> = (0..5).map(|i| create_test_batch(10 * (i + 1))).collect();
    let results = store.append_batches(batches).unwrap();

    assert_eq!(results.len(), 5);
    assert_eq!(store.len(), 5);

    // Check batch positions are sequential
    for (i, (batch_pos, _, _)) in results.iter().enumerate() {
        assert_eq!(*batch_pos, i);
    }

    // Check row offsets are cumulative
    assert_eq!(results[0].1, 0); // First batch starts at 0
    assert_eq!(results[1].1, 10); // After 10 rows
    assert_eq!(results[2].1, 30); // After 10 + 20 rows
    assert_eq!(results[3].1, 60); // After 10 + 20 + 30 rows
    assert_eq!(results[4].1, 100); // After 10 + 20 + 30 + 40 rows

    // Check total rows
    assert_eq!(store.total_rows(), 10 + 20 + 30 + 40 + 50);
}

#[test]
fn test_append_batches_capacity_check() {
    let store = BatchStore::with_capacity(3);

    // Append 2 batches, should succeed
    let batches: Vec<_> = (0..2).map(|_| create_test_batch(10)).collect();
    store.append_batches(batches).unwrap();
    assert_eq!(store.len(), 2);

    // Try to append 2 more, should fail (only 1 slot left)
    let batches: Vec<_> = (0..2).map(|_| create_test_batch(10)).collect();
    let result = store.append_batches(batches);
    assert!(result.is_err());
    assert_eq!(result.unwrap_err(), StoreFull);

    // Store should be unchanged
    assert_eq!(store.len(), 2);
}

#[test]
fn test_append_batches_empty() {
    let store = BatchStore::with_capacity(10);

    let results = store.append_batches(vec![]).unwrap();
    assert!(results.is_empty());
    assert_eq!(store.len(), 0);
}

#[test]
fn test_concurrent_read_write() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    let store = Arc::new(BatchStore::with_capacity(200));
    let done = Arc::new(AtomicBool::new(false));

    // Writer thread (single writer)
    let writer_store = store.clone();
    let writer_done = done.clone();
    let writer = thread::spawn(move || {
        for _ in 0..100 {
            writer_store.append(create_test_batch(10)).unwrap();
            thread::yield_now();
        }
        writer_done.store(true, Ordering::Release);
    });

    // Reader threads (concurrent readers)
    let readers: Vec<_> = (0..4)
        .map(|_| {
            let reader_store = store.clone();
            let reader_done = done.clone();
            thread::spawn(move || {
                while !reader_done.load(Ordering::Acquire) {
                    let len = reader_store.len();

                    // Every batch we can see should be valid
                    for i in 0..len {
                        let batch = reader_store.get(i);
                        assert!(batch.is_some());
                    }

                    thread::yield_now();
                }

                // Final check - should see all 100 batches
                assert_eq!(reader_store.len(), 100);
            })
        })
        .collect();

    writer.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
}
