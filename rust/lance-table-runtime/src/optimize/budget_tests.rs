// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use arrow_array::{
    ArrayRef, BinaryArray, DictionaryArray, Int32Array, Int64Array, RecordBatch,
    RecordBatchIterator, StringArray, cast::AsArray, types::Int32Type, types::Int64Type,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use bytes::Bytes;
use futures::{Stream, StreamExt, TryStreamExt, stream::BoxStream};
use lance_core::utils::tempfile::TempStrDir;
use lance_encoding::decoder::ColumnInfo;
use lance_file::reader::FileReader as LanceFileReader;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::versions as file_versions;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_file::writer::FileWriterOptions;
use lance_io::read_budget::{QueryId, ReadMemoryBudget};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path as ObjPath, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, RenameOptions, Result as OSResult, StorageBackend,
};
use lance_io::stream::RecordBatchStreamAdapter;
use lance_io::stream::chunker::chunk_stream;
use lance_io::utils::CachedFileSize;
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::Fragment;
use rstest::rstest;
use tokio::sync::{Mutex, Notify};

use super::binary_copy::with_binary_copy_col_buffer_stats;
use super::budget::{
    ActiveBatchReservation, BatchReservation, ConstrainedCompactionPolicy,
    V1ChunkedBufferAccounting,
};
use super::execution::rewrite_files_with_policy;
use super::reader::{prepare_reader, split_accounted_batch, with_rewrite_split_stats};
use super::repack::{
    RepackFileSpec, execute_repack_with_targets_and_policy, with_repack_split_stats,
};
use super::{
    CompactionHooks, CompactionMode, CompactionOptions, CompactionTaskKind, TaskData,
    commit_compaction, compact_files, plan_compaction,
};
use crate::blob::{
    BlobArrayBuilder, BlobFieldOptions, BlobV2BatchRewritePlan, SidecarRewrite,
    blob_field_with_options, unique_batch_memory_size,
};
use crate::rowids::INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY;
use crate::session::TableSession;
use crate::{InsertBuilder, Table, TableBuilder, WriteMode, WriteParams};

fn make_wide_binary_batch(start_id: i64, rows: usize, payload_bytes: usize) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::Binary, false),
    ]));
    let ids: Vec<i64> = (start_id..start_id + rows as i64).collect();
    let payloads: Vec<Vec<u8>> = ids
        .iter()
        .map(|&id| {
            let mut buf = vec![0u8; payload_bytes];
            for (idx, byte) in buf.iter_mut().enumerate() {
                *byte = ((id as usize).wrapping_mul(31).wrapping_add(idx)) as u8;
            }
            buf
        })
        .collect();
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(BinaryArray::from(refs)),
        ],
    )
    .unwrap()
}

async fn read_ordered_id_payloads(table: &Table) -> Vec<(i64, Vec<u8>)> {
    let mut rows = Vec::new();
    for fragment in table.get_fragments() {
        let reader = fragment
            .open(table.schema(), Default::default())
            .await
            .unwrap();
        let stream = reader.read_all(1024).await.unwrap();
        let batches: Vec<RecordBatch> = stream.buffered(1).try_collect().await.unwrap();
        for batch in batches {
            let ids = batch["id"].as_primitive::<Int64Type>();
            match batch["payload"].data_type() {
                DataType::Binary => {
                    let payloads = batch["payload"].as_binary::<i32>();
                    for i in 0..batch.num_rows() {
                        rows.push((ids.value(i), payloads.value(i).to_vec()));
                    }
                }
                DataType::LargeBinary => {
                    let payloads = batch["payload"].as_binary::<i64>();
                    for i in 0..batch.num_rows() {
                        rows.push((ids.value(i), payloads.value(i).to_vec()));
                    }
                }
                other => panic!("unexpected payload data type: {other:?}"),
            }
        }
    }
    rows
}

async fn write_fragments_table(
    uri: &str,
    batches: Vec<RecordBatch>,
    version: LanceFileVersion,
    enable_stable_row_ids: bool,
) -> Table {
    let mut table = None;
    for (idx, batch) in batches.into_iter().enumerate() {
        let params = WriteParams {
            mode: if idx == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            },
            data_storage_version: Some(version),
            enable_stable_row_ids,
            ..Default::default()
        };
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        table = Some(
            InsertBuilder::new(uri)
                .with_params(&params)
                .execute_stream(reader)
                .await
                .unwrap(),
        );
    }
    table.unwrap()
}

async fn assert_released_eventually(budget: &ReadMemoryBudget) {
    for _ in 0..200 {
        if budget.reserved_bytes() == 0 && budget.waiting_readers() == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!(
        "{} bytes stayed reserved and {} admissions waiting",
        budget.reserved_bytes(),
        budget.waiting_readers()
    );
}

/// Like [`make_wide_binary_batch`], with payloads no file version compresses.
fn make_random_binary_batch(start_id: i64, rows: usize, payload_bytes: usize) -> RecordBatch {
    let batch = make_wide_binary_batch(start_id, rows, 0);
    let payloads: Vec<Vec<u8>> = (start_id..start_id + rows as i64)
        .map(|id| {
            let mut state = (id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut buf = Vec::with_capacity(payload_bytes + 8);
            while buf.len() < payload_bytes {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                buf.extend_from_slice(&state.to_le_bytes());
            }
            buf.truncate(payload_bytes);
            buf
        })
        .collect();
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    RecordBatch::try_new(
        batch.schema(),
        vec![batch.column(0).clone(), Arc::new(BinaryArray::from(refs))],
    )
    .unwrap()
}

async fn rewrite_batch_rows(table: &Table, batch_size: Option<usize>) -> Vec<usize> {
    let fragments = table.manifest.fragments.as_ref().clone();
    let reader = prepare_reader(table, &fragments, batch_size, None, false, None).unwrap();
    let batches: Vec<RecordBatch> = reader.batches.try_collect().await.unwrap();
    batches.iter().map(RecordBatch::num_rows).collect()
}

#[rstest]
#[case::v2_0(LanceFileVersion::V2_0)]
#[case::v2_1(LanceFileVersion::V2_1)]
#[tokio::test]
async fn test_default_rewrite_batch_rows_follow_row_width(#[case] version: LanceFileVersion) {
    // 256 KiB rows: the 8,192-row default would decode each 24 MiB fragment as
    // one batch, and a fragment of 8,192 such rows as 2 GiB.
    let wide_dir = TempStrDir::default();
    let wide = (0..2)
        .map(|f| make_random_binary_batch(f * 96, 96, 256 * 1024))
        .collect();
    let wide = write_fragments_table(wide_dir.as_str(), wide, version, false).await;

    let rows = rewrite_batch_rows(&wide, None).await;
    assert_eq!(rows.iter().sum::<usize>(), 192);
    assert!(
        rows.iter().all(|&rows| rows <= 64),
        "default batches should stay near 16 MiB, got rows {rows:?}"
    );
    // A batch size the caller chose is kept as it is.
    assert_eq!(rewrite_batch_rows(&wide, Some(96)).await, vec![96, 96]);

    // Rows narrow enough for a full default batch read exactly as before.
    let narrow_dir = TempStrDir::default();
    let narrow = vec![make_random_binary_batch(0, 10_000, 64)];
    let narrow = write_fragments_table(narrow_dir.as_str(), narrow, version, false).await;
    assert_eq!(rewrite_batch_rows(&narrow, None).await, vec![8192, 1808]);

    // A wide fragment does not shrink the batches of a narrow one next to it.
    let mixed_dir = TempStrDir::default();
    let mixed = vec![
        make_random_binary_batch(0, 24, 1024 * 1024),
        make_random_binary_batch(24, 10_000, 64),
    ];
    let mixed = write_fragments_table(mixed_dir.as_str(), mixed, version, false).await;
    let rows = rewrite_batch_rows(&mixed, None).await;
    let (wide_rows, narrow_rows) = rows.split_last_chunk::<2>().unwrap();
    assert_eq!(narrow_rows, &[8192, 1808]);
    assert_eq!(wide_rows.iter().sum::<usize>(), 24);
    assert!(wide_rows.iter().all(|&rows| rows <= 16), "{wide_rows:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_read_budget_holds_decoded_batch_through_slow_consumer_and_cancel() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let batches = (0..3)
        .map(|f| make_wide_binary_batch(f * 8, 8, 16 * 1024))
        .collect();
    let _ = write_fragments_table(uri, batches, LanceFileVersion::V2_1, false).await;

    let budget = Arc::new(ReadMemoryBudget::new(1 << 20));
    let session = Arc::new(TableSession::default().with_read_budget(budget.clone()));
    let table = TableBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();
    let fragments = table.manifest.fragments.as_ref().clone();

    // Pull first batch and pause (simulating slow writer): reservation must remain held.
    let mut reader = prepare_reader(&table, &fragments, Some(4), None, false, None).unwrap();
    let first = reader.batches.next().await.unwrap().unwrap();
    let first_bytes = first.get_array_memory_size() as u64;
    assert!(
        budget.reserved_bytes() >= first_bytes,
        "expected decoded batch reservation >= {first_bytes} while consumer holds batch, got {}",
        budget.reserved_bytes()
    );

    // Dropping the stream mid-flight must release all reservations cleanly
    // (including asynchronously aborted background fragment-open tasks).
    drop(reader);
    assert_released_eventually(&budget).await;

    // Full consumption must also release to zero on EOF.
    let mut reader = prepare_reader(&table, &fragments, Some(4), None, false, None).unwrap();
    let mut total_rows = 0usize;
    while let Some(batch) = reader.batches.next().await {
        let batch = batch.unwrap();
        assert!(
            budget.reserved_bytes() >= unique_batch_memory_size(&batch) as u64,
            "expected reserved_bytes ({}) >= unique batch size ({})",
            budget.reserved_bytes(),
            unique_batch_memory_size(&batch)
        );
        total_rows += batch.num_rows();
    }
    assert_eq!(total_rows, 24);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_read_budget_v1_row_group_spanning_two_fragments_at_limit_1() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let b0 = make_wide_binary_batch(0, 6, 4096);
    let b1 = make_wide_binary_batch(6, 6, 4096);
    let _ = write_fragments_table(uri, vec![b0, b1], LanceFileVersion::Legacy, false).await;

    let budget = Arc::new(ReadMemoryBudget::new(1));
    let session = Arc::new(TableSession::default().with_read_budget(budget.clone()));
    let mut table = TableBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();
    let expected = read_ordered_id_payloads(&table).await;

    let opts = CompactionOptions {
        target_rows_per_fragment: 100,
        max_rows_per_group: 10, // Row group 0 spans fragment 0 (6 rows) + fragment 1 (4 rows)
        ..Default::default()
    };
    tokio::time::timeout(Duration::from_secs(30), compact_files(&mut table, opts))
        .await
        .expect("V1 multi-fragment row group at limit=1 must not stall or deadlock")
        .unwrap();

    assert_eq!(table.count_fragments(), 1);
    assert_eq!(read_ordered_id_payloads(&table).await, expected);
    // Both 6-row x 4 KiB fragments feed the 10-row first group simultaneously,
    // so peak reservation must cover their combined payload bytes (>= 48 KiB)
    // while still making forward progress under `limit = 1`.
    assert!(
        budget.stats().peak_reserved_bytes >= 2 * 6 * 4096,
        "expected peak_reserved_bytes >= combined two-fragment payload ({}), got {}",
        2 * 6 * 4096,
        budget.stats().peak_reserved_bytes
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_v1_writer_holds_buffered_row_group_batches_in_read_budget() {
    const ROWS_PER_FRAG: usize = 4;
    const PAYLOAD_BYTES: usize = 32 * 1024;
    const FRAG_PAYLOAD_BYTES: u64 = (ROWS_PER_FRAG * PAYLOAD_BYTES) as u64; // 128 KiB

    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let batches = vec![
        make_wide_binary_batch(0, ROWS_PER_FRAG, PAYLOAD_BYTES),
        make_wide_binary_batch(ROWS_PER_FRAG as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
        make_wide_binary_batch((2 * ROWS_PER_FRAG) as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
    ];
    let seeded = write_fragments_table(uri, batches, LanceFileVersion::Legacy, false).await;
    let expected = read_ordered_id_payloads(&seeded).await;
    let frag2_file = seeded.manifest.fragments[2].files[0].path.clone();

    let pause = PauseState::new();
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(PausingWrapper(pause.clone()))],
        ..Default::default()
    };

    // Subtest A: All 3 fragments feed one 12-row V1 row group. Pause while reading
    // fragment 2 so fragments 0 and 1 are both buffered inside `BatchReaderChunker`
    // and assert `reserved_bytes()` covers their combined live bytes (>= 256 KiB).
    let budget = Arc::new(ReadMemoryBudget::new(64 << 20));
    let session = Arc::new(TableSession::default().with_read_budget(budget.clone()));
    let table = TableBuilder::from_uri(uri)
        .with_session(session)
        .with_store_params(store_params.clone())
        .load()
        .await
        .unwrap();
    let task = TaskData {
        fragments: table.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts_full_group = CompactionOptions {
        target_rows_per_fragment: 100,
        max_rows_per_group: 12,
        ..Default::default()
    };

    pause.arm_suffix(&frag2_file).await;
    let table_a = table.clone();
    let task_a = task.clone();
    let opts_a = opts_full_group.clone();
    let handle_a = tokio::spawn(async move {
        rewrite_files_with_policy(
            &table_a,
            &task_a,
            &opts_a,
            &CompactionHooks::default(),
            None,
            None,
            None,
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(10), pause.wait_until_paused())
        .await
        .expect("expected PausingStore to pause fragment 2 read");
    // Because budgeted V1 rewrites run with fragment_readahead=1 and
    // decode_concurrency=1, pausing fragment 2's open deterministically means
    // both frag0 and frag1 are already buffered inside `BatchReaderChunker`.
    let buffered_reserved = budget.reserved_bytes();
    assert!(
        buffered_reserved >= 2 * FRAG_PAYLOAD_BYTES,
        "expected V1 writer to hold >= {} bytes for two buffered batches while waiting on fragment 2, got {buffered_reserved}",
        2 * FRAG_PAYLOAD_BYTES
    );

    pause.release();
    let rewrite_a = handle_a.await.unwrap().unwrap();
    let mut committed_a = seeded.clone();
    commit_compaction(&mut committed_a, vec![rewrite_a], &opts_full_group)
        .await
        .unwrap();
    assert_eq!(committed_a.count_fragments(), 1);
    assert_eq!(read_ordered_id_payloads(&committed_a).await, expected);
    assert_released_eventually(&budget).await;

    // Subtest B: Partial-slice retention (`max_rows_per_group = 6`). Row group 0 takes
    // frag0 (4 rows) + frag1[0..2] (2 rows). When paused on frag2 for Row group 1,
    // frag0 has been released while frag1's full 128 KiB allocation remains accounted
    // for its sliced tail still in `BatchReaderChunker`.
    let dir_b = TempStrDir::default();
    let uri_b = dir_b.as_str();
    let seeded_b = write_fragments_table(
        uri_b,
        vec![
            make_wide_binary_batch(0, ROWS_PER_FRAG, PAYLOAD_BYTES),
            make_wide_binary_batch(ROWS_PER_FRAG as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
            make_wide_binary_batch((2 * ROWS_PER_FRAG) as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
        ],
        LanceFileVersion::Legacy,
        false,
    )
    .await;
    let frag2_file_b = seeded_b.manifest.fragments[2].files[0].path.clone();
    let pause_b = PauseState::new();
    let budget_b = Arc::new(ReadMemoryBudget::new(64 << 20));
    let session_b = Arc::new(TableSession::default().with_read_budget(budget_b.clone()));
    let table_b = TableBuilder::from_uri(uri_b)
        .with_session(session_b)
        .with_store_params(StorageParams {
            backend_wrappers: vec![Arc::new(PausingWrapper(pause_b.clone()))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let task_b = TaskData {
        fragments: table_b.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts_partial = CompactionOptions {
        target_rows_per_fragment: 100,
        max_rows_per_group: 6,
        ..Default::default()
    };

    pause_b.arm_suffix(&frag2_file_b).await;
    let table_b_run = table_b.clone();
    let task_b_run = task_b.clone();
    let opts_b_run = opts_partial.clone();
    let handle_b = tokio::spawn(async move {
        rewrite_files_with_policy(
            &table_b_run,
            &task_b_run,
            &opts_b_run,
            &CompactionHooks::default(),
            None,
            None,
            None,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(10), pause_b.wait_until_paused())
        .await
        .expect("expected PausingStore to pause fragment 2 read in partial-slice subtest");
    // Row group 0 has already flushed (releasing frag0's active group reservation
    // before polling chunker for Row group 1), while frag1's backing reservation
    // stays live for its 2-row sliced tail in `BatchReaderChunker`.
    let tail_reserved = budget_b.reserved_bytes();
    assert!(
        (FRAG_PAYLOAD_BYTES..2 * FRAG_PAYLOAD_BYTES).contains(&tail_reserved),
        "expected reserved_bytes in [{}, {}) for sliced frag1 tail after frag0 flushed, got {tail_reserved}",
        FRAG_PAYLOAD_BYTES,
        2 * FRAG_PAYLOAD_BYTES
    );
    pause_b.release();
    let rewrite_b = handle_b.await.unwrap().unwrap();
    let mut committed_b = seeded_b.clone();
    commit_compaction(&mut committed_b, vec![rewrite_b], &opts_partial)
        .await
        .unwrap();
    assert_eq!(read_ordered_id_payloads(&committed_b).await, expected);
    assert_released_eventually(&budget_b).await;

    // Subtest C: Cancellation while two V1 batches are buffered releases every reservation.
    pause_b.arm_suffix(&frag2_file_b).await;
    let handle_c = tokio::spawn(async move {
        rewrite_files_with_policy(
            &table_b,
            &task_b,
            &opts_full_group,
            &CompactionHooks::default(),
            None,
            None,
            None,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(10), pause_b.wait_until_paused())
        .await
        .expect("expected PausingStore to pause fragment 2 read in cancel subtest");
    assert!(
        budget_b.reserved_bytes() >= 2 * FRAG_PAYLOAD_BYTES,
        "expected both buffered batches reserved before cancellation, got {}",
        budget_b.reserved_bytes()
    );
    handle_c.abort();
    let _ = handle_c.await;
    pause_b.release();
    assert_released_eventually(&budget_b).await;
}

/// Regression test for concurrent V1 compaction under `ReadMemoryBudget::new(1)`:
/// Query A keeps its original overdraft reservation while `BatchReaderChunker`
/// buffers multiple fragments and still admits its own subsequent fragments
/// (forward progress), while concurrent Query B stays blocked on the budget
/// until Query A flushes its row group and releases overdraft.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_v1_writer_preserves_overdraft_for_concurrent_query_at_limit_one() {
    const ROWS_PER_FRAG: usize = 4;
    const PAYLOAD_BYTES: usize = 32 * 1024;
    const FRAG_PAYLOAD_BYTES: u64 = (ROWS_PER_FRAG * PAYLOAD_BYTES) as u64;

    let dir_a = TempStrDir::default();
    let seeded_a = write_fragments_table(
        dir_a.as_str(),
        vec![
            make_wide_binary_batch(0, ROWS_PER_FRAG, PAYLOAD_BYTES),
            make_wide_binary_batch(ROWS_PER_FRAG as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
            make_wide_binary_batch((2 * ROWS_PER_FRAG) as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
        ],
        LanceFileVersion::Legacy,
        false,
    )
    .await;
    let expected_a = read_ordered_id_payloads(&seeded_a).await;
    let frag1_file_a = seeded_a.manifest.fragments[1].files[0].path.clone();
    let frag2_file_a = seeded_a.manifest.fragments[2].files[0].path.clone();

    let dir_b = TempStrDir::default();
    let seeded_b = write_fragments_table(
        dir_b.as_str(),
        vec![
            make_wide_binary_batch(100, ROWS_PER_FRAG, PAYLOAD_BYTES),
            make_wide_binary_batch(100 + ROWS_PER_FRAG as i64, ROWS_PER_FRAG, PAYLOAD_BYTES),
        ],
        LanceFileVersion::Legacy,
        false,
    )
    .await;
    let expected_b = read_ordered_id_payloads(&seeded_b).await;

    let budget = Arc::new(ReadMemoryBudget::new(1));
    let pause_a = PauseState::new();
    let table_a = TableBuilder::from_uri(dir_a.as_str())
        .with_session(Arc::new(
            TableSession::default().with_read_budget(budget.clone()),
        ))
        .with_store_params(StorageParams {
            backend_wrappers: vec![Arc::new(PausingWrapper(pause_a.clone()))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let table_b = TableBuilder::from_uri(dir_b.as_str())
        .with_session(Arc::new(
            TableSession::default().with_read_budget(budget.clone()),
        ))
        .load()
        .await
        .unwrap();

    let task_a = TaskData {
        fragments: table_a.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let task_b = TaskData {
        fragments: table_b.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts_a = CompactionOptions {
        target_rows_per_fragment: 100,
        max_rows_per_group: 12,
        ..Default::default()
    };
    let opts_b = CompactionOptions {
        target_rows_per_fragment: 100,
        max_rows_per_group: 8,
        ..Default::default()
    };

    // Phase 1: Pause Query A on fragment 1 (with only fragment 0 buffered).
    pause_a.arm_suffix(&frag1_file_a).await;
    let handle_a = tokio::spawn({
        let table_a = table_a.clone();
        let task_a = task_a.clone();
        let opts_a = opts_a.clone();
        async move {
            rewrite_files_with_policy(
                &table_a,
                &task_a,
                &opts_a,
                &CompactionHooks::default(),
                None,
                None,
                None,
            )
            .await
        }
    });

    tokio::time::timeout(Duration::from_secs(10), pause_a.wait_until_paused())
        .await
        .expect("Query A must pause on frag1 with frag0 buffered");
    assert!(
        budget.reserved_bytes() >= FRAG_PAYLOAD_BYTES,
        "expected Query A to retain >= {} buffered bytes for frag0 under limit = 1, got {}",
        FRAG_PAYLOAD_BYTES,
        budget.reserved_bytes()
    );

    // Concurrent Query B on the same `limit = 1` budget must already wait while
    // Query A holds frag0's overdraft.
    let handle_b = tokio::spawn({
        let table_b = table_b.clone();
        let task_b = task_b.clone();
        let opts_b = opts_b.clone();
        async move {
            rewrite_files_with_policy(
                &table_b,
                &task_b,
                &opts_b,
                &CompactionHooks::default(),
                None,
                None,
                None,
            )
            .await
        }
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while budget.waiting_readers() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("expected Query B to block waiting on Query A's frag0 overdraft");
    assert!(!handle_b.is_finished());

    // Phase 2: Release frag1 and pause on frag2. Reaching frag2 proves Query A
    // admitted frag1 under its own overdraft EVEN WHILE Query B was already
    // waiting as a stuck reader, and now holds both frag0 and frag1 buffered.
    pause_a.rearm_suffix(&frag2_file_a).await;
    tokio::time::timeout(Duration::from_secs(10), pause_a.wait_until_paused())
        .await
        .expect("Query A must advance through frag1 under limit = 1 while Query B waits");
    assert!(
        budget.reserved_bytes() >= 2 * FRAG_PAYLOAD_BYTES,
        "expected Query A to retain >= {} buffered bytes for frag0+frag1 under limit = 1, got {}",
        2 * FRAG_PAYLOAD_BYTES,
        budget.reserved_bytes()
    );

    // Probe a direct sibling query admission as well to verify overdraft cannot be
    // acquired while Query A is paused with buffered batches. Scope the pinned
    // future so dropping it at block exit unsticks the probe admission before
    // Query A releases overdraft.
    {
        let probe_reader = budget.reader(QueryId::unique());
        let probe_admission = probe_reader.admission();
        let probe_fut = probe_admission.reserve(128);
        tokio::pin!(probe_fut);
        assert!(
            tokio::time::timeout(Duration::from_millis(30), &mut probe_fut)
                .await
                .is_err(),
            "concurrent query must not acquire overdraft while Query A still holds buffered V1 batches"
        );
        assert!(!handle_b.is_finished());
        assert!(budget.waiting_readers() >= 2);
    }

    // Release Query A -> both Query A and Query B complete with full ordered parity
    // and release every reservation.
    pause_a.release();
    let rewrite_a = tokio::time::timeout(Duration::from_secs(15), handle_a)
        .await
        .expect("Query A must complete after release")
        .unwrap()
        .unwrap();
    let rewrite_b = tokio::time::timeout(Duration::from_secs(15), handle_b)
        .await
        .expect("Query B must complete once Query A releases overdraft")
        .unwrap()
        .unwrap();

    let mut committed_a = seeded_a.clone();
    commit_compaction(&mut committed_a, vec![rewrite_a], &opts_a)
        .await
        .unwrap();
    assert_eq!(read_ordered_id_payloads(&committed_a).await, expected_a);

    let mut committed_b = seeded_b.clone();
    commit_compaction(&mut committed_b, vec![rewrite_b], &opts_b)
        .await
        .unwrap();
    assert_eq!(read_ordered_id_payloads(&committed_b).await, expected_b);

    assert_released_eventually(&budget).await;
    assert_eq!(budget.waiting_readers(), 0);
}

/// Verifies `V1ChunkedBufferAccounting` drops the inner `BatchReaderChunker`
/// (and all buffered `RecordBatch`es) strictly BEFORE releasing their
/// `ReadMemoryBudget` reservations on both upstream `Err` (while the output
/// stream itself is still alive in the caller during async error cleanup) and
/// mid-flight `Drop`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_v1_chunked_buffer_drops_inner_before_releasing_reservations_on_error_and_drop() {
    struct DropOrderProbe {
        budget: Arc<ReadMemoryBudget>,
        dropped: Arc<AtomicBool>,
        reserved_at_drop: Arc<AtomicU64>,
    }

    impl Drop for DropOrderProbe {
        fn drop(&mut self) {
            self.reserved_at_drop
                .store(self.budget.reserved_bytes(), Ordering::SeqCst);
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    struct ScriptedInputStream {
        items:
            std::collections::VecDeque<lance_core::Result<(RecordBatch, Option<BatchReservation>)>>,
        active: ActiveBatchReservation,
        _probe: DropOrderProbe,
    }

    impl Stream for ScriptedInputStream {
        type Item = lance_core::Result<RecordBatch>;

        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.active.clear();
            match self.items.pop_front() {
                Some(Ok((batch, res))) => {
                    self.active.set(res);
                    Poll::Ready(Some(Ok(batch)))
                }
                Some(Err(err)) => Poll::Ready(Some(Err(err))),
                None => Poll::Pending,
            }
        }
    }

    const BATCH_BYTES: u64 = 128 * 1024;
    let b0 = make_wide_binary_batch(0, 4, 32 * 1024);
    let b1 = make_wide_binary_batch(4, 4, 32 * 1024);
    let schema = b0.schema();

    // Case 1: Upstream returns Err after two batches are buffered in `BatchReaderChunker`.
    let budget = Arc::new(ReadMemoryBudget::new(1));
    let query_reader = budget.reader(QueryId::unique());
    let r0 = query_reader.admission().reserve(BATCH_BYTES).await;
    let r1 = query_reader
        .sibling()
        .admission()
        .reserve(BATCH_BYTES)
        .await;
    let active = ActiveBatchReservation::default();
    let dropped = Arc::new(AtomicBool::new(false));
    let reserved_at_drop = Arc::new(AtomicU64::new(0));
    let scripted = ScriptedInputStream {
        items: std::collections::VecDeque::from([
            Ok((b0.clone(), Some(BatchReservation::from_reservation(r0)))),
            Ok((b1.clone(), Some(BatchReservation::from_reservation(r1)))),
            Err(lance_core::Error::io("injected v1 read error".to_string())),
        ]),
        active: active.clone(),
        _probe: DropOrderProbe {
            budget: budget.clone(),
            dropped: dropped.clone(),
            reserved_at_drop: reserved_at_drop.clone(),
        },
    };
    let input = Box::pin(RecordBatchStreamAdapter::new(schema.clone(), scripted));
    let mut output = V1ChunkedBufferAccounting::new(active)
        .wrap_chunked_stream(input, |stream| chunk_stream(stream, 12));

    let err = output
        .next()
        .await
        .expect("expected error item")
        .expect_err("expected injected upstream error");
    assert!(err.to_string().contains("injected v1 read error"));
    // Even while `output` is still held by the caller (matching `do_write_fragments_impl`
    // before cleanup returns), `inner` was ALREADY dropped strictly before reservations
    // were cleared.
    assert!(
        dropped.load(Ordering::SeqCst),
        "inner chunker must be dropped immediately on Err"
    );
    assert!(
        reserved_at_drop.load(Ordering::SeqCst) >= 2 * BATCH_BYTES,
        "reservations must remain held until inner chunker drops, saw {} at drop",
        reserved_at_drop.load(Ordering::SeqCst)
    );
    assert_eq!(budget.reserved_bytes(), 0);
    // Polling again after error cleanly returns None.
    assert!(output.next().await.is_none());
    drop(output);

    // Case 2: Mid-flight drop while two batches are buffered inside `BatchReaderChunker`.
    let r0_drop = query_reader.admission().reserve(BATCH_BYTES).await;
    let r1_drop = query_reader
        .sibling()
        .admission()
        .reserve(BATCH_BYTES)
        .await;
    let active_drop = ActiveBatchReservation::default();
    let dropped_2 = Arc::new(AtomicBool::new(false));
    let reserved_at_drop_2 = Arc::new(AtomicU64::new(0));
    let scripted_drop = ScriptedInputStream {
        items: std::collections::VecDeque::from([
            Ok((b0, Some(BatchReservation::from_reservation(r0_drop)))),
            Ok((b1, Some(BatchReservation::from_reservation(r1_drop)))),
        ]),
        active: active_drop.clone(),
        _probe: DropOrderProbe {
            budget: budget.clone(),
            dropped: dropped_2.clone(),
            reserved_at_drop: reserved_at_drop_2.clone(),
        },
    };
    let input_drop = Box::pin(RecordBatchStreamAdapter::new(schema, scripted_drop));
    let mut output_drop = V1ChunkedBufferAccounting::new(active_drop)
        .wrap_chunked_stream(input_drop, |stream| chunk_stream(stream, 12));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), output_drop.next())
            .await
            .is_err(),
        "chunker should stay pending with 8/12 rows buffered"
    );
    assert_eq!(budget.reserved_bytes(), 2 * BATCH_BYTES);
    assert!(!dropped_2.load(Ordering::SeqCst));
    drop(output_drop);
    assert!(dropped_2.load(Ordering::SeqCst));
    assert_eq!(reserved_at_drop_2.load(Ordering::SeqCst), 2 * BATCH_BYTES);
    assert_eq!(budget.reserved_bytes(), 0);
}

async fn inspect_v1_row_group_sizes(table: &Table, fragment: &Fragment) -> Vec<usize> {
    let data_file = &fragment.files[0];
    let path = table.data_dir().join(data_file.path.as_str());
    let reader = V1FileReader::try_new(table.state.storage.as_ref(), &path, table.schema().clone())
        .await
        .unwrap();
    let mut sizes = Vec::with_capacity(reader.num_batches());
    for batch_idx in 0..reader.num_batches() {
        let batch = reader
            .read_batch(batch_idx as i32, .., table.schema())
            .await
            .unwrap();
        sizes.push(batch.num_rows());
    }
    sizes
}

/// Mandatory Gate 2 Item #2: Wide multi-fragment V1 rewrite exercises both the
/// metadata-derived `max_rows_per_group` clamp and a smaller explicit caller limit,
/// inspecting actual V1 output row-group sizes and ordered value parity.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_v1_constrained_compaction_clamps_row_groups_and_preserves_caller_limit() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let b0 = make_wide_binary_batch(0, 16, 8 * 1024);
    let b1 = make_wide_binary_batch(16, 16, 8 * 1024);
    let table = write_fragments_table(uri, vec![b0, b1], LanceFileVersion::Legacy, false).await;
    let expected = read_ordered_id_payloads(&table).await;

    let policy = ConstrainedCompactionPolicy {
        max_concurrent_tasks: 1,
        io_buffer_bytes: 2 * 1024 * 1024,
        batch_size_bytes: 32 * 1024, // 32 KiB / ~8 KiB/row => ~4 rows per V1 row group
        writer_data_cache_bytes: 4 * 1024 * 1024,
        fragment_readahead: 1,
        decode_concurrency: 1,
    };
    let task = TaskData {
        fragments: table.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };

    // Case A: default max_rows_per_group (1024) gets clamped by metadata estimate (< 16 rows/group).
    let opts_clamped = CompactionOptions {
        target_rows_per_fragment: 100,
        ..Default::default()
    };
    let rewrite = rewrite_files_with_policy(
        &table,
        &task,
        &opts_clamped,
        &CompactionHooks::default(),
        None,
        None,
        Some(policy),
    )
    .await
    .unwrap();
    assert_eq!(rewrite.new_fragments.len(), 1);
    let clamped_groups = inspect_v1_row_group_sizes(&table, &rewrite.new_fragments[0]).await;
    assert!(
        clamped_groups.len() >= 4,
        "expected constrained V1 rewrite to split 32 wide rows into multiple bounded row groups, got {clamped_groups:?}"
    );
    assert!(
        clamped_groups.iter().all(|&rows| rows <= 8),
        "expected each V1 row group <= 8 rows under 32 KiB target, got {clamped_groups:?}"
    );
    assert_eq!(clamped_groups.iter().sum::<usize>(), 32);

    // Case B: explicit caller limit (max_rows_per_group = 2) smaller than metadata clamp is preserved.
    let dir_caller = TempStrDir::default();
    let table_caller = write_fragments_table(
        dir_caller.as_str(),
        vec![
            make_wide_binary_batch(0, 16, 8 * 1024),
            make_wide_binary_batch(16, 16, 8 * 1024),
        ],
        LanceFileVersion::Legacy,
        false,
    )
    .await;
    let task_caller = TaskData {
        fragments: table_caller.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts_caller = CompactionOptions {
        target_rows_per_fragment: 100,
        max_rows_per_group: 2,
        ..Default::default()
    };
    let rewrite_caller = rewrite_files_with_policy(
        &table_caller,
        &task_caller,
        &opts_caller,
        &CompactionHooks::default(),
        None,
        None,
        Some(policy),
    )
    .await
    .unwrap();
    let caller_groups =
        inspect_v1_row_group_sizes(&table_caller, &rewrite_caller.new_fragments[0]).await;
    assert_eq!(caller_groups.len(), 16);
    assert!(caller_groups.iter().all(|&rows| rows == 2));

    // Commit BOTH the metadata-derived clamp output and the explicit caller limit output
    // and verify ordered value parity on each.
    let mut committed_clamped = table.clone();
    commit_compaction(&mut committed_clamped, vec![rewrite], &opts_clamped)
        .await
        .unwrap();
    assert_eq!(read_ordered_id_payloads(&committed_clamped).await, expected);

    let mut committed_caller = table_caller.clone();
    commit_compaction(&mut committed_caller, vec![rewrite_caller], &opts_caller)
        .await
        .unwrap();
    assert_eq!(read_ordered_id_payloads(&committed_caller).await, expected);
}

fn make_skewed_compressible_v2_0_batch(start_id: i64, rows: usize) -> RecordBatch {
    // Use LargeBinary (no pre-decode i32-offset prefix bound in V2.0 BatchDecodeStream)
    // so a skewed first batch still overshoots the 64 KiB cap and exercises the
    // post-decode repack and rewrite splitters.
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, false),
    ]));
    let ids: Vec<i64> = (start_id..start_id + rows as i64).collect();
    // Mix 15 tiny rows and 1 skewed 80 KiB repetitive row so metadata-derived
    // average sizing picks a multi-row batch (~6 rows) that still overshoots
    // the 64 KiB post-decode split cap and exercises real rewrite/repack splitting.
    let payloads: Vec<Vec<u8>> = ids
        .iter()
        .enumerate()
        .map(|(idx, &id)| {
            if idx == 0 {
                vec![(id & 0xff) as u8; 80 * 1024]
            } else {
                vec![(id & 0xff) as u8; 64]
            }
        })
        .collect();
    let refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(arrow_array::LargeBinaryArray::from(refs)),
        ],
    )
    .unwrap()
}

/// Mandatory Gate 2 Items #1 & #3:
/// - Wide/skewed V2.0 repack forces one input batch to split into >= 2 pieces written via
///   `write_batch_chunk_bounded` + `finish_batch_chunks`, commits cleanly with ordered parity,
///   and measures pre-split decoded batch bytes vs coexisting source+pieces overshoot.
/// - Wide/skewed V2.0 rewrite measures pre-split decoded batch bytes and coexisting split overshoot
///   and verifies ordered value parity.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_v2_0_skewed_repack_split_and_rewrite_sizing_parity() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let b0 = make_skewed_compressible_v2_0_batch(0, 16);
    let b1 = make_skewed_compressible_v2_0_batch(16, 16);
    let table = write_fragments_table(uri, vec![b0, b1], LanceFileVersion::V2_0, false).await;
    let expected = read_ordered_id_payloads(&table).await;

    let policy = ConstrainedCompactionPolicy {
        max_concurrent_tasks: 1,
        io_buffer_bytes: 2 * 1024 * 1024,
        batch_size_bytes: 32 * 1024, // max_bytes = 64 KiB; 16-row skewed batch decodes ~256 KiB
        writer_data_cache_bytes: 4 * 1024 * 1024,
        fragment_readahead: 1,
        decode_concurrency: 1,
    };

    // Part A: V2.0 Repack — V2.0 pre-decode admission isolates the skewed 80 KiB row from
    // the 15 narrow 64 B rows before decoding, emitting >= 2 bounded batches directly without
    // overshooting into the post-decode splitter.
    let frag0 = table.manifest.fragments[0].clone();
    let field_ids: Vec<i32> = table.schema().fields.iter().map(|f| f.id).collect();
    let repack_opts = CompactionOptions {
        batch_size: Some(16),
        ..Default::default()
    };
    let (repack_res, stats) = Box::pin(with_repack_split_stats(
        execute_repack_with_targets_and_policy(
            &table,
            &frag0,
            &[RepackFileSpec {
                columns: field_ids,
                output_base_id: None,
            }],
            &HashMap::new(),
            &repack_opts,
            &CompactionHooks::default(),
            Some(policy),
        ),
    ))
    .await;
    let repack_res = repack_res.unwrap();
    assert!(
        stats.decoded_batches >= 2
            && stats.split_batches == 0
            && stats.max_coexisting_split_bytes == 0,
        "expected V2.0 pre-decode admission to isolate the skewed row into >=2 bounded batches without post-decode split overshoot, got {stats:?}"
    );
    let mut repacked_table = table.clone();
    commit_compaction(&mut repacked_table, vec![repack_res], &repack_opts)
        .await
        .unwrap();
    assert_eq!(read_ordered_id_payloads(&repacked_table).await, expected);

    // Part B: V2.0 Rewrite — verify V2.0 pre-decode admission similarly isolates the skewed
    // row in both fragments without post-decode split overshoot, and preserves ordered parity.
    let rewrite_task = TaskData {
        fragments: repacked_table.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let rewrite_opts = CompactionOptions {
        target_rows_per_fragment: 100,
        ..Default::default()
    };
    let (rewrite_res, rewrite_stats) = with_rewrite_split_stats(rewrite_files_with_policy(
        &repacked_table,
        &rewrite_task,
        &rewrite_opts,
        &CompactionHooks::default(),
        None,
        None,
        Some(policy),
    ))
    .await;
    let rewrite_res = rewrite_res.unwrap();
    assert!(
        rewrite_stats.split_batches == 0
            && rewrite_stats.split_pieces == 0
            && rewrite_stats.max_coexisting_split_bytes == 0,
        "expected V2.0 rewrite pre-decode admission to bound both fragments without post-decode split overshoot, got {rewrite_stats:?}"
    );
    commit_compaction(&mut repacked_table, vec![rewrite_res], &rewrite_opts)
        .await
        .unwrap();
    assert_eq!(repacked_table.count_fragments(), 1);
    assert_eq!(read_ordered_id_payloads(&repacked_table).await, expected);
}

/// Pausing object-store wrapper that blocks reads matching a target file suffix
/// while the test observes `ReadMemoryBudget::reserved_bytes()` mid-read.
#[derive(Debug)]
struct PauseState {
    armed: AtomicBool,
    hit_notify: Notify,
    release_notify: Notify,
    hit_count: Mutex<usize>,
    target_suffix: std::sync::Mutex<Option<String>>,
}

impl PauseState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            armed: AtomicBool::new(false),
            hit_notify: Notify::new(),
            release_notify: Notify::new(),
            hit_count: Mutex::new(0),
            target_suffix: std::sync::Mutex::new(None),
        })
    }

    fn arm(&self) {
        *self.target_suffix.lock().unwrap() = None;
        self.armed.store(true, Ordering::SeqCst);
    }

    async fn arm_suffix(&self, suffix: &str) {
        *self.hit_count.lock().await = 0;
        *self.target_suffix.lock().unwrap() = Some(suffix.to_string());
        self.armed.store(true, Ordering::SeqCst);
    }

    async fn rearm_suffix(&self, suffix: &str) {
        *self.hit_count.lock().await = 0;
        *self.target_suffix.lock().unwrap() = Some(suffix.to_string());
        self.armed.store(true, Ordering::SeqCst);
        self.release_notify.notify_waiters();
    }

    fn release(&self) {
        self.armed.store(false, Ordering::SeqCst);
        self.release_notify.notify_waiters();
    }

    async fn wait_until_paused(&self) {
        loop {
            let notified = self.hit_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if *self.hit_count.lock().await > 0 {
                return;
            }
            notified.await;
        }
    }

    async fn maybe_pause(&self, location: &ObjPath) {
        let path = location.as_ref();
        let matches = match self.target_suffix.lock().unwrap().as_deref() {
            Some(suffix) => path.ends_with(suffix),
            None => path.ends_with(".lance") || path.ends_with(".blob"),
        };
        if self.armed.load(Ordering::SeqCst) && matches {
            let notified = self.release_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut count = self.hit_count.lock().await;
                *count += 1;
            }
            self.hit_notify.notify_waiters();
            if self.armed.load(Ordering::SeqCst) {
                notified.await;
            }
        }
    }
}

#[derive(Debug)]
struct PausingStore {
    inner: Arc<dyn StorageBackend>,
    state: Arc<PauseState>,
}

impl fmt::Display for PausingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PausingStore({})", self.inner)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for PausingStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        if !options.head {
            self.state.maybe_pause(location).await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &ObjPath, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.state.maybe_pause(location).await;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, opts: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &ObjPath, to: &ObjPath, opts: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct PausingWrapper(Arc<PauseState>);

impl BackendWrapper for PausingWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(PausingStore {
            inner: original,
            state: self.0.clone(),
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum BlobRewritePath {
    UnmanagedPrepared,
    ManagedPrepared,
    LogicalConversion,
}

/// Mandatory Gate 2 Item #4: Covers ALL THREE Blob V2 payload-read paths
/// (`SidecarRewrite::prepare`, `preserve_managed_descriptors_with_reservation`, and
/// `descriptor_to_logical_blob_array`), verifying:
/// 1. Payload bytes are charged BEFORE `read_blob_files` completes (observed while paused);
/// 2. Reconciled transformed batch charge remains held during slow writer handoff;
/// 3. Reservations drop cleanly to 0 on both completion and mid-flight cancellation.
#[rstest]
#[case::unmanaged_prepared(BlobRewritePath::UnmanagedPrepared)]
#[case::managed_prepared(BlobRewritePath::ManagedPrepared)]
#[case::logical_conversion(BlobRewritePath::LogicalConversion)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_blob_v2_accounting_all_three_paths_pause_handoff_and_cancel(
    #[case] path: BlobRewritePath,
) {
    const INLINE_SIZE: usize = 8 * 1024;
    const ROWS: usize = 8;
    const EXPECTED_PAYLOAD_BYTES: u64 = (INLINE_SIZE * ROWS) as u64;

    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let blob_col = blob_field_with_options(
        "blob",
        true,
        BlobFieldOptions::default()
            .with_inline_size_threshold(16 * 1024)
            .with_dedicated_size_threshold(std::num::NonZeroUsize::new(64 * 1024).unwrap()),
    );
    let mut table_meta = HashMap::new();
    if matches!(path, BlobRewritePath::ManagedPrepared) {
        table_meta.insert(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string());
    }
    let schema = Arc::new(ArrowSchema::new_with_metadata(vec![blob_col], table_meta));
    let mut blobs = BlobArrayBuilder::new(ROWS);
    for r in 0..ROWS {
        blobs
            .push_bytes(vec![(r as u8).wrapping_add(1); INLINE_SIZE])
            .unwrap();
    }
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let _ = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            mode: WriteMode::Create,
            ..Default::default()
        })
        .execute_stream(reader)
        .await
        .unwrap();

    let pause = PauseState::new();
    let budget = Arc::new(ReadMemoryBudget::new(4 << 20));
    let session = Arc::new(TableSession::default().with_read_budget(budget.clone()));
    let store_params = StorageParams {
        backend_wrappers: vec![Arc::new(PausingWrapper(pause.clone()))],
        ..Default::default()
    };
    let table = TableBuilder::from_uri(uri)
        .with_session(session)
        .with_store_params(store_params)
        .load()
        .await
        .unwrap();
    let fragments = table.manifest.fragments.as_ref().clone();

    let mut rw = prepare_reader(&table, &fragments, Some(ROWS), None, false, None).unwrap();
    let input_batch = rw.batches.next().await.unwrap().unwrap();
    let descriptor_reserved = budget.reserved_bytes();
    assert!(descriptor_reserved > 0);

    let supports_prepared = !matches!(path, BlobRewritePath::LogicalConversion);
    let mut plan = BlobV2BatchRewritePlan::try_new(
        table.schema(),
        rw.batches.schema().as_ref(),
        false,
        supports_prepared,
    )
    .unwrap()
    .with_batch_reservation(rw.active_reservation.clone());
    if matches!(path, BlobRewritePath::UnmanagedPrepared) {
        plan = plan.with_sidecar_rewrite(Arc::new(SidecarRewrite::default()));
    }

    // Arm pause so `read_blob_files` pauses mid-read while we observe the pre-charge.
    pause.arm();
    let table_clone = table.clone();
    let active_res = rw.active_reservation.clone();
    let transform_handle = tokio::spawn(async move {
        let out = plan.transform_batch(&table_clone, input_batch).await?;
        active_res.update_bytes(unique_batch_memory_size(&out) as u64);
        lance_core::Result::Ok(out)
    });

    tokio::time::timeout(Duration::from_secs(10), pause.wait_until_paused())
        .await
        .expect("expected PausingStore to intercept read_blob_files");
    let paused_reserved = budget.reserved_bytes();
    assert!(
        paused_reserved >= descriptor_reserved + EXPECTED_PAYLOAD_BYTES,
        "path={path:?}: expected pre-charged reservation >= {} during paused blob read, got {paused_reserved}",
        descriptor_reserved + EXPECTED_PAYLOAD_BYTES
    );

    // Release read, verify reconciled charge holds during slow writer handoff against
    // independent expected payload bytes (LogicalConversion retains full materialized
    // payloads; Prepared paths retain descriptor + inline/staged payload metadata),
    // then drops to 0 after consumption.
    pause.release();
    let transformed = transform_handle.await.unwrap().unwrap();
    let reconciled = budget.reserved_bytes();
    let min_expected_handoff = match path {
        BlobRewritePath::LogicalConversion => EXPECTED_PAYLOAD_BYTES,
        BlobRewritePath::UnmanagedPrepared | BlobRewritePath::ManagedPrepared => {
            // Prepared output holds descriptor metadata plus inline/address columns.
            assert!(transformed.num_rows() == ROWS);
            1
        }
    };
    assert!(
        reconciled >= min_expected_handoff,
        "path={path:?}: expected reconciled reservation >= {min_expected_handoff} during slow writer handoff, got {reconciled}"
    );
    assert!(rw.batches.next().await.is_none());
    assert_eq!(budget.reserved_bytes(), 0);

    // Also verify mid-flight cancellation while paused releases all reservations to 0.
    let cancel_pause = PauseState::new();
    let cancel_store_params = StorageParams {
        backend_wrappers: vec![Arc::new(PausingWrapper(cancel_pause.clone()))],
        ..Default::default()
    };
    let cancel_table = TableBuilder::from_uri(uri)
        .with_session(Arc::new(
            TableSession::default().with_read_budget(budget.clone()),
        ))
        .with_store_params(cancel_store_params)
        .load()
        .await
        .unwrap();
    let mut cancel_rw = prepare_reader(
        &cancel_table,
        cancel_table.manifest.fragments.as_ref(),
        Some(ROWS),
        None,
        false,
        None,
    )
    .unwrap();
    let cancel_batch = cancel_rw.batches.next().await.unwrap().unwrap();
    let mut cancel_plan = BlobV2BatchRewritePlan::try_new(
        cancel_table.schema(),
        cancel_rw.batches.schema().as_ref(),
        false,
        supports_prepared,
    )
    .unwrap()
    .with_batch_reservation(cancel_rw.active_reservation.clone());
    if matches!(path, BlobRewritePath::UnmanagedPrepared) {
        cancel_plan = cancel_plan.with_sidecar_rewrite(Arc::new(SidecarRewrite::default()));
    }
    cancel_pause.arm();
    let cancel_handle = tokio::spawn({
        let table = cancel_table.clone();
        async move { cancel_plan.transform_batch(&table, cancel_batch).await }
    });
    tokio::time::timeout(Duration::from_secs(10), cancel_pause.wait_until_paused())
        .await
        .unwrap();
    cancel_handle.abort();
    let _ = cancel_handle.await;
    drop(cancel_rw);
    assert_released_eventually(&budget).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_lineage_spill_read_budget_accounting() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let b0 = make_wide_binary_batch(0, 16, 1024);
    let b1 = make_wide_binary_batch(16, 16, 1024);
    let table = write_fragments_table(uri, vec![b0, b1], LanceFileVersion::V2_2, true).await;
    let expected = read_ordered_id_payloads(&table).await;

    // Force row-lineage spill into the compacted data file via manifest config.
    let config_update = lance_table::transaction::UpdateMap {
        update_entries: vec![
            (
                INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_string(),
                Some("1".to_string()),
            )
                .into(),
        ],
        replace: false,
    };
    let _ = crate::CommitBuilder::new(&table)
        .execute(lance_table::transaction::Transaction::new(
            table.version_id(),
            lance_table::transaction::Operation::UpdateConfig {
                config_updates: Some(config_update),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: Default::default(),
            },
            None,
        ))
        .await
        .unwrap();

    let budget = Arc::new(ReadMemoryBudget::new(1 << 20));
    let session = Arc::new(TableSession::default().with_read_budget(budget.clone()));
    let mut budgeted = TableBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();
    compact_files(
        &mut budgeted,
        CompactionOptions {
            target_rows_per_fragment: 100,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(budgeted.count_fragments(), 1);
    assert_eq!(read_ordered_id_payloads(&budgeted).await, expected);
    assert!(budget.stats().peak_reserved_bytes > 0);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[rstest]
#[case::buffered(None, None, 1)]
#[case::tiny_batch(Some(1), None, 2)]
#[case::constrained(None, Some(1 << 30), 2)]
#[tokio::test]
async fn test_binary_copy_reuses_buffered_inputs(
    #[case] batch_bytes: Option<usize>,
    #[case] memory_limit: Option<u64>,
    #[case] expected_reads: usize,
) {
    let dir = TempStrDir::default();
    // A ranged input between two small files must not consume the next buffered reader.
    let batches = vec![
        make_wide_binary_batch(0, 4, 16),
        make_wide_binary_batch(4, 4096, 32),
        make_wide_binary_batch(4100, 4, 16),
    ];
    let uri = lance_io::storage::uri_to_url(dir.as_str())
        .unwrap()
        .as_str()
        .replacen("file:", "file-object-store:", 1);
    let mut table = write_fragments_table(&uri, batches, LanceFileVersion::V2_3, false).await;
    let expected = read_ordered_id_payloads(&table).await;
    let task = TaskData::rewrite_fragments(table.fragments().as_ref().clone());
    let options = CompactionOptions {
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        binary_copy_read_batch_bytes: batch_bytes,
        ..Default::default()
    };

    let store = table.storage(None).await.unwrap();
    let _ = store.io_stats_incremental();
    let result = rewrite_files_with_policy(
        &table,
        &task,
        &options,
        &CompactionHooks::default(),
        None,
        None,
        ConstrainedCompactionPolicy::from_cgroup_limit(memory_limit),
    )
    .await
    .unwrap();
    let stats = store.io_stats_incremental();
    for (i, file) in task.fragments.iter().flat_map(|f| &f.files).enumerate() {
        let size = u64::from(file.file_size_bytes.get().unwrap());
        assert_eq!(size > store.block_size() as u64, i == 1);
        let reads = stats
            .requests
            .iter()
            .filter(|r| {
                r.range.as_ref().is_some_and(|range| range.end == size)
                    && r.path.as_ref().ends_with(file.path.as_str())
            })
            .count();
        assert_eq!(
            reads,
            if i == 1 { 2 } else { expected_reads },
            "source {}",
            file.path
        );
    }

    commit_compaction(&mut table, vec![result], &options)
        .await
        .unwrap();
    assert_eq!(table.count_fragments(), 1);
    assert_eq!(read_ordered_id_payloads(&table).await, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_binary_copy_batched_column_buffers_and_oversized_page_parity() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    // Each fragment has a 16 KiB binary payload column (> 4 KiB read_batch_bytes), exercising
    // oversized single-page admission plus batched column-buffer reads.
    let batches = (0..4)
        .map(|f| make_wide_binary_batch(f * 8, 8, 2 * 1024))
        .collect();
    let mut table = write_fragments_table(uri, batches, LanceFileVersion::V2_1, false).await;
    let expected = read_ordered_id_payloads(&table).await;

    let opts = CompactionOptions {
        target_rows_per_fragment: 100,
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        binary_copy_read_batch_bytes: Some(4 * 1024),
        ..Default::default()
    };
    let plan = plan_compaction(&table, &opts).await.unwrap();
    assert_eq!(plan.num_tasks(), 1);
    let results: Vec<_> = futures::stream::iter(plan.compaction_tasks())
        .then(|task| {
            let table = &table;
            async move { task.execute(table).await }
        })
        .try_collect()
        .await
        .unwrap();
    commit_compaction(&mut table, results, &opts).await.unwrap();
    assert_eq!(table.count_fragments(), 1);
    assert_eq!(read_ordered_id_payloads(&table).await, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_shared_dictionary_and_binary_split_read_budget_accounting() {
    // Part A: 512 rows sharing a 32 MiB dictionary + narrow column (matches the V2.1
    // warm_dictionary_keeps_key_width_batching fixture shape). Under a constrained
    // policy with max_bytes = 8 MiB, shared dictionary values must NOT trigger
    // single-row splitting or repeated charging in ReadMemoryBudget.
    let dict_values = Arc::new(StringArray::from_iter_values(
        (0..32).map(|i| format!("{i:02}{}", "x".repeat(1 << 20))),
    ));
    let dict_keys: Int32Array = (0..512).map(|row| row % 32).collect();
    let dict_array = DictionaryArray::<Int32Type>::try_new(dict_keys, dict_values.clone()).unwrap();
    let narrow = StringArray::from_iter_values(std::iter::repeat_n("short", 512));
    let dict_batch = RecordBatch::try_from_iter([
        ("tag", Arc::new(dict_array) as ArrayRef),
        ("narrow", Arc::new(narrow) as ArrayRef),
    ])
    .unwrap();

    let dir = TempStrDir::default();
    let uri = dir.as_str();
    // Write TWO fragments (512 rows x 32 MiB shared dict each) so both the first
    // fragment and subsequent fragment admissions are exercised under ReadMemoryBudget.
    let _written = write_fragments_table(
        uri,
        vec![dict_batch.clone(), dict_batch.clone()],
        LanceFileVersion::V2_1,
        false,
    )
    .await;
    let budget = Arc::new(ReadMemoryBudget::new(256 << 20));
    let session = Arc::new(TableSession::default().with_read_budget(budget.clone()));
    let table = TableBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    let policy = ConstrainedCompactionPolicy {
        max_concurrent_tasks: 1,
        io_buffer_bytes: 4 * 1024 * 1024,
        batch_size_bytes: 4 * 1024 * 1024, // max_bytes = 8 MiB < 32 MiB shared dict
        writer_data_cache_bytes: 8 * 1024 * 1024,
        fragment_readahead: 1,
        decode_concurrency: 1,
    };

    // Subtest A1: Constrained V2.1 repack of a dictionary fragment must keep key-width
    // batching (1 decoded batch of 512 rows, 0 splits) rather than shrinking to 1-row batches.
    let frag0 = table.manifest.fragments[0].clone();
    let field_ids: Vec<i32> = table.schema().fields.iter().map(|f| f.id).collect();
    let repack_opts = CompactionOptions::default();
    let (repack_res, repack_stats) = Box::pin(with_repack_split_stats(
        execute_repack_with_targets_and_policy(
            &table,
            &frag0,
            &[RepackFileSpec {
                columns: field_ids,
                output_base_id: None,
            }],
            &HashMap::new(),
            &repack_opts,
            &CompactionHooks::default(),
            Some(policy),
        ),
    ))
    .await;
    let repack_res = repack_res.unwrap();
    assert_eq!(
        repack_stats.decoded_batches, 1,
        "constrained V2.1 dictionary repack must not shrink into multiple batches: {repack_stats:?}"
    );
    assert_eq!(repack_stats.split_batches, 0);
    let mut repacked = table.clone();
    commit_compaction(&mut repacked, vec![repack_res], &repack_opts)
        .await
        .unwrap();
    assert_eq!(repacked.count_rows().await.unwrap(), 1024);

    // Subtest A2: Two-fragment constrained rewrite under ReadMemoryBudget must neither
    // split the shared dictionary nor extrapolate dictionary bytes per-row into fragment 2.
    let task = TaskData {
        fragments: repacked.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts = CompactionOptions {
        target_rows_per_fragment: 2048,
        ..Default::default()
    };
    let (res, split_stats) = with_rewrite_split_stats(rewrite_files_with_policy(
        &repacked,
        &task,
        &opts,
        &CompactionHooks::default(),
        None,
        None,
        Some(policy),
    ))
    .await;
    let res = res.unwrap();
    assert_eq!(
        split_stats.split_batches, 0,
        "shared 32 MiB dictionary with tiny narrow column must not split into single-row batches: {split_stats:?}"
    );
    let peak = budget.stats().peak_reserved_bytes;
    // Across 2 fragments (fragment_readahead=1, decode_concurrency=1), 1x pages + 1x
    // 64 MiB Arrow capacity stays bounded (~96-130 MiB, never extrapolating to >= 2 GiB).
    assert!(
        (32 * 1024 * 1024..160 * 1024 * 1024).contains(&peak),
        "expected 32 MiB shared dictionary across 2 fragments to avoid per-row extrapolation, got peak={peak}"
    );
    let mut committed = repacked.clone();
    commit_compaction(&mut committed, vec![res], &opts)
        .await
        .unwrap();
    assert_eq!(committed.count_rows().await.unwrap(), 1024);
    assert_released_eventually(&budget).await;

    // Part B: Mixed batch with 8 MiB shared dictionary + 4 MiB Binary column split at
    // max_bytes = 1 MiB. Shared dictionary must be charged ONCE across all pieces and
    // held until the LAST piece drops, while exclusive Binary copies are charged during
    // coexistence and released piece-by-piece.
    let small_dict_values = Arc::new(StringArray::from_iter_values(
        (0..8).map(|i| format!("{i:02}{}", "d".repeat((1 << 20) - 2))),
    ));
    let small_dict_keys: Int32Array = (0..256).map(|row| row % 8).collect();
    let small_dict =
        DictionaryArray::<Int32Type>::try_new(small_dict_keys, small_dict_values).unwrap();
    let payloads: Vec<Vec<u8>> = (0..256)
        .map(|i| vec![(i & 0xff) as u8; 16 * 1024])
        .collect();
    let payload_refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mixed_batch = RecordBatch::try_from_iter([
        ("tag", Arc::new(small_dict) as ArrayRef),
        (
            "payload",
            Arc::new(BinaryArray::from(payload_refs)) as ArrayRef,
        ),
    ])
    .unwrap();
    let mixed_source_bytes = unique_batch_memory_size(&mixed_batch) as u64;
    let mixed_budget = Arc::new(ReadMemoryBudget::new(64 << 20));
    let mixed_reader = mixed_budget.reader(QueryId::unique());
    let mixed_res = mixed_reader.charge(mixed_source_bytes);
    let mut mixed_pieces =
        split_accounted_batch(mixed_batch, Some(mixed_res), 1024 * 1024).unwrap();
    assert!(
        (4..=8).contains(&mixed_pieces.len()),
        "expected 4..=8 multi-row pieces for 4 MiB splittable Binary, got {}",
        mixed_pieces.len()
    );
    let mixed_peak = mixed_budget.stats().peak_reserved_bytes;
    assert!(
        mixed_peak >= mixed_source_bytes + 3 * 1024 * 1024
            && mixed_peak < 2 * 8 * 1024 * 1024 + 8 * 1024 * 1024,
        "expected coexistence peak = 1x 8 MiB shared dict + source Binary + copied Binary, got {mixed_peak} (source={mixed_source_bytes})"
    );
    let after_source_drop = mixed_budget.reserved_bytes();
    assert!(
        (11 * 1024 * 1024..=13 * 1024 * 1024).contains(&after_source_drop),
        "expected post-split reserved ~= 8 MiB shared dict + 4 MiB exclusive Binary, got {after_source_drop}"
    );
    // Drop all but the last piece: each releases its exclusive Binary slice while the
    // 8 MiB shared dictionary remains accounted until the last piece drops.
    let mut prev_reserved = after_source_drop;
    while mixed_pieces.len() > 1 {
        let _ = mixed_pieces.remove(0);
        let cur = mixed_budget.reserved_bytes();
        assert!(
            cur < prev_reserved && cur >= 8 * 1024 * 1024,
            "expected exclusive piece release while retaining 8 MiB shared dict: prev={prev_reserved} cur={cur}"
        );
        prev_reserved = cur;
    }
    mixed_pieces.clear();
    assert_eq!(mixed_budget.reserved_bytes(), 0);

    // Part C: Pure Binary batch (4 MiB) — verify BOTH:
    // 1) A short 1-row slice retains accounting for the full 4 MiB backing allocation
    //    (matching `MemoryAccumulator`), and
    // 2) Splitting at max_bytes = 1 MiB charges source + deep-copied pieces simultaneously
    //    during coexistence.
    let binary_batch = make_wide_binary_batch(0, 256, 16 * 1024);
    let short_slice = binary_batch.slice(128, 1);
    assert!(
        unique_batch_memory_size(&short_slice) >= 4 * 1024 * 1024,
        "1-row slice must retain accounting for full 4 MiB parent allocation, got {}",
        unique_batch_memory_size(&short_slice)
    );
    let binary_source_bytes = unique_batch_memory_size(&binary_batch) as u64;
    let bin_budget = Arc::new(ReadMemoryBudget::new(64 << 20));
    let bin_reader = bin_budget.reader(QueryId::unique());
    let bin_res = bin_reader.charge(binary_source_bytes);
    let bin_pieces = split_accounted_batch(binary_batch, Some(bin_res), 1024 * 1024).unwrap();
    assert!(bin_pieces.len() >= 4);
    let copied_total: u64 = bin_pieces
        .iter()
        .map(|(p, _)| unique_batch_memory_size(p) as u64)
        .sum();
    let bin_peak = bin_budget.stats().peak_reserved_bytes;
    assert!(
        bin_peak >= binary_source_bytes + copied_total,
        "expected coexistence peak >= source ({binary_source_bytes}) + copied ({copied_total}), got {bin_peak}"
    );
    assert_eq!(bin_budget.reserved_bytes(), copied_total);
    drop(bin_pieces);
    assert_eq!(bin_budget.reserved_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_binary_copy_column_buffers_uncapped_vs_constrained() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let base_batch = make_wide_binary_batch(0, 8, 1024);
    let table = write_fragments_table(uri, vec![base_batch], LanceFileVersion::V2_1, false).await;

    // Synthesize a valid V2.1 source data file carrying TWO non-empty 9 MiB column-level
    // buffers on column 0 (18 MiB total > default 16 MiB `CompactionOptions::binary_copy_read_batch_bytes`)
    // so the real `rewrite_files_with_policy` path with default options is exercised on both
    // uncapped and constrained hosts.
    let orig_frag = &table.manifest.fragments[0];
    let orig_df = &orig_frag.files[0];
    let (store, orig_path) = table
        .view()
        .resolve_data_file_location(orig_df)
        .await
        .unwrap();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let orig_fs = scheduler
        .open_file_with_priority(&orig_path, 0, &orig_df.file_size_bytes)
        .await
        .unwrap();
    super::binary_copy::pipeline::check_column_batch_planning(orig_fs.clone());
    let orig_meta = LanceFileReader::read_all_metadata(&orig_fs).await.unwrap();

    let synth_name = "with_two_col_buffers.lance";
    let synth_path = table.data_dir().join(synth_name);
    let obj_writer = store.create(&synth_path).await.unwrap();
    let mut writer = file_versions::create_lazy_writer(
        ConcreteFileVersion::V2_1,
        obj_writer,
        FileWriterOptions::default(),
    )
    .unwrap();

    const COL_BUF_BYTES: usize = 9 * 1024 * 1024;
    let buf_a = vec![0xA5u8; COL_BUF_BYTES];
    let buf_b = vec![0x5Au8; COL_BUF_BYTES];
    let mut new_cols: Vec<Arc<ColumnInfo>> = Vec::new();
    for (col_idx, col) in orig_meta.column_infos.iter().enumerate() {
        let mut new_pages = Vec::new();
        for page in col.page_infos.iter() {
            let mut new_bufs = Vec::new();
            for &(off, sz) in page.buffer_offsets_and_sizes.iter() {
                if sz == 0 {
                    new_bufs.push((0, 0));
                } else {
                    let bytes = orig_fs.submit_single(off..(off + sz), 0).await.unwrap();
                    let (start, written) = writer.write_external_buffer(&bytes).await.unwrap();
                    new_bufs.push((start, written));
                }
            }
            new_pages.push(lance_encoding::decoder::PageInfo {
                num_rows: page.num_rows,
                priority: page.priority,
                encoding: page.encoding.clone(),
                buffer_offsets_and_sizes: Arc::from(new_bufs.into_boxed_slice()),
            });
        }
        let col_bufs = if col_idx == 0 {
            let b0 = writer.write_external_buffer(&buf_a).await.unwrap();
            let b1 = writer.write_external_buffer(&buf_b).await.unwrap();
            vec![b0, b1]
        } else {
            Vec::new()
        };
        new_cols.push(Arc::new(ColumnInfo::new(
            col.index,
            Arc::from(new_pages.into_boxed_slice()),
            col_bufs,
            col.encoding.clone(),
        )));
    }
    writer.write_external_buffer(&[]).await.unwrap();
    writer
        .initialize_with_external_columns(table.schema().clone(), &new_cols, orig_meta.num_rows)
        .unwrap();
    writer.finish().await.unwrap();

    let synth_size = store.size(&synth_path).await.unwrap();
    let mut synth_frag = orig_frag.clone();
    synth_frag.files[0].path = synth_name.to_string();
    synth_frag.files[0].file_size_bytes = CachedFileSize::new(synth_size as u64);
    let task = TaskData {
        fragments: vec![synth_frag],
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    // Default options keep `binary_copy_read_batch_bytes = Some(16 MiB)`.
    let default_opts = CompactionOptions {
        compaction_mode: Some(CompactionMode::ForceBinaryCopy),
        target_rows_per_fragment: 100,
        ..Default::default()
    };

    // Path 1: Uncapped host (`constrained_policy = None`) with default options preserves
    // the original single batched column-buffer request even though 9 + 9 = 18 MiB > 16 MiB.
    let (uncapped_res, uncapped_stats) =
        with_binary_copy_col_buffer_stats(rewrite_files_with_policy(
            &table,
            &task,
            &default_opts,
            &CompactionHooks::default(),
            None,
            None,
            None,
        ))
        .await;
    let uncapped_out = uncapped_res.unwrap().new_fragments;
    assert_eq!(uncapped_stats.read_calls, 1);
    assert_eq!(uncapped_stats.max_ranges_per_call, 2);
    assert_eq!(
        uncapped_stats.max_bytes_per_call,
        (2 * COL_BUF_BYTES) as u64
    );

    // Path 2: Constrained host (`io_buffer_bytes = 10 MiB`) batches into two 9 MiB requests.
    let constrained_policy = ConstrainedCompactionPolicy {
        max_concurrent_tasks: 1,
        io_buffer_bytes: 10 * 1024 * 1024,
        batch_size_bytes: 4 * 1024 * 1024,
        writer_data_cache_bytes: 8 * 1024 * 1024,
        fragment_readahead: 1,
        decode_concurrency: 1,
    };
    let (constrained_res, constrained_stats) =
        with_binary_copy_col_buffer_stats(rewrite_files_with_policy(
            &table,
            &task,
            &default_opts,
            &CompactionHooks::default(),
            None,
            None,
            Some(constrained_policy),
        ))
        .await;
    let constrained_out = constrained_res.unwrap().new_fragments;
    assert_eq!(constrained_stats.read_calls, 2);
    assert_eq!(constrained_stats.max_ranges_per_call, 1);
    assert_eq!(constrained_stats.max_bytes_per_call, COL_BUF_BYTES as u64);

    // Verify both outputs preserved both 9 MiB column-level buffers byte-for-byte.
    for out_frags in [&uncapped_out, &constrained_out] {
        assert_eq!(out_frags.len(), 1);
        let out_df = &out_frags[0].files[0];
        let (out_store, out_path) = table
            .view()
            .resolve_data_file_location(out_df)
            .await
            .unwrap();
        let out_sched = ScanScheduler::new(
            out_store.clone(),
            SchedulerConfig::max_bandwidth(&out_store),
        );
        let out_fs = out_sched
            .open_file_with_priority(&out_path, 0, &out_df.file_size_bytes)
            .await
            .unwrap();
        let out_meta = LanceFileReader::read_all_metadata(&out_fs).await.unwrap();
        let col0_bufs = &out_meta.column_infos[0].buffer_offsets_and_sizes;
        assert_eq!(col0_bufs.len(), 2);
        let got_a = out_fs
            .submit_single(col0_bufs[0].0..(col0_bufs[0].0 + col0_bufs[0].1), 0)
            .await
            .unwrap();
        let got_b = out_fs
            .submit_single(col0_bufs[1].0..(col0_bufs[1].0 + col0_bufs[1].1), 0)
            .await
            .unwrap();
        assert_eq!(got_a.as_ref(), buf_a.as_slice());
        assert_eq!(got_b.as_ref(), buf_b.as_slice());
    }
}

fn make_incompressible_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for chunk in out.chunks_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bytes = state.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    out
}

fn make_incompressible_utf8(seed: u64, len: usize) -> String {
    // 64-char ASCII alphabet with high entropy per byte (~6 bits/byte) so general
    // block compressors cannot collapse it while remaining 100% valid UTF-8.
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = Vec::with_capacity(len);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let mut word = state;
        for _ in 0..10 {
            if out.len() == len {
                break;
            }
            out.push(ALPHABET[(word & 0x3f) as usize]);
            word >>= 6;
        }
    }
    String::from_utf8(out).unwrap()
}

async fn total_table_stored_bytes(table: &Table) -> u64 {
    let mut total = 0u64;
    for frag in table.get_fragments() {
        for df in &frag.metadata().files {
            if let Some(sz) = df.file_size_bytes.get() {
                total += sz.get();
            } else {
                let (store, path) = table.view().resolve_data_file_location(df).await.unwrap();
                total += store.size(&path).await.unwrap() as u64;
            }
        }
    }
    total
}

async fn read_ordered_id_var_payloads(table: &Table) -> Vec<(i64, Vec<u8>)> {
    let mut rows = Vec::new();
    for fragment in table.get_fragments() {
        let reader = fragment
            .open(table.schema(), Default::default())
            .await
            .unwrap();
        let stream = reader.read_all(1024).await.unwrap();
        let batches: Vec<RecordBatch> = stream.buffered(1).try_collect().await.unwrap();
        for batch in batches {
            let ids = batch["id"].as_primitive::<Int64Type>();
            match batch["payload"].data_type() {
                DataType::Binary => {
                    let col = batch["payload"].as_binary::<i32>();
                    for i in 0..batch.num_rows() {
                        rows.push((ids.value(i), col.value(i).to_vec()));
                    }
                }
                DataType::LargeBinary => {
                    let col = batch["payload"].as_binary::<i64>();
                    for i in 0..batch.num_rows() {
                        rows.push((ids.value(i), col.value(i).to_vec()));
                    }
                }
                DataType::Utf8 => {
                    let col = batch["payload"].as_string::<i32>();
                    for i in 0..batch.num_rows() {
                        rows.push((ids.value(i), col.value(i).as_bytes().to_vec()));
                    }
                }
                DataType::LargeUtf8 => {
                    let col = batch["payload"].as_string::<i64>();
                    for i in 0..batch.num_rows() {
                        rows.push((ids.value(i), col.value(i).as_bytes().to_vec()));
                    }
                }
                other => panic!("unexpected payload data type: {other:?}"),
            }
        }
    }
    rows
}

fn make_dict_var_batch(
    data_type: &DataType,
    start_id: i64,
    rows: usize,
    b0: &[u8],
    b1: &[u8],
    s0: &str,
    s1: &str,
) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", data_type.clone(), false),
    ]));
    let ids: Vec<i64> = (start_id..start_id + rows as i64).collect();
    let payload: ArrayRef = match data_type {
        DataType::Binary => Arc::new(BinaryArray::from_iter_values((0..rows).map(|i| {
            if (start_id as usize + i).is_multiple_of(2) {
                b0
            } else {
                b1
            }
        }))),
        DataType::LargeBinary => Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
            (0..rows).map(|i| {
                if (start_id as usize + i).is_multiple_of(2) {
                    b0
                } else {
                    b1
                }
            }),
        )),
        DataType::Utf8 => Arc::new(StringArray::from_iter_values((0..rows).map(|i| {
            if (start_id as usize + i).is_multiple_of(2) {
                s0
            } else {
                s1
            }
        }))),
        DataType::LargeUtf8 => Arc::new(arrow_array::LargeStringArray::from_iter_values(
            (0..rows).map(|i| {
                if (start_id as usize + i).is_multiple_of(2) {
                    s0
                } else {
                    s1
                }
            }),
        )),
        other => panic!("unsupported variable-width type: {other:?}"),
    };
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(ids)), payload]).unwrap()
}

#[rstest]
#[case::large_binary_384m(DataType::LargeBinary, 384 << 20)]
#[case::binary_384m(DataType::Binary, 384 << 20)]
#[case::utf8_1024m(DataType::Utf8, 1024 << 20)]
#[case::large_binary_1536m(DataType::LargeBinary, 1536 << 20)]
#[case::binary_1536m(DataType::Binary, 1536 << 20)]
#[case::utf8_1536m(DataType::Utf8, 1536 << 20)]
#[case::large_utf8_1536m(DataType::LargeUtf8, 1536 << 20)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_constrained_v22_compaction_preserves_wide_dictionary_storage(
    #[case] data_type: DataType,
    #[case] host_budget_bytes: u64,
) {
    // 4 fragments x 180 rows = 720 rows of alternating 256 KiB incompressible values
    // (mirrors one `dict_compact_52` task under `< 2 GiB` ConstrainedCompactionPolicy).
    // Before LD-1981, V2.2 compaction blew up stored bytes ~89x (~2 MiB -> ~180 MiB).
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let b0 = make_incompressible_bytes(101, 256 * 1024);
    let b1 = make_incompressible_bytes(202, 256 * 1024);
    let s0 = make_incompressible_utf8(303, 256 * 1024);
    let s1 = make_incompressible_utf8(404, 256 * 1024);

    let batches: Vec<RecordBatch> = (0..4)
        .map(|f| make_dict_var_batch(&data_type, f * 180, 180, &b0, &b1, &s0, &s1))
        .collect();
    let seeded = write_fragments_table(uri, batches, LanceFileVersion::V2_2, false).await;
    let pre_stored = total_table_stored_bytes(&seeded).await;
    let expected = read_ordered_id_var_payloads(&seeded).await;

    let policy = ConstrainedCompactionPolicy::from_cgroup_limit(Some(host_budget_bytes))
        .expect("< 2 GiB host budget must activate ConstrainedCompactionPolicy");
    let read_budget = Arc::new(ReadMemoryBudget::new(policy.batch_size_bytes * 8));
    let session = Arc::new(TableSession::default().with_read_budget(read_budget.clone()));
    let table = TableBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    let task = TaskData {
        fragments: table.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts = CompactionOptions {
        target_rows_per_fragment: 720,
        ..Default::default()
    };

    let rewrite = rewrite_files_with_policy(
        &table,
        &task,
        &opts,
        &CompactionHooks::default(),
        None,
        None,
        Some(policy),
    )
    .await
    .unwrap();
    let mut compacted = table.clone();
    commit_compaction(&mut compacted, vec![rewrite], &opts)
        .await
        .unwrap();

    assert_eq!(compacted.count_fragments(), 1);
    let post_stored = total_table_stored_bytes(&compacted).await;
    assert!(
        post_stored <= pre_stored.saturating_mul(2),
        "expected post_stored ({post_stored}) <= 2 * pre_stored ({pre_stored}) for {data_type:?} under {} MiB",
        host_budget_bytes >> 20
    );
    assert_eq!(read_ordered_id_var_payloads(&compacted).await, expected);
    assert_released_eventually(&read_budget).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_constrained_v22_compaction_cardinality_shift_and_incompressible() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let b0 = make_incompressible_bytes(701, 256 * 1024);
    let b1 = make_incompressible_bytes(702, 256 * 1024);

    // Fragment 0..1: low-cardinality alternating 256 KiB values (2 x 120 rows).
    // Fragment 2: high-cardinality unique 64 KiB incompressible values (32 rows).
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("payload", DataType::LargeBinary, false),
    ]));
    let f0 = make_dict_var_batch(&DataType::LargeBinary, 0, 120, &b0, &b1, "", "");
    let f1 = make_dict_var_batch(&DataType::LargeBinary, 120, 120, &b0, &b1, "", "");
    let unique_payloads: Vec<Vec<u8>> = (0..32)
        .map(|i| make_incompressible_bytes(9000 + i as u64, 64 * 1024))
        .collect();
    let f2 = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(240..272)),
            Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
                unique_payloads.iter().map(Vec::as_slice),
            )),
        ],
    )
    .unwrap();

    let seeded = write_fragments_table(uri, vec![f0, f1, f2], LanceFileVersion::V2_2, false).await;
    let pre_stored = total_table_stored_bytes(&seeded).await;
    let expected = read_ordered_id_var_payloads(&seeded).await;

    let policy = ConstrainedCompactionPolicy::from_cgroup_limit(Some(384 << 20)).unwrap();
    let read_budget = Arc::new(ReadMemoryBudget::new(policy.batch_size_bytes * 8));
    let session = Arc::new(TableSession::default().with_read_budget(read_budget.clone()));
    let table = TableBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();

    let task = TaskData {
        fragments: table.manifest.fragments.as_ref().clone(),
        kind: CompactionTaskKind::RewriteFragments,
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let opts = CompactionOptions {
        target_rows_per_fragment: 500,
        ..Default::default()
    };

    let rewrite = rewrite_files_with_policy(
        &table,
        &task,
        &opts,
        &CompactionHooks::default(),
        None,
        None,
        Some(policy),
    )
    .await
    .unwrap();
    let mut compacted = table.clone();
    commit_compaction(&mut compacted, vec![rewrite], &opts)
        .await
        .unwrap();

    let post_stored = total_table_stored_bytes(&compacted).await;
    assert!(
        post_stored <= pre_stored.saturating_mul(2),
        "cardinality shift post_stored ({post_stored}) exceeded 2x pre_stored ({pre_stored})"
    );
    assert_eq!(read_ordered_id_var_payloads(&compacted).await, expected);
    assert_released_eventually(&read_budget).await;
}
