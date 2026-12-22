// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Regression test: a small partial-schema upsert into a table of wide rows
//! must run under a memory pool far smaller than the table, through both the
//! non-indexed plan and the covering-index take path, without holding the
//! table in memory.
//!
//! The non-indexed case builds the hash table from the small source and streams
//! the target in budgeted batches. The covering-index case uses the index to
//! fetch matching target rows.
//!
//! This file must stay a single-test integration binary: the merge reads the
//! pool size from the process-global `LANCE_MEM_POOL_SIZE`, so a sibling test
//! could race the `set_var` or inherit the tiny pool.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};

use arrow_array::types::UInt32Type;
use arrow_array::{Array, BinaryArray, RecordBatch, RecordBatchIterator, StringArray, UInt32Array};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched, WriteParams,
};
use lance::index::DatasetIndexExt;
use lance_datafusion::exec::LanceExecutionOptions;
use lance_datagen::{BatchCount, ByteCount, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

/// Counts live heap bytes so a merge's peak can be asserted, not just the
/// pool's view of it: the target scan is not pool-tracked.
struct CountingAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_BYTES_SEEN: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed)
            + layout.size() as isize;
        PEAK_BYTES_SEEN.fetch_max(live, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const MEM_POOL_SIZE: u64 = 48 * 1024 * 1024;
const ROW_BYTES: u64 = 1024 * 1024;
const ROWS_PER_FRAGMENT: usize = 8;
/// One fragment is written before the index, the rest appended after it.
const FRAGMENTS: u32 = 25;
const ROWS: usize = ROWS_PER_FRAGMENT * FRAGMENTS as usize;
/// Heap growth allowed during a merge; the table is 200 MiB.
const PEAK_BYTES: isize = 128 * 1024 * 1024;
const NEW_BYTE: u8 = 0x42;
const MIB: u64 = 1024 * 1024;

/// Runs a merge and returns its result with the heap growth at its peak.
async fn measure<T>(merge: impl std::future::Future<Output = T>) -> (T, isize) {
    let live_before = LIVE_BYTES.load(Ordering::Relaxed);
    PEAK_BYTES_SEEN.store(live_before, Ordering::Relaxed);
    let result = merge.await;
    (
        result,
        PEAK_BYTES_SEEN.load(Ordering::Relaxed) - live_before,
    )
}

/// Heap growth a plan-path merge may add under a `pool_bytes` pool: the pool,
/// the target scan's I/O buffer (a quarter of the pool, at least 16 MiB) and
/// decoded batches (a quarter of the pool), one copy of a source batch in
/// flight (source batches are not pool-tracked), and 16 MiB for everything
/// else.
fn allowed_growth(pool_bytes: u64, source_batch_bytes: u64) -> isize {
    let scan_io = (pool_bytes / 4).max(16 * MIB);
    (pool_bytes + scan_io + pool_bytes / 4 + source_batch_bytes + 16 * MIB) as isize
}

fn rows(first_key: u32, fragments: u32) -> impl arrow_array::RecordBatchReader {
    gen_batch()
        .col("key", array::step_custom::<UInt32Type>(first_key, 1))
        .col(
            "payload",
            array::rand_varbin(ByteCount::from(ROW_BYTES), ByteCount::from(ROW_BYTES)),
        )
        .col("tag", array::fill_utf8("old".to_string()))
        .into_reader_rows(
            RowCount::from(ROWS_PER_FRAGMENT as u64),
            BatchCount::from(fragments),
        )
}

/// Rows of `key`, `payload` and `tag`, with one payload and one tag for all.
fn wide_batch(keys: std::ops::Range<u32>, payload: &[u8], tag: &str) -> RecordBatch {
    let rows = keys.len();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("payload", DataType::Binary, true),
            Field::new("tag", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(UInt32Array::from_iter_values(keys)),
            Arc::new(BinaryArray::from(vec![payload; rows])),
            Arc::new(StringArray::from(vec![tag; rows])),
        ],
    )
    .unwrap()
}

fn reader(batch: &RecordBatch) -> RecordBatchIterator<Vec<Result<RecordBatch, ArrowError>>> {
    RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema())
}

async fn write(batch: &RecordBatch) -> Arc<Dataset> {
    Arc::new(
        Dataset::write(reader(batch), "memory://", None)
            .await
            .unwrap(),
    )
}

/// Updates matched rows with every source column and inserts nothing.
fn update_all(
    dataset: Arc<Dataset>,
    write_mode: MergeInsertWriteMode,
    use_index: bool,
) -> lance::dataset::MergeInsertJob {
    MergeInsertBuilder::try_new(dataset, vec!["key".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(write_mode)
        .use_index(use_index)
        .try_build()
        .unwrap()
}

async fn create_key_index(dataset: &mut Dataset) {
    dataset
        .create_index(
            &["key"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            true,
        )
        .await
        .unwrap();
}

/// Upserts a new `payload` for four keys of one appended fragment, so the
/// target side of the merge carries the wide column while the column patch
/// touches one fragment; `tag` stays on the target. Returns the peak heap
/// growth during the merge.
async fn upsert(dataset: Arc<Dataset>, write_mode: MergeInsertWriteMode) -> (Arc<Dataset>, isize) {
    let source = wide_batch(40..44, &[NEW_BYTE; ROW_BYTES as usize], "")
        .project(&[0, 1])
        .unwrap();
    let job = update_all(dataset, write_mode, true);
    let (result, peak) = measure(job.execute_reader(reader(&source))).await;
    let (dataset, stats) = result.unwrap();
    assert_eq!(stats.num_updated_rows, 4);
    assert_eq!(stats.num_inserted_rows, 0);
    (dataset, peak)
}

async fn check(dataset: &Dataset) {
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .project(&["payload", "tag"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut rows = 0;
    let mut replaced = 0;
    for batch in batches {
        let payload = batch["payload"]
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        let tag = batch["tag"].as_any().downcast_ref::<StringArray>().unwrap();
        for i in 0..batch.num_rows() {
            assert_eq!(payload.value(i).len() as u64, ROW_BYTES);
            assert_eq!(tag.value(i), "old");
            if payload.value(i).iter().all(|byte| *byte == NEW_BYTE) {
                replaced += 1;
            }
        }
        rows += batch.num_rows();
    }
    assert_eq!(rows, ROWS);
    assert_eq!(replaced, 4);
}

async fn tag_counts(dataset: &Dataset) -> (usize, usize) {
    let batch = dataset
        .scan()
        .project(&["tag"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let tags = batch["tag"].as_any().downcast_ref::<StringArray>().unwrap();
    tags.iter().fold((0, 0), |(new, old), tag| match tag {
        Some("new") => (new + 1, old),
        Some("old") => (new, old + 1),
        other => panic!("unexpected tag {other:?}"),
    })
}

#[tokio::test]
async fn test_partial_upsert_into_wide_rows_fits_pool() {
    unsafe {
        std::env::set_var("LANCE_MEM_POOL_SIZE", MEM_POOL_SIZE.to_string());
        std::env::remove_var("LANCE_BYPASS_SPILLING");
    }
    // The merge builds its execution options from the env vars above; fail
    // loudly if that plumbing changes, or the pool would be the default one.
    let options = LanceExecutionOptions {
        use_spilling: true,
        ..Default::default()
    };
    assert_eq!(options.mem_pool_size(), MEM_POOL_SIZE);
    assert!(options.use_spilling());

    // 200 rows x 1 MiB in 25 fragments: the table is four times the pool, the
    // source 4 rows. The btree is created after the plan-path checks and covers
    // every fragment for the final take-path check.
    let write_params = WriteParams {
        max_rows_per_file: ROWS_PER_FRAGMENT,
        ..Default::default()
    };
    let mut dataset = Dataset::write(rows(0, 1), "memory://", Some(write_params.clone()))
        .await
        .unwrap();
    dataset
        .append(
            rows(ROWS_PER_FRAGMENT as u32, FRAGMENTS - 1),
            Some(write_params),
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), FRAGMENTS as usize);

    // Row rewrite: the plan path, which fills `payload` from the target side
    // of the join.
    let (dataset, peak) = upsert(Arc::new(dataset), MergeInsertWriteMode::RewriteRows).await;
    check(&dataset).await;
    assert!(peak < PEAK_BYTES, "plan path held {peak} bytes");

    // Column patch on the plan path: the target scan carries only the key.
    let (dataset, peak) = upsert(dataset, MergeInsertWriteMode::RewriteColumns).await;
    check(&dataset).await;
    assert!(
        peak < PEAK_BYTES,
        "RewriteColumns plan path held {peak} bytes"
    );

    // Covering index: the take path.
    let mut dataset = Arc::unwrap_or_clone(dataset);
    create_key_index(&mut dataset).await;
    let (dataset, peak) = upsert(Arc::new(dataset), MergeInsertWriteMode::Auto).await;
    check(&dataset).await;
    assert!(
        peak < PEAK_BYTES,
        "covering-index take path held {peak} bytes"
    );

    // The source can be larger than both the target and the pool. Building the
    // source would fail even though the small target fits comfortably: a
    // full-schema merge projects only the target's fixed-width key and row
    // locators, so the target's build size is known and it builds directly.
    unsafe {
        std::env::set_var("LANCE_MEM_POOL_SIZE", (16 * 1024 * 1024).to_string());
    }
    let source_payload = vec![NEW_BYTE; ROW_BYTES as usize];
    let source_rows = 64;
    let source = wide_batch(0..source_rows, &source_payload, "new");
    let target_rows = 4;
    let target = gen_batch()
        .col("key", array::step::<UInt32Type>())
        .col(
            "payload",
            array::rand_varbin(ByteCount::from(ROW_BYTES), ByteCount::from(ROW_BYTES)),
        )
        .col("tag", array::fill_utf8("old".to_string()))
        .into_reader_rows(RowCount::from(target_rows), BatchCount::from(1));
    let dataset = Arc::new(Dataset::write(target, "memory://", None).await.unwrap());

    let version_before = dataset.version().version;
    let job = update_all(dataset, MergeInsertWriteMode::Auto, false);
    let (result, peak) = measure(job.execute_reader(reader(&source))).await;
    let (dataset, stats) = result.unwrap();
    // The source is one 64 MiB batch.
    let allowed = allowed_growth(16 * MIB, source.get_array_memory_size() as u64);
    assert!(
        peak < allowed,
        "target build of {target_rows} rows held {peak} bytes, allowed {allowed}"
    );
    assert_eq!(stats.num_updated_rows, target_rows);
    assert_eq!(
        dataset.count_rows(None).await.unwrap(),
        target_rows as usize
    );
    assert_eq!(dataset.version().version, version_before + 1);
    assert_eq!(tag_counts(&dataset).await, (target_rows as usize, 0));

    // Repeated payloads compress the target far below its decoded size. A
    // partial-schema row rewrite must decode the omitted payload from the
    // target for the rows it updates, without holding the decoded target.
    let compressed_rows = 32;
    let dataset = write(&wide_batch(0..compressed_rows, &source_payload, "old")).await;
    let compressed_source_rows = 2;
    let compressed_source = wide_batch(0..compressed_source_rows, &[], "new")
        .project(&[0, 2])
        .unwrap();
    let version_before = dataset.version().version;
    let job = update_all(dataset, MergeInsertWriteMode::RewriteRows, false);
    let (result, peak) = measure(job.execute_reader(reader(&compressed_source))).await;
    let (dataset, stats) = result.unwrap();
    let allowed = allowed_growth(16 * MIB, compressed_source.get_array_memory_size() as u64);
    assert!(
        peak < allowed,
        "compressed row rewrite held {peak} bytes, allowed {allowed}"
    );
    assert_eq!(stats.num_updated_rows, compressed_source_rows as u64);
    assert_eq!(
        dataset.count_rows(None).await.unwrap(),
        compressed_rows as usize
    );
    assert_eq!(dataset.version().version, version_before + 1);
    assert_eq!(
        tag_counts(&dataset).await,
        (
            compressed_source_rows as usize,
            (compressed_rows - compressed_source_rows) as usize
        )
    );
    let rewritten = dataset
        .scan()
        .filter("tag = 'new'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let payloads = rewritten["payload"]
        .as_any()
        .downcast_ref::<BinaryArray>()
        .unwrap();
    assert!(
        payloads
            .iter()
            .all(|payload| payload == Some(source_payload.as_slice()))
    );

    // A string key leaves the target's build size unknown, so a replayable
    // source builds first. It is larger than the pool, so that build fails and
    // the merge retries once with the small target as the build side.
    let string_key_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("payload", DataType::Binary, true),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let string_keys = |count: usize| {
        Arc::new(StringArray::from_iter_values(
            (0..count).map(|key| format!("key-{key}")),
        ))
    };
    let string_target_rows = 4usize;
    let string_target = RecordBatch::try_new(
        string_key_schema.clone(),
        vec![
            string_keys(string_target_rows),
            Arc::new(BinaryArray::from_vec(vec![&[]; string_target_rows])),
            Arc::new(StringArray::from(vec!["old"; string_target_rows])),
        ],
    )
    .unwrap();
    let dataset = write(&string_target).await;
    let string_source = RecordBatch::try_new(
        string_key_schema.clone(),
        vec![
            string_keys(source_rows as usize),
            Arc::new(BinaryArray::from(vec![
                source_payload.as_slice();
                source_rows as usize
            ])),
            Arc::new(StringArray::from(vec!["new"; source_rows as usize])),
        ],
    )
    .unwrap();
    let version_before = dataset.version().version;
    let job = update_all(dataset, MergeInsertWriteMode::Auto, false);
    let (result, peak) = measure(job.execute_reader(reader(&string_source))).await;
    let (dataset, stats) = result.unwrap();
    let allowed = allowed_growth(16 * MIB, string_source.get_array_memory_size() as u64);
    assert!(
        peak < allowed,
        "source build and target retry held {peak} bytes, allowed {allowed}"
    );
    assert_eq!(stats.num_updated_rows, string_target_rows as u64);
    assert_eq!(dataset.version().version, version_before + 1);
    assert_eq!(tag_counts(&dataset).await, (string_target_rows, 0));

    // Source replay and patch staging must share one operation-scoped disk
    // quota across every attempt.
    let scratch = tempfile::tempdir().unwrap();
    unsafe {
        std::env::set_var("TMPDIR", scratch.path());
        std::env::set_var("LANCE_MEM_POOL_SIZE", (512 * 1024 * 1024).to_string());
        std::env::set_var(
            "LANCE_MAX_TEMP_DIRECTORY_SIZE",
            (160 * 1024 * 1024).to_string(),
        );
        std::env::remove_var("LANCE_BYPASS_SPILLING");
    }
    let quota_rows = 112;
    let dataset = write(&wide_batch(0..quota_rows, &[], "old")).await;
    let source = wide_batch(0..quota_rows, &source_payload, "")
        .project(&[0, 1])
        .unwrap();
    let result = update_all(dataset, MergeInsertWriteMode::RewriteColumns, false)
        .execute_reader(reader(&source))
        .await;
    match result {
        Ok((dataset, stats)) => panic!(
            "merge succeeded despite replay plus patch staging exceeding 160 MiB: \
             version={}, updated={}",
            dataset.version().version,
            stats.num_updated_rows,
        ),
        Err(error) => assert!(
            error.to_string().contains("allowable limit"),
            "unexpected error: {error}"
        ),
    }
}
