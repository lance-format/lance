// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Benchmark for MemWAL replay throughput.
//!
//! Two scenarios:
//! 1. **Raw `WalTailer::read_entry`**: time the cost of pulling N WAL
//!    entries off storage one at a time. This is the lower bound for any
//!    higher-level replay (e.g. `ShardWriter::open` MemTable-mode replay).
//! 2. **`ShardWriter::open` end-to-end replay** in MemTable mode: open a
//!    shard whose previous writer left N un-flushed WAL entries on disk,
//!    measuring how long it takes for `open` to return (replay reads +
//!    MemTable inserts + index updates).
//!
//! ## Running against S3
//!
//! ```bash
//! export AWS_DEFAULT_REGION=us-east-1
//! export DATASET_PREFIX=s3://your-bucket/bench/mem_wal_replay
//! cargo bench --bench mem_wal_replay
//! ```
//!
//! ## Running against local filesystem (with temp directory)
//!
//! ```bash
//! cargo bench --bench mem_wal_replay
//! ```
//!
//! ## Configuration
//!
//! - `DATASET_PREFIX`: Base URI for datasets (optional, e.g. s3://bucket/prefix or /tmp/bench).
//!   If not set, uses a temporary directory.
//! - `NUM_ENTRIES`: Number of WAL entries to write before the replay run (default: 1000)
//! - `BATCH_SIZE`: Rows per WAL entry (default: 20)
//! - `ROW_TEXT_BYTES`: Minimum text payload bytes per row (default: 0)
//! - `SAMPLE_SIZE`: Number of benchmark iterations (default: 10, minimum: 10)

#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use futures::{TryStreamExt, stream};
use lance::dataset::mem_wal::util::{shard_base_path, shard_wal_path, wal_entry_filename};
use lance::dataset::mem_wal::{
    DatasetMemWalExt, ShardManifestStore, ShardWriterConfig, WalAppender, WalTailer,
};
use lance::dataset::{Dataset, WriteParams};
use lance_io::object_store::ObjectStore;
use object_store::path::Path;
use tracing_subscriber::fmt::format::FmtSpan;
use uuid::Uuid;

use arrow_array::RecordBatchIterator;

/// Default number of WAL entries to write before replay.
const DEFAULT_NUM_ENTRIES: usize = 1000;

/// Default rows per WAL entry.
const DEFAULT_BATCH_SIZE: usize = 20;

fn get_num_entries() -> usize {
    std::env::var("NUM_ENTRIES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_NUM_ENTRIES)
}

fn get_batch_size() -> usize {
    std::env::var("BATCH_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_BATCH_SIZE)
}

fn get_sample_size() -> usize {
    std::env::var("SAMPLE_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10)
        .max(10)
}

fn get_dataset_prefix() -> String {
    std::env::var("DATASET_PREFIX").unwrap_or_else(|_| {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp directory");
        let path = temp_dir.path().to_string_lossy().to_string();
        std::mem::forget(temp_dir);
        format!("file://{}", path)
    })
}

fn get_storage_label(prefix: &str) -> &'static str {
    if prefix.starts_with("s3://") {
        "s3"
    } else if prefix.starts_with("gs://") {
        "gcs"
    } else if prefix.starts_with("az://") {
        "azure"
    } else {
        "local"
    }
}

fn create_test_schema() -> Arc<ArrowSchema> {
    let id_meta: std::collections::HashMap<String, String> = [(
        "lance-schema:unenforced-primary-key".to_string(),
        "1".to_string(),
    )]
    .into_iter()
    .collect();
    Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_meta),
        Field::new("text", DataType::Utf8, true),
    ]))
}

fn create_test_batch(
    schema: &Arc<ArrowSchema>,
    start_id: i64,
    num_rows: usize,
    row_text_bytes: usize,
) -> RecordBatch {
    let ids: Vec<i64> = (start_id..start_id + num_rows as i64).collect();
    let texts: Vec<String> = (0..num_rows)
        .map(|i| {
            let mut text = format!("row_{}", start_id + i as i64);
            text.extend(std::iter::repeat_n(
                'x',
                row_text_bytes.saturating_sub(text.len()),
            ));
            text
        })
        .collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(texts)),
        ],
    )
    .unwrap()
}

/// Build a base Lance dataset and initialize MemWAL on it. Returns the
/// dataset URI.
async fn setup_dataset(schema: &Arc<ArrowSchema>, name: &str, dataset_prefix: &str) -> String {
    let dataset_uri = if let Some(stripped) = dataset_prefix.strip_prefix("file://") {
        format!("file://{}/{}", stripped, name)
    } else {
        format!("{}/{}", dataset_prefix.trim_end_matches('/'), name)
    };

    // Seed an empty Lance dataset (one tiny batch). Keeps `Dataset::open`
    // happy and lets us call `initialize_mem_wal`.
    let initial = create_test_batch(schema, -1, 1, 0);
    let reader = RecordBatchIterator::new(vec![Ok(initial)].into_iter(), schema.clone());
    let mut dataset = Dataset::write(
        reader,
        &dataset_uri,
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            mode: lance::dataset::WriteMode::Create,
            ..Default::default()
        }),
    )
    .await
    .expect("Failed to seed dataset");

    dataset
        .initialize_mem_wal()
        .execute()
        .await
        .expect("Failed to initialize MemWAL");

    dataset_uri
}

struct ReplayFixture {
    dataset: Dataset,
    store: Arc<ObjectStore>,
    base: Path,
    dir_id: String,
    shard_spec_id: u32,
    source_shard: Uuid,
    num_entries: usize,
    total_rows: usize,
}

impl ReplayFixture {
    async fn new(
        dataset_uri: &str,
        schema: &Arc<ArrowSchema>,
        num_entries: usize,
        batch_size: usize,
        row_text_bytes: usize,
    ) -> Self {
        let dataset = Dataset::open(dataset_uri).await.unwrap();
        let store = dataset.object_store(None).await.unwrap();
        let base = dataset.branch_location().path;
        let setup_shard = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer(setup_shard, ShardWriterConfig::new(setup_shard))
            .await
            .unwrap();
        let dir_id = writer.config().dir_id.clone();
        let shard_spec_id = writer.config().shard_spec_id;
        writer.close().await.unwrap();

        // Append the fixture directly so a live writer cannot flush it before
        // the replay starts. Both the raw reader and writer open see these bytes.
        let source_shard = Uuid::new_v4();
        let appender = WalAppender::open(
            store.clone(),
            base.clone(),
            &dir_id,
            source_shard,
            shard_spec_id,
        )
        .await
        .unwrap();
        let mut wal_bytes = 0;
        for i in 0..num_entries {
            let batch =
                create_test_batch(schema, (i * batch_size) as i64, batch_size, row_text_bytes);
            let appended = appender.append(vec![batch]).await.unwrap();
            assert_eq!(appended.entry_position, i as u64 + 1);
            wal_bytes += appended.wal_bytes;
        }
        println!("WAL fixture payload: {wal_bytes} bytes");

        Self {
            dataset,
            store,
            base,
            dir_id,
            shard_spec_id,
            source_shard,
            num_entries,
            total_rows: num_entries * batch_size,
        }
    }

    async fn open_sample(&self) -> Duration {
        let shard_id = Uuid::new_v4();
        let manifest = ShardManifestStore::new_adaptive(
            self.store.clone(),
            &self.base,
            &self.dir_id,
            shard_id,
        );
        manifest.claim_epoch(self.shard_spec_id).await.unwrap();
        let source = shard_wal_path(&self.base, &self.dir_id, &self.source_shard);
        let target = shard_wal_path(&self.base, &self.dir_id, &shard_id);
        stream::iter((1..=self.num_entries as u64).map(Ok))
            .try_for_each_concurrent(8, |position| {
                let name = wal_entry_filename(position);
                let src = source.clone().join(name.as_str());
                let dst = target.clone().join(name.as_str());
                async move { self.store.copy(&src, &dst).await }
            })
            .await
            .unwrap();

        self.store.io_stats_incremental();
        let start = Instant::now();
        let writer = self
            .dataset
            .mem_wal_writer(shard_id, ShardWriterConfig::new(shard_id))
            .await
            .unwrap();
        let elapsed = start.elapsed();
        let reads = self.store.io_stats_incremental();
        let wal_reads = reads
            .requests
            .iter()
            .filter(|request| request.path.prefix_matches(&target));
        let head_count = wal_reads
            .clone()
            .filter(|request| request.method == "head")
            .count();
        let get_count = wal_reads
            .filter(|request| request.method == "get_opts")
            .count();
        println!(
            "Open sample: {:?}, {head_count} successful WAL HEAD, {get_count} successful WAL GET",
            elapsed
        );
        assert_eq!(
            writer.wal_stats().next_wal_entry_position,
            self.num_entries as u64 + 2
        );
        let finished = manifest.refresh_latest().await.unwrap().unwrap();
        let flushed_rows: u64 = finished
            .sstables
            .iter()
            .map(|table| table.physical_rows.unwrap())
            .sum();
        assert_eq!(
            writer.memtable_stats().await.unwrap().row_count as u64 + flushed_rows,
            self.total_rows as u64
        );
        writer.close().await.unwrap();
        self.store
            .remove_dir_all(shard_base_path(&self.base, &self.dir_id, &shard_id))
            .await
            .unwrap();
        elapsed
    }
}

/// Bench: raw `WalTailer::read_entry` throughput. Measures how long it
/// takes to walk N entries from position 1 to the tip, end-to-end.
async fn run_tailer_replay(fixture: &ReplayFixture, expected_entries: usize) -> usize {
    let tailer = WalTailer::new(
        fixture.store.clone(),
        fixture.base.clone(),
        &fixture.dir_id,
        fixture.source_shard,
    );
    let mut count = 0usize;
    let mut pos = 1u64;
    loop {
        match tailer.read_entry(pos).await.unwrap() {
            None => break,
            Some(_entry) => {
                count += 1;
                pos += 1;
            }
        }
    }
    assert_eq!(
        count, expected_entries,
        "tailer saw fewer entries than written"
    );
    count
}

fn bench_replay(c: &mut Criterion) {
    let _ = env_logger::try_init();
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_span_events(FmtSpan::CLOSE)
        .try_init();

    let dataset_prefix = get_dataset_prefix();
    let storage_label = get_storage_label(&dataset_prefix);
    let num_entries = get_num_entries();
    let batch_size = get_batch_size();
    let row_text_bytes = std::env::var("ROW_TEXT_BYTES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let sample_size = get_sample_size();
    let total_rows = num_entries * batch_size;

    let rt = tokio::runtime::Runtime::new().unwrap();
    let schema = create_test_schema();

    println!("=== MemWAL Replay Benchmark Setup ===");
    println!("Storage: {}", dataset_prefix);
    println!("Schema: id (Int64, primary key), text (Utf8)");
    println!("Num WAL entries: {}", num_entries);
    println!("Batch size: {} rows/entry", batch_size);
    println!("Minimum row text payload: {row_text_bytes} bytes");
    println!("Total rows replayed: {}", total_rows);
    println!("Iterations: {}", sample_size);
    println!();

    let dataset_uri = rt.block_on(setup_dataset(
        &schema,
        &format!("replay-{}", Uuid::new_v4()),
        &dataset_prefix,
    ));
    let fixture = rt.block_on(ReplayFixture::new(
        &dataset_uri,
        &schema,
        num_entries,
        batch_size,
        row_text_bytes,
    ));

    let mut group = c.benchmark_group("MemWAL Replay");
    group.throughput(Throughput::Elements(num_entries as u64));
    group.sample_size(sample_size);
    group.warm_up_time(Duration::from_secs(1));

    // 1. Raw tailer read throughput.
    let label_tailer = format!("{} entries (tailer, {})", num_entries, storage_label);
    println!("Running: {}", label_tailer);
    group.bench_with_input(
        BenchmarkId::new("WalTailer::read_entry", &label_tailer),
        &num_entries,
        |b, &expected| {
            let fixture = &fixture;
            b.to_async(&rt).iter_custom(|iters| async move {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let start = Instant::now();
                    run_tailer_replay(fixture, expected).await;
                    total += start.elapsed();
                }
                total
            })
        },
    );

    // 2. End-to-end ShardWriter::open replay.
    let label_open = format!("{} entries (open, {})", num_entries, storage_label);
    println!("Running: {}", label_open);
    group.bench_with_input(
        BenchmarkId::new("ShardWriter::open replay", &label_open),
        &num_entries,
        |b, _| {
            let fixture = &fixture;
            b.to_async(&rt).iter_custom(|iters| async move {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    total += fixture.open_sample().await;
                }
                total
            })
        },
    );

    group.finish();
    rt.block_on(fixture.store.remove_dir_all(fixture.base.clone()))
        .unwrap();
}

criterion_group!(
    name = benches;
    config = Criterion::default().significance_level(0.05);
    targets = bench_replay
);
criterion_main!(benches);
