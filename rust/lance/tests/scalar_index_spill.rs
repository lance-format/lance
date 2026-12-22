// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end regression test: training Bitmap, JSON Bitmap and BTree scalar
//! indices under a small `LANCE_MEM_POOL_SIZE` pool must:
//! - spill sorted runs and merge them in more than one pass
//!   (`intermediate_runs_written > 0` and `intermediate_runs_read > 0`) on every
//!   index type, and
//! - serve every queried key via `ScalarIndex` with exact `_rowaddr` set
//!   equality against an independent unindexed scan.
//!
//! The Bitmap keys are larger than one spill batch, so each one is a run of
//! its own and the pool seats only a few of them per merge pass. The sort
//! itself, including 12 MiB keys under the 51.2 MiB pool a 256 MiB cgroup
//! gets, is unit tested in `lance-datafusion-exec` (`byte_bounded_sort`) and
//! `lance-index` (`scalar::json`); this test checks that index training is
//! routed through it.
//!
//! This file must stay a single-test integration binary because it sets the
//! process-global `LANCE_MEM_POOL_SIZE` and installs a global `tracing`
//! subscriber to capture `lance::byte_bounded_sort` merge statistics across all
//! Tokio worker threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion::prelude::{Expr, col, lit};
use lance::Dataset;
use lance::dataset::{ProjectionRequest, WriteParams};
use lance::index::DatasetIndexExt;
use lance_arrow::json::JsonArray;
use lance_core::ROW_ADDR;
use lance_datafusion::exec::LanceExecutionOptions;
use lance_datafusion::udf::json::json_get_string_udf;
use lance_datagen::{BatchCount, ByteCount, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use tracing::field::{Field, Visit};
use tracing::{Event, Id, Metadata, Subscriber};

const MEM_POOL_BYTES: u64 = 8 * 1024 * 1024;
/// Larger than the 1 MiB spill batch an 8 MiB pool gets, so every key is an
/// oversized singleton run, and few enough of them fit one merge pass.
const KEY_BYTES: usize = 1400 * 1024;
const BTREE_ROWS_PER_BATCH: u64 = 8192;
const BTREE_BATCHES: u32 = 12;

#[derive(Default)]
struct SortMergeCounters {
    intermediate_runs_written: AtomicU64,
    intermediate_runs_read: AtomicU64,
}

impl SortMergeCounters {
    fn reset(&self) {
        self.intermediate_runs_written.store(0, Ordering::SeqCst);
        self.intermediate_runs_read.store(0, Ordering::SeqCst);
    }

    fn snapshot(&self) -> (u64, u64) {
        (
            self.intermediate_runs_written.load(Ordering::SeqCst),
            self.intermediate_runs_read.load(Ordering::SeqCst),
        )
    }
}

struct SortStatsVisitor<'a>(&'a SortMergeCounters);

impl Visit for SortStatsVisitor<'_> {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "intermediate_runs_written" => {
                self.0
                    .intermediate_runs_written
                    .fetch_add(value, Ordering::SeqCst);
            }
            "intermediate_runs_read" => {
                self.0
                    .intermediate_runs_read
                    .fetch_add(value, Ordering::SeqCst);
            }
            _ => {}
        }
    }

    fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
}

struct SortStatsSubscriber(Arc<SortMergeCounters>);

impl Subscriber for SortStatsSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target() == "lance::byte_bounded_sort"
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if event.metadata().target() == "lance::byte_bounded_sort" {
            let mut visitor = SortStatsVisitor(&self.0);
            event.record(&mut visitor);
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// Sorted `_rowaddr`s of the rows matching `filter`, through the scalar index
/// when `use_index` is set (which the plan must then show).
///
/// Filters are `Expr`s rather than SQL so the 1.4 MiB key literals are not
/// re-parsed on every plan.
async fn scan_addrs(ds: &Dataset, filter: &Expr, use_index: bool) -> Vec<u64> {
    let mut scan = ds.scan();
    scan.project::<&str>(&[])
        .unwrap()
        .with_row_address()
        .use_scalar_index(use_index)
        .filter_expr(filter.clone());
    if use_index {
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
            "expected ScalarIndex in plan for {}, got:\n{plan}",
            label(filter)
        );
    }
    let batch = scan.try_into_batch().await.unwrap();
    let mut addrs = if batch.num_rows() == 0 {
        Vec::new()
    } else {
        batch
            .column_by_name(ROW_ADDR)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .to_vec()
    };
    addrs.sort_unstable();
    addrs
}

fn label(filter: &Expr) -> String {
    filter.to_string().chars().take(64).collect()
}

async fn assert_index_matches_scan(ds: &Dataset, filter: Expr) {
    let indexed = scan_addrs(ds, &filter, true).await;
    let scanned = scan_addrs(ds, &filter, false).await;
    assert_eq!(indexed.len(), 1);
    assert_eq!(
        indexed,
        scanned,
        "exact _rowaddr parity mismatch for {}",
        label(&filter)
    );
}

fn assert_multi_pass_merge(counters: &SortMergeCounters, index: &str) {
    let (written, read) = counters.snapshot();
    assert!(
        written > 0 && read > 0,
        "{index} training must merge its sort runs in more than one pass: written={written}, read={read}"
    );
}

#[test]
fn test_scalar_index_training_sort_spills_and_merges_in_passes() {
    // SAFETY: single-test integration binary; set env vars and global subscriber
    // before spawning the Tokio runtime.
    unsafe {
        std::env::set_var("LANCE_MEM_POOL_SIZE", MEM_POOL_BYTES.to_string());
        // If this leaks in from the environment the bounded pool is skipped
        // and the test checks nothing.
        std::env::remove_var("LANCE_BYPASS_SPILLING");
    }
    // Training builds its execution options from the env vars above; fail
    // loudly if that plumbing changes.
    let options = LanceExecutionOptions {
        use_spilling: true,
        ..Default::default()
    };
    assert_eq!(options.mem_pool_size(), MEM_POOL_BYTES);
    assert!(options.use_spilling());

    let counters = Arc::new(SortMergeCounters::default());
    tracing::subscriber::set_global_default(SortStatsSubscriber(Arc::clone(&counters))).unwrap();

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            // 8 distinct keys in reverse order across 4 fragments.
            let keys: Vec<String> = (0..8u8)
                .rev()
                .map(|i| {
                    let mut k = format!("k{i:02}_");
                    k.extend(std::iter::repeat_n((b'a' + i) as char, KEY_BYTES - k.len()));
                    k
                })
                .collect();
            let write_params = || {
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                })
            };

            // 1. Bitmap on a plain Utf8 column.
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "col",
                DataType::Utf8,
                true,
            )]));
            let batches: Vec<_> = keys
                .iter()
                .map(|k| {
                    RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![Arc::new(StringArray::from(vec![Some(k.as_str())]))],
                    )
                })
                .collect();
            let mut ds = Dataset::write(
                RecordBatchIterator::new(batches, Arc::clone(&schema)),
                "memory://bitmap_spill_merge",
                write_params(),
            )
            .await
            .unwrap();
            assert_eq!(ds.get_fragments().len(), 4);

            counters.reset();
            ds.create_index(
                &["col"],
                IndexType::Bitmap,
                Some("col_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                true,
            )
            .await
            .unwrap();
            assert_multi_pass_merge(&counters, "Bitmap");
            for key in &keys {
                assert_index_matches_scan(&ds, col("col").eq(lit(key.as_str()))).await;
            }

            // 2. JSON Bitmap (`LANCE_MEM_POOL_SIZE` directly constrains
            // `JsonIndexPlugin::sort_stream_by_value`).
            let jschema = Arc::new(ArrowSchema::new(vec![lance_arrow::json::json_field(
                "doc", true,
            )]));
            let jbatches: Vec<_> = keys
                .iter()
                .map(|k| {
                    let json_val = format!(r#"{{"tag":"{k}"}}"#);
                    let arr: ArrayRef = Arc::new(
                        JsonArray::try_from(
                            Arc::new(StringArray::from(vec![Some(json_val)])) as ArrayRef
                        )
                        .unwrap()
                        .into_inner(),
                    );
                    RecordBatch::try_new(Arc::clone(&jschema), vec![arr])
                })
                .collect();
            let mut jds = Dataset::write(
                RecordBatchIterator::new(jbatches, jschema),
                "memory://json_bitmap_spill_merge",
                write_params(),
            )
            .await
            .unwrap();
            assert_eq!(jds.get_fragments().len(), 4);

            counters.reset();
            let json_params =
                ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                    "path": "tag",
                    "target_index_type": "bitmap",
                    "target_index_parameters": null,
                    "target_data_type": "Utf8",
                }));
            jds.create_index(
                &["doc"],
                IndexType::Scalar,
                Some("doc_idx".into()),
                &json_params,
                true,
            )
            .await
            .unwrap();
            assert_multi_pass_merge(&counters, "JSON Bitmap");

            let stats: serde_json::Value =
                serde_json::from_str(&jds.index_statistics("doc_idx").await.unwrap()).unwrap();
            assert_eq!(stats["num_indexed_rows"].as_u64(), Some(8));
            assert_eq!(stats["num_unindexed_rows"].as_u64(), Some(0));
            for key in &keys {
                let tag = json_get_string_udf().call(vec![col("doc"), lit("tag")]);
                assert_index_matches_scan(&jds, tag.eq(lit(key.as_str()))).await;
            }

            // 3. BTree on many short strings: rows rather than wide keys
            // overflow the pool, producing more runs than one pass can merge.
            let data = gen_batch()
                .col("value", array::rand_utf8(ByteCount::from(64), false))
                .into_reader_rows(
                    RowCount::from(BTREE_ROWS_PER_BATCH),
                    BatchCount::from(BTREE_BATCHES),
                );
            let mut bds = Dataset::write(
                data,
                "memory://btree_spill_merge",
                Some(WriteParams {
                    max_rows_per_file: BTREE_ROWS_PER_BATCH as usize * BTREE_BATCHES as usize / 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            assert_eq!(bds.get_fragments().len(), 2);

            counters.reset();
            bds.create_index(
                &["value"],
                IndexType::BTree,
                Some("value_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                true,
            )
            .await
            .unwrap();
            assert_multi_pass_merge(&counters, "BTree");
            let num_rows = bds.count_rows(None).await.unwrap() as u64;
            let probes = bds
                .take(
                    &[0, num_rows / 2, num_rows - 1],
                    ProjectionRequest::from_columns(["value"], bds.schema()),
                )
                .await
                .unwrap();
            for value in probes.column(0).as_string::<i32>().iter() {
                assert_index_matches_scan(&bds, col("value").eq(lit(value.unwrap()))).await;
            }
        });
}
