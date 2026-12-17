// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end regression test: training both Bitmap and JSON Bitmap scalar
//! indices on 8 distinct 12 MiB keys across multiple fragments under a tight
//! 51.2 MiB execution memory pool (the exact 256 MiB / 5 constrained pool) must:
//! - execute multi-level spill + intermediate merge (`intermediate_runs_written > 0`
//!   and `intermediate_runs_read > 0`) on BOTH Bitmap and JSON Bitmap paths, and
//! - serve every key via `ScalarIndex` with exact `_rowaddr` set equality against
//!   an independent unindexed scan.
//!
//! This file must stay a single-test integration binary because it sets the
//! process-global `LANCE_MEM_POOL_SIZE` and installs a global `tracing`
//! subscriber to capture `lance::byte_bounded_sort` merge statistics across all
//! Tokio worker threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray, UInt64Array};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion_expr::{col, lit};
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::index::DatasetIndexExt;
use lance_arrow::json::JsonArray;
use lance_core::ROW_ADDR;
use lance_datafusion::exec::LanceExecutionOptions;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use tracing::field::{Field, Visit};
use tracing::{Event, Id, Metadata, Subscriber};

/// Exact constrained pool derived for a 256 MiB cgroup (`256 MiB / 5`).
const CONSTRAINED_POOL_BYTES: u64 = (256 * 1024 * 1024) / 5;
const KEY_12M: usize = 12 * 1024 * 1024;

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

async fn scan_addrs_expr(
    ds: &Dataset,
    expr: datafusion_expr::Expr,
    use_index: bool,
    require_index_plan: bool,
) -> Vec<u64> {
    let mut scan = ds.scan();
    scan.project::<&str>(&[])
        .unwrap()
        .with_row_address()
        .use_scalar_index(use_index)
        .filter_expr(expr);
    if require_index_plan {
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
            "expected ScalarIndex in plan, got:\n{plan}"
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

async fn scan_addrs_filter(
    ds: &Dataset,
    filter: &str,
    use_index: bool,
    require_index_plan: bool,
) -> Vec<u64> {
    let mut scan = ds.scan();
    scan.project::<&str>(&[])
        .unwrap()
        .with_row_address()
        .use_scalar_index(use_index)
        .filter(filter)
        .unwrap();
    if require_index_plan {
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
            "expected ScalarIndex in plan for JSON query, got:\n{plan}"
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

#[test]
fn test_bitmap_and_json_bitmap_12mib_keys_spill_intermediate_merge_e2e() {
    // SAFETY: single-test integration binary; set env vars and global subscriber
    // before spawning the Tokio runtime.
    unsafe {
        std::env::set_var("LANCE_MEM_POOL_SIZE", CONSTRAINED_POOL_BYTES.to_string());
        std::env::remove_var("LANCE_BYPASS_SPILLING");
    }
    let options = LanceExecutionOptions {
        use_spilling: true,
        ..Default::default()
    };
    assert_eq!(options.mem_pool_size(), CONSTRAINED_POOL_BYTES);
    assert!(options.use_spilling());

    let counters = Arc::new(SortMergeCounters::default());
    tracing::subscriber::set_global_default(SortStatsSubscriber(Arc::clone(&counters))).unwrap();

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            // Prepare 8 distinct 12 MiB keys in reverse order across 4 fragments.
            let mut keys_8 = Vec::with_capacity(8);
            for i in (0..8usize).rev() {
                let mut k = format!("k{i:02}_");
                k.extend(std::iter::repeat_n(
                    (b'a' + i as u8) as char,
                    KEY_12M - k.len(),
                ));
                keys_8.push(k);
            }

            // 1. Plain Utf8 Bitmap E2E under 51.2 MiB pool.
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "col",
                DataType::Utf8,
                true,
            )]));
            let batches_8: Vec<_> = keys_8
                .iter()
                .map(|k| {
                    Ok(RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![Arc::new(StringArray::from(vec![Some(k.as_str())]))],
                    )
                    .unwrap())
                })
                .collect();
            let mut ds8 = Dataset::write(
                RecordBatchIterator::new(batches_8, Arc::clone(&schema)),
                "memory://bitmap_12m_8x_e2e_merge_counters",
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            assert_eq!(ds8.get_fragments().len(), 4);

            counters.reset();
            let bitmap_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
            ds8.create_index(
                &["col"],
                IndexType::Bitmap,
                Some("col_idx".into()),
                &bitmap_params,
                true,
            )
            .await
            .unwrap();

            let (written, read) = counters.snapshot();
            assert!(
                written > 0 && read > 0,
                "Bitmap 8x12MiB E2E must execute multi-level intermediate merge: written={written}, read={read}"
            );

            for key in &keys_8 {
                let idx = scan_addrs_expr(&ds8, col("col").eq(lit(key.clone())), true, true).await;
                let raw =
                    scan_addrs_expr(&ds8, col("col").eq(lit(key.clone())), false, false).await;
                assert_eq!(idx.len(), 1);
                assert_eq!(idx, raw, "Bitmap 8x12MiB exact _rowaddr parity mismatch");
            }

            // 2. JSON Bitmap E2E under the same 51.2 MiB pool (`LANCE_MEM_POOL_SIZE`
            // directly constrains `JsonIndexPlugin::sort_stream_by_value`).
            let jschema = Arc::new(ArrowSchema::new(vec![lance_arrow::json::json_field(
                "doc", true,
            )]));
            let jbatches: Vec<_> = keys_8
                .iter()
                .map(|k| {
                    let json_val = format!(r#"{{"tag":"{k}"}}"#);
                    let arr: ArrayRef = Arc::new(
                        JsonArray::try_from(
                            Arc::new(StringArray::from(vec![Some(json_val)])) as ArrayRef,
                        )
                        .unwrap()
                        .into_inner(),
                    );
                    Ok(RecordBatch::try_new(Arc::clone(&jschema), vec![arr]).unwrap())
                })
                .collect();
            let mut jds8 = Dataset::write(
                RecordBatchIterator::new(jbatches, jschema),
                "memory://json_bitmap_12m_8x_e2e_merge_counters",
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            assert_eq!(jds8.get_fragments().len(), 4);

            counters.reset();
            let json_params =
                ScalarIndexParams::new("json".to_string()).with_params(&serde_json::json!({
                    "path": "tag",
                    "target_index_type": "bitmap",
                    "target_index_parameters": null,
                    "target_data_type": "Utf8",
                }));
            jds8.create_index(
                &["doc"],
                IndexType::Scalar,
                Some("doc_idx".into()),
                &json_params,
                true,
            )
            .await
            .unwrap();

            let (j_written, j_read) = counters.snapshot();
            assert!(
                j_written > 0 && j_read > 0,
                "JSON Bitmap 8x12MiB E2E must execute multi-level intermediate merge: written={j_written}, read={j_read}"
            );

            let stats: serde_json::Value =
                serde_json::from_str(&jds8.index_statistics("doc_idx").await.unwrap()).unwrap();
            assert_eq!(stats["num_indexed_rows"].as_u64(), Some(8));
            assert_eq!(stats["num_unindexed_rows"].as_u64(), Some(0));

            for key in &keys_8 {
                let filter = format!("json_get_string(doc, 'tag') = '{key}'");
                let idx = scan_addrs_filter(&jds8, &filter, true, true).await;
                let raw = scan_addrs_filter(&jds8, &filter, false, false).await;
                assert_eq!(idx.len(), 1);
                assert_eq!(idx, raw, "JSON Bitmap 8x12MiB exact _rowaddr parity mismatch");
            }
        });
}
