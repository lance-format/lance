// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Drop superseded rows from a per-source result by primary-key membership.
//!
//! Drops a row when any newer generation's membership ([`GenMembership`])
//! contains its primary key — in-memory generations probe their PK index by
//! value, SSTables probe their on-disk PK BTree. Each generation is
//! probed once per batch (see the perf note below). Used both as the KNN
//! post-filter (vector search, with over-fetch) and the cross-generation scan
//! filter (`k = 0`).
//!
//! Cross-generation only: within-gen duplicates collapse via the global dedup's
//! `(generation, freshness)` tiebreaker.
//!
//! Post-filters an over-fetched KNN (the planner's `overfetch_factor`); warns
//! when a source had >= k candidates but < k survived (over-fetch too small).
//!
//! Perf note: each generation is probed once per batch via
//! [`GenMembership::contains_keys`] — a batched existence check over the
//! batch's keys — not once per row. The on-disk arm issues a single
//! `BTreeIndex::contains_keys` (one page pass, no per-key `SearchResult`
//! allocation); the in-memory arm maps a sync PK lookup over the keys. Probes
//! are not disk-bound in steady state: the opened index and its (small,
//! memtable-sized) pages are held by the injected `SsTableCache` /
//! `LanceCache`, so after the first touch every probe is memory-resident.
//! Already-blocked rows are dropped from the key set before probing older
//! generations, preserving the per-row short-circuit.

use std::fmt;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::compute::filter_record_batch;
use arrow_array::{BooleanArray, RecordBatch};
use arrow_schema::SchemaRef;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use futures::future::BoxFuture;
use futures::{FutureExt, Stream, StreamExt, TryStreamExt};
use lance_core::utils::tokio::with_compute_concurrency;
use tracing::warn;

use super::super::block_list::{GenMembership, on_disk_pk_key};
use super::pk::resolve_pk_indices;

/// Filters out rows whose PK is contained in any newer generation's membership.
#[derive(Debug)]
pub struct PkBlockFilterExec {
    input: Arc<dyn ExecutionPlan>,
    pk_columns: Vec<String>,
    /// Newer generations' membership; a row is blocked if any contains its PK.
    blocked: Vec<GenMembership>,
    /// Target neighbor count, used only to warn on a per-source under-fetch.
    k: usize,
    properties: Arc<PlanProperties>,
}

impl PkBlockFilterExec {
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        pk_columns: Vec<String>,
        blocked: Vec<GenMembership>,
        k: usize,
    ) -> Self {
        // A filter preserves the input schema and partitioning.
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        ));
        Self {
            input,
            pk_columns,
            blocked,
            k,
            properties,
        }
    }
}

impl DisplayAs for PkBlockFilterExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "PkBlockFilterExec: pk_cols=[{}], gens={}",
                    self.pk_columns.join(", "),
                    self.blocked.len(),
                )
            }
        }
    }
}

impl ExecutionPlan for PkBlockFilterExec {
    fn name(&self) -> &str {
        "PkBlockFilterExec"
    }

    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(
                "PkBlockFilterExec requires exactly one child".to_string(),
            ));
        }
        Ok(Arc::new(Self::new(
            children[0].clone(),
            self.pk_columns.clone(),
            self.blocked.clone(),
            self.k,
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, context)?;
        Ok(Box::pin(PkBlockFilterStream {
            input: input_stream,
            config: Arc::new(FilterConfig {
                pk_columns: self.pk_columns.clone(),
                blocked: self.blocked.clone(),
            }),
            k: self.k,
            schema: self.schema(),
            pending: None,
            input_seen: 0,
            kept: 0,
            warned: false,
        }))
    }
}

/// Immutable per-stream filter config. Shared into each batch's `'static` async
/// future by a single `Arc` clone, rather than deep-cloning the PK columns and
/// memberships per batch.
struct FilterConfig {
    pk_columns: Vec<String>,
    blocked: Vec<GenMembership>,
}

struct PkBlockFilterStream {
    input: SendableRecordBatchStream,
    config: Arc<FilterConfig>,
    k: usize,
    schema: SchemaRef,
    /// The in-flight filter for the batch currently being processed (the probe
    /// is async, so a batch is filtered off-poll and resumed here).
    pending: Option<BoxFuture<'static, DFResult<RecordBatch>>>,
    input_seen: usize,
    kept: usize,
    warned: bool,
}

/// Probe `keys` against all `memberships`, returning a row-aligned mask where
/// `true` means at least one membership contains that key.
///
/// In-memory memberships run synchronously in place first so batches fully
/// shadowed in memory skip async overhead, key clones, and on-disk I/O.
/// Surviving rows probe on-disk SSTable BTrees in bounded waves of size
/// `outer_cap`, pruning newly blocked keys between waves so mixed hit/miss
/// batches stop re-reading older generations for keys already found. Each
/// task's inner page fan-out is capped via [`with_compute_concurrency`] so
/// `outer_cap * inner_page_cap` stays within the tightest backing store's
/// `io_parallelism`.
pub(in crate::dataset::mem_wal::scanner) async fn probe_blocked_keys(
    keys: &[ScalarValue],
    memberships: &[GenMembership],
) -> lance_core::Result<Vec<bool>> {
    let mut blocked_row = vec![false; keys.len()];
    if keys.is_empty() || memberships.is_empty() {
        return Ok(blocked_row);
    }

    let mut live: Vec<usize> = (0..keys.len()).collect();
    let mut on_disk: Vec<&GenMembership> = Vec::new();
    for membership in memberships {
        match membership.io_parallelism() {
            None => {
                if !live.is_empty() {
                    live.retain(|&row| {
                        if membership.contains_in_memory(&keys[row]) == Some(true) {
                            blocked_row[row] = true;
                            false
                        } else {
                            true
                        }
                    });
                }
            }
            Some(_) => on_disk.push(membership),
        }
    }
    if live.is_empty() || on_disk.is_empty() {
        return Ok(blocked_row);
    }

    let mut filtered_keys: Option<Vec<ScalarValue>> = if live.len() == keys.len() {
        None
    } else {
        Some(live.iter().map(|&i| keys[i].clone()).collect())
    };

    let tightest_cap = on_disk
        .iter()
        .filter_map(|m| m.io_parallelism())
        .min()
        .unwrap_or(1)
        .max(1);
    let outer_cap = tightest_cap.min(on_disk.len()).max(1);
    let inner_page_cap =
        NonZeroUsize::new((tightest_cap / outer_cap).max(1)).expect("inner_page_cap is at least 1");

    let on_disk = on_disk.as_slice();
    let mut remaining_live = live.len();
    let mut offset = 0;
    while offset < on_disk.len() {
        let end = (offset + outer_cap).min(on_disk.len());
        let wave = &on_disk[offset..end];
        offset = end;

        let keys_to_probe: &[ScalarValue] = filtered_keys.as_deref().unwrap_or(keys);
        let mut wave_blocked_any = false;
        {
            let mut probes = futures::stream::iter(0..wave.len())
                .map(|i| {
                    with_compute_concurrency(inner_page_cap, wave[i].contains_keys(keys_to_probe))
                })
                .buffered(outer_cap);

            while let Some(mask) = probes.try_next().await? {
                for (pos, &row) in live.iter().enumerate() {
                    if mask[pos] && !blocked_row[row] {
                        blocked_row[row] = true;
                        wave_blocked_any = true;
                        remaining_live -= 1;
                    }
                }
                if remaining_live == 0 {
                    return Ok(blocked_row);
                }
            }
        }

        if wave_blocked_any {
            live.retain(|&row| !blocked_row[row]);
            filtered_keys = Some(live.iter().map(|&i| keys[i].clone()).collect());
        }
    }
    Ok(blocked_row)
}

/// Keep only the rows no newer-gen membership contains. Async because SSTables
/// are probed against their on-disk PK BTree.
pub(in crate::dataset::mem_wal::scanner) async fn filter_batch(
    batch: RecordBatch,
    pk_columns: &[String],
    blocked: &[GenMembership],
) -> DFResult<RecordBatch> {
    if blocked.is_empty() || batch.num_rows() == 0 {
        return Ok(batch);
    }
    let pk_indices = resolve_pk_indices(&batch, pk_columns)?;
    let to_df = |e: lance_core::Error| DataFusionError::Execution(e.to_string());

    // One key per row, in the index key space.
    let keys: Vec<ScalarValue> = (0..batch.num_rows())
        .map(|row| {
            let values: Vec<ScalarValue> = pk_indices
                .iter()
                .map(|&col| ScalarValue::try_from_array(batch.column(col), row))
                .collect::<DFResult<_>>()?;
            on_disk_pk_key(&values).map_err(to_df)
        })
        .collect::<DFResult<_>>()?;

    let blocked_row = probe_blocked_keys(&keys, blocked).await.map_err(to_df)?;

    let keep = BooleanArray::from_iter(blocked_row.into_iter().map(|b| Some(!b)));
    filter_record_batch(&batch, &keep).map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
}

impl Stream for PkBlockFilterStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            // Drive an in-flight filter to completion before pulling more input.
            if let Some(fut) = this.pending.as_mut() {
                return match fut.as_mut().poll(cx) {
                    Poll::Ready(Ok(out)) => {
                        this.pending = None;
                        this.kept += out.num_rows();
                        Poll::Ready(Some(Ok(out)))
                    }
                    Poll::Ready(Err(e)) => {
                        this.pending = None;
                        Poll::Ready(Some(Err(e)))
                    }
                    Poll::Pending => Poll::Pending,
                };
            }

            match this.input.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(batch))) => {
                    this.input_seen += batch.num_rows();
                    let config = this.config.clone();
                    this.pending =
                        Some(
                            async move {
                                filter_batch(batch, &config.pk_columns, &config.blocked).await
                            }
                            .boxed(),
                        );
                    // Loop to poll the just-created future.
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => {
                    // >= k candidates in, < k out: over-fetch missed superseded
                    // rows. Each is a PK shadowed by a newer generation — an
                    // update (replaced elsewhere) or a delete (a tombstone that
                    // emits nothing, so it is pure, uncompensated subtraction).
                    // A burst of deletes between compactions is the likeliest
                    // cause of repeated warnings.
                    if !this.warned && this.input_seen >= this.k && this.kept < this.k {
                        warn!(
                            k = this.k,
                            fetched = this.input_seen,
                            kept = this.kept,
                            "LSM vector search: < k live rows survived the PK post-filter \
                             (superseded by newer-generation updates or deletes); \
                             raise the over-fetch factor or use a true KNN prefilter."
                        );
                        this.warned = true;
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl datafusion::physical_plan::RecordBatchStream for PkBlockFilterStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::mem_wal::index::IndexStore;
    use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
    use arrow_array::Int32Array;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use datafusion_physical_plan::test::TestMemoryExec;
    use futures::TryStreamExt;

    fn int_batch(ids: &[i32]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(ids.to_vec()))]).unwrap()
    }

    /// An in-memory membership whose PK index holds `ids` (positions 0..n).
    fn membership(ids: &[i32]) -> GenMembership {
        let store = BatchStore::with_capacity(16);
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        for &id in ids {
            let b = int_batch(&[id]);
            let (bp, off, _) = store.append(b.clone()).unwrap();
            index.insert_with_batch_position(&b, off, Some(bp)).unwrap();
        }
        let max_visible_row = store.max_visible_row(index.visible_count());
        GenMembership::InMemory {
            index_store: Arc::new(index),
            max_visible_row,
        }
    }

    async fn run(exec: PkBlockFilterExec) -> Vec<i32> {
        let ctx = SessionContext::new();
        let out: Vec<RecordBatch> = exec
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        out.iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    #[tokio::test]
    async fn drops_rows_blocked_by_a_newer_generation() {
        let b = int_batch(&[10, 20, 30]);
        let input = TestMemoryExec::try_new_exec(&[vec![b.clone()]], b.schema(), None).unwrap();
        let exec =
            PkBlockFilterExec::new(input, vec!["id".to_string()], vec![membership(&[20])], 1);
        assert_eq!(run(exec).await, vec![10, 30]);
    }

    #[tokio::test]
    async fn blocks_a_pk_present_in_any_generation() {
        // Two newer-gen memberships: a row is dropped if either contains its PK.
        let b = int_batch(&[10, 20, 30]);
        let blocked = vec![membership(&[10]), membership(&[30])];
        let input = TestMemoryExec::try_new_exec(&[vec![b.clone()]], b.schema(), None).unwrap();
        let exec = PkBlockFilterExec::new(input, vec!["id".to_string()], blocked, 1);
        assert_eq!(run(exec).await, vec![20]);
    }

    #[tokio::test]
    async fn empty_blocked_keeps_all_rows() {
        let b = int_batch(&[1, 2, 3]);
        let input = TestMemoryExec::try_new_exec(&[vec![b.clone()]], b.schema(), None).unwrap();
        let exec = PkBlockFilterExec::new(input, vec!["id".to_string()], Vec::new(), 1);
        assert_eq!(run(exec).await, vec![1, 2, 3]);
    }
}
