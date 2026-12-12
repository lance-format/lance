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
use arrow_buffer::BooleanBuffer;
use arrow_schema::{Schema, SchemaRef};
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

use super::super::block_list::{GenMembership, on_disk_pk_keys};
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
        let schema = self.schema();
        let pk_indices = if self.blocked.is_empty() {
            Vec::new()
        } else {
            resolve_pk_indices_from_schema(&schema, &self.pk_columns)?
        };
        let has_on_disk = self
            .blocked
            .iter()
            .any(|m| matches!(m, GenMembership::OnDisk { .. }));
        Ok(Box::pin(PkBlockFilterStream {
            input: input_stream,
            config: Arc::new(FilterConfig {
                pk_indices,
                blocked: self.blocked.clone(),
                has_on_disk,
            }),
            k: self.k,
            schema,
            pending: None,
            input_seen: 0,
            kept: 0,
            warned: false,
        }))
    }
}

/// Resolve PK column positions from the fixed input schema so the stream does
/// not look columns up by name on every batch.
fn resolve_pk_indices_from_schema(schema: &Schema, pk_columns: &[String]) -> DFResult<Vec<usize>> {
    pk_columns
        .iter()
        .map(|col| {
            schema
                .column_with_name(col)
                .map(|(idx, _)| idx)
                .ok_or_else(|| {
                    DataFusionError::Internal(format!("Primary key column '{}' not found", col))
                })
        })
        .collect()
}

/// Immutable per-stream filter config. Shared into each batch's `'static` async
/// future by a single `Arc` clone, rather than deep-cloning the PK columns and
/// memberships per batch.
struct FilterConfig {
    pk_indices: Vec<usize>,
    blocked: Vec<GenMembership>,
    /// Whether any membership needs an async on-disk probe.
    has_on_disk: bool,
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

/// Synchronously apply every `InMemory` membership (in order) to `blocked_row`,
/// returning how many rows are blocked by at least one of them.
///
/// In-memory probes are sync and allocation-free, so they run before any
/// on-disk probe regardless of where they sit in `memberships` — a row already
/// shadowed in memory never reaches an SSTable probe.
fn probe_in_memory_memberships(
    keys: &[ScalarValue],
    memberships: &[GenMembership],
    blocked_row: &mut [bool],
) -> usize {
    let mut blocked_count = 0;
    for membership in memberships {
        if matches!(membership, GenMembership::OnDisk { .. }) {
            continue;
        }
        if blocked_count == keys.len() {
            break;
        }
        for (row, key) in keys.iter().enumerate() {
            if !blocked_row[row] && membership.contains_in_memory(key) == Some(true) {
                blocked_row[row] = true;
                blocked_count += 1;
            }
        }
    }
    blocked_count
}

/// The surviving rows after `InMemory` (or an earlier `OnDisk` wave) blocked
/// some rows: original row indices aligned with their probe keys. `None` in
/// [`probe_blocked_keys`] means every row `0..keys.len()` is live in order.
struct LiveRows {
    rows: Vec<usize>,
    keys: Vec<ScalarValue>,
}

impl LiveRows {
    fn from_blocked_mask(keys: &[ScalarValue], blocked_row: &[bool]) -> Self {
        let rows = blocked_row
            .iter()
            .enumerate()
            .filter_map(|(row, &blocked)| (!blocked).then_some(row))
            .collect::<Vec<_>>();
        let live_keys = rows.iter().map(|&row| keys[row].clone()).collect();
        Self {
            rows,
            keys: live_keys,
        }
    }
}

/// Drop blocked rows from `live` and their aligned keys in place, moving
/// survivors forward without cloning.
fn compact_live(live: &mut LiveRows, blocked_row: &[bool]) {
    let mut write = 0;
    for read in 0..live.rows.len() {
        let row = live.rows[read];
        if !blocked_row[row] {
            live.rows[write] = row;
            if write != read {
                live.keys.swap(write, read);
            }
            write += 1;
        }
    }
    live.rows.truncate(write);
    live.keys.truncate(write);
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

    let in_mem_blocked = probe_in_memory_memberships(keys, memberships, &mut blocked_row);
    let mut on_disk: Vec<&GenMembership> = Vec::new();
    for membership in memberships {
        if membership.io_parallelism().is_some() {
            on_disk.push(membership);
        }
    }
    if in_mem_blocked == keys.len() || on_disk.is_empty() {
        return Ok(blocked_row);
    }

    // The full-live path probes `keys` directly without cloning; once any row
    // is dropped, the surviving rows and keys live in `LiveRows` and are
    // compacted in place between on-disk waves.
    let mut live_rows = if in_mem_blocked == 0 {
        None
    } else {
        Some(LiveRows::from_blocked_mask(keys, &blocked_row))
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
    let mut remaining_live = keys.len() - in_mem_blocked;
    let mut offset = 0;
    while offset < on_disk.len() {
        let end = (offset + outer_cap).min(on_disk.len());
        let wave = &on_disk[offset..end];
        offset = end;

        let keys_to_probe: &[ScalarValue] = live_rows.as_ref().map_or(keys, |live| &live.keys);
        let mut wave_blocked_any = false;
        {
            let mut probes = futures::stream::iter(0..wave.len())
                .map(|i| {
                    with_compute_concurrency(inner_page_cap, wave[i].contains_keys(keys_to_probe))
                })
                .buffered(outer_cap);

            while let Some(mask) = probes.try_next().await? {
                match live_rows.as_ref() {
                    None => {
                        for (row, &hit) in mask.iter().enumerate() {
                            if hit && !blocked_row[row] {
                                blocked_row[row] = true;
                                wave_blocked_any = true;
                                remaining_live -= 1;
                            }
                        }
                    }
                    Some(live) => {
                        for (pos, &row) in live.rows.iter().enumerate() {
                            if mask[pos] && !blocked_row[row] {
                                blocked_row[row] = true;
                                wave_blocked_any = true;
                                remaining_live -= 1;
                            }
                        }
                    }
                }
                if remaining_live == 0 {
                    return Ok(blocked_row);
                }
            }
        }

        // Only rebuild/compact when another wave will probe the survivors; the
        // last wave's keys are never read again.
        if wave_blocked_any && offset < on_disk.len() {
            match live_rows.as_mut() {
                Some(live) => compact_live(live, &blocked_row),
                None => live_rows = Some(LiveRows::from_blocked_mask(keys, &blocked_row)),
            }
        }
        if remaining_live == 0 {
            break;
        }
    }
    Ok(blocked_row)
}

/// Apply a row-aligned blocked mask to `batch`, skipping `filter_record_batch`
/// when no row (or every row) is blocked.
fn apply_block_mask(
    batch: RecordBatch,
    blocked_row: &[bool],
    blocked_count: usize,
) -> DFResult<RecordBatch> {
    if blocked_count == 0 {
        return Ok(batch);
    }
    if blocked_count == blocked_row.len() {
        return Ok(RecordBatch::new_empty(batch.schema()));
    }
    // The keep mask is fully defined, so it needs no null validity bitmap.
    let keep = BooleanArray::new(
        BooleanBuffer::collect_bool(blocked_row.len(), |row| !blocked_row[row]),
        None,
    );
    filter_record_batch(&batch, &keep).map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
}

/// Filter `batch` against `blocked` using already-resolved PK column positions.
async fn filter_batch_with_indices(
    batch: RecordBatch,
    pk_indices: &[usize],
    blocked: &[GenMembership],
) -> DFResult<RecordBatch> {
    if blocked.is_empty() || batch.num_rows() == 0 {
        return Ok(batch);
    }
    let to_df = |e: lance_core::Error| DataFusionError::Execution(e.to_string());
    let keys = on_disk_pk_keys(&batch, pk_indices).map_err(to_df)?;
    let blocked_row = probe_blocked_keys(&keys, blocked).await.map_err(to_df)?;
    let blocked_count = blocked_row.iter().filter(|&&blocked| blocked).count();
    apply_block_mask(batch, &blocked_row, blocked_count)
}

/// Filter `batch` synchronously against in-memory memberships only. Used by the
/// stream when no membership needs an on-disk probe, avoiding per-batch async
/// future boxing.
fn filter_batch_in_memory(
    batch: RecordBatch,
    pk_indices: &[usize],
    blocked: &[GenMembership],
) -> DFResult<RecordBatch> {
    if blocked.is_empty() || batch.num_rows() == 0 {
        return Ok(batch);
    }
    let to_df = |e: lance_core::Error| DataFusionError::Execution(e.to_string());
    let keys = on_disk_pk_keys(&batch, pk_indices).map_err(to_df)?;
    let mut blocked_row = vec![false; keys.len()];
    let blocked_count = probe_in_memory_memberships(&keys, blocked, &mut blocked_row);
    apply_block_mask(batch, &blocked_row, blocked_count)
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
    filter_batch_with_indices(batch, &pk_indices, blocked).await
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
                    if !this.config.has_on_disk {
                        // Pure in-memory membership: filter synchronously without
                        // boxing a `'static` future per batch.
                        match filter_batch_in_memory(
                            batch,
                            &this.config.pk_indices,
                            &this.config.blocked,
                        ) {
                            Ok(out) => {
                                this.kept += out.num_rows();
                                return Poll::Ready(Some(Ok(out)));
                            }
                            Err(e) => return Poll::Ready(Some(Err(e))),
                        }
                    }
                    let config = this.config.clone();
                    this.pending = Some(
                        async move {
                            filter_batch_with_indices(batch, &config.pk_indices, &config.blocked)
                                .await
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
    use crate::dataset::mem_wal::scanner::block_list::{
        load_pk_index, on_disk_pk_key, write_pk_sidecar,
    };
    use crate::dataset::{Dataset, WriteParams};
    use arrow::compute::take_record_batch;
    use arrow_array::{
        ArrayRef, BinaryArray, Int32Array, Int64Array, RecordBatchIterator, StringArray,
        UInt32Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use datafusion_physical_plan::test::TestMemoryExec;
    use futures::TryStreamExt;
    use lance_core::datatypes::FieldId;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tracing_subscriber::prelude::*;

    fn int_batch(ids: &[i32]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(ids.to_vec()))]).unwrap()
    }

    /// An in-memory membership whose PK index holds `ids` (positions 0..n).
    fn membership(ids: &[i32]) -> GenMembership {
        let store = BatchStore::with_capacity(16);
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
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

    fn batch_with_payload(pk_fields: Vec<Field>, pk_columns: Vec<ArrayRef>) -> RecordBatch {
        let num_rows = pk_columns[0].len();
        let mut fields = pk_fields;
        fields.push(Field::new("v", DataType::Int64, false));
        let mut columns = pk_columns;
        columns.push(Arc::new(Int64Array::from(
            (0..num_rows as i64).collect::<Vec<_>>(),
        )));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    fn int64_batch(ids: &[Option<i64>]) -> RecordBatch {
        batch_with_payload(
            vec![Field::new("id", DataType::Int64, true)],
            vec![Arc::new(Int64Array::from(ids.to_vec()))],
        )
    }

    fn utf8_batch(ids: &[Option<&str>]) -> RecordBatch {
        batch_with_payload(
            vec![Field::new("id", DataType::Utf8, true)],
            vec![Arc::new(StringArray::from_iter(ids.iter().copied()))],
        )
    }

    fn binary_batch(ids: &[Option<&[u8]>]) -> RecordBatch {
        batch_with_payload(
            vec![Field::new("id", DataType::Binary, true)],
            vec![Arc::new(BinaryArray::from_iter(ids.iter().copied()))],
        )
    }

    fn composite_batch(ids: &[Option<i64>], names: &[Option<&str>]) -> RecordBatch {
        batch_with_payload(
            vec![
                Field::new("id", DataType::Int64, true),
                Field::new("name", DataType::Utf8, true),
            ],
            vec![
                Arc::new(Int64Array::from(ids.to_vec())),
                Arc::new(StringArray::from_iter(names.iter().copied())),
            ],
        )
    }

    fn pick(batch: &RecordBatch, rows: &[usize]) -> RecordBatch {
        let indices = UInt32Array::from(rows.iter().map(|&row| row as u32).collect::<Vec<_>>());
        take_record_batch(batch, &indices).unwrap()
    }

    fn pick_pk(batch: &RecordBatch, pk_indices: &[usize], rows: &[usize]) -> RecordBatch {
        pick(batch, rows).project(pk_indices).unwrap()
    }

    fn pk_spec(pk_columns: &[&str]) -> Vec<(String, FieldId)> {
        pk_columns
            .iter()
            .enumerate()
            .map(|(i, name)| ((*name).to_string(), FieldId::from(i as i32)))
            .collect()
    }

    /// An in-memory membership over `batches`, of which the first
    /// `visible_batches` advance the visible watermark. Later batches are
    /// indexed but not visible.
    fn in_memory_membership(
        batches: &[RecordBatch],
        pk_columns: &[&str],
        visible_batches: usize,
    ) -> GenMembership {
        let store = BatchStore::with_capacity(16);
        let mut index = IndexStore::new();
        index.enable_pk_index(&pk_spec(pk_columns));
        for (i, batch) in batches.iter().enumerate() {
            let (bp, off, _) = store.append(batch.clone()).unwrap();
            let visible = (i < visible_batches).then_some(bp);
            index
                .insert_with_batch_position(batch, off, visible)
                .unwrap();
        }
        let max_visible_row = store.max_visible_row(index.visible_count());
        GenMembership::InMemory {
            index_store: Arc::new(index),
            max_visible_row,
        }
    }

    /// A real on-disk membership whose sidecar index holds `pk_batch`.
    async fn on_disk_membership(
        pk_batch: &RecordBatch,
        pk_columns: &[&str],
    ) -> (tempfile::TempDir, GenMembership) {
        let tmp = tempfile::tempdir().unwrap();
        let path = format!("{}/gen", tmp.path().to_str().unwrap());
        let reader = RecordBatchIterator::new(vec![Ok(pk_batch.clone())], pk_batch.schema());
        Dataset::write(reader, &path, Some(WriteParams::default()))
            .await
            .unwrap();
        write_pk_sidecar(&path, std::slice::from_ref(pk_batch), pk_columns)
            .await
            .unwrap();
        let dataset = Dataset::open(&path).await.unwrap();
        let index = load_pk_index(&dataset).await.unwrap();
        (
            tmp,
            GenMembership::OnDisk {
                index,
                io_parallelism: 1,
            },
        )
    }

    fn payloads(batch: &RecordBatch) -> Vec<i64> {
        batch
            .column_by_name("v")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec()
    }

    /// Per-key oracle: build each key with the old scalar extraction and test
    /// it against every membership with the one-key `contains` probe.
    async fn reference_keep(
        batch: &RecordBatch,
        pk_indices: &[usize],
        blocked: &[GenMembership],
    ) -> Vec<bool> {
        let mut keep = Vec::with_capacity(batch.num_rows());
        for row in 0..batch.num_rows() {
            let values = pk_indices
                .iter()
                .map(|&col| ScalarValue::try_from_array(batch.column(col), row).unwrap())
                .collect::<Vec<_>>();
            let key = on_disk_pk_key(&values).unwrap();
            let mut is_blocked = false;
            for membership in blocked {
                if membership.contains(&key).await.unwrap() {
                    is_blocked = true;
                    break;
                }
            }
            keep.push(!is_blocked);
        }
        keep
    }

    /// Filter `input` and assert the result equals the oracle's row selection
    /// (taken from `input`), returning the surviving payloads.
    async fn assert_matches_oracle(
        input: &RecordBatch,
        pk_columns: &[&str],
        blocked: &[GenMembership],
    ) -> Vec<i64> {
        let columns = pk_columns
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        let pk_indices = resolve_pk_indices(input, &columns).unwrap();
        let keep = reference_keep(input, &pk_indices, blocked).await;
        let out = filter_batch(input.clone(), &columns, blocked)
            .await
            .unwrap();
        let kept_rows = keep
            .iter()
            .enumerate()
            .filter_map(|(row, &kept)| kept.then_some(row))
            .collect::<Vec<_>>();
        let expected = pick(input, &kept_rows);
        assert_eq!(out, expected);
        payloads(&out)
    }

    /// Run every membership composition over the same row sets: pure
    /// in-memory (full and partially visible), pure on-disk, and mixed with the
    /// on-disk generation before the in-memory one.
    async fn assert_membership_compositions(
        input: &RecordBatch,
        pk_columns: &[&str],
        memory_rows: &[usize],
        hidden_rows: &[usize],
        disk_a_rows: &[usize],
        disk_b_rows: &[usize],
    ) {
        let columns = pk_columns
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        let pk_indices = resolve_pk_indices(input, &columns).unwrap();
        let memory =
            in_memory_membership(&[pick_pk(input, &pk_indices, memory_rows)], pk_columns, 1);
        let hidden_only =
            in_memory_membership(&[pick_pk(input, &pk_indices, hidden_rows)], pk_columns, 0);
        let partially_visible = in_memory_membership(
            &[
                pick_pk(input, &pk_indices, memory_rows),
                pick_pk(input, &pk_indices, hidden_rows),
            ],
            pk_columns,
            1,
        );
        let (_tmp_a, disk_a) =
            on_disk_membership(&pick_pk(input, &pk_indices, disk_a_rows), pk_columns).await;
        let (_tmp_b, disk_b) =
            on_disk_membership(&pick_pk(input, &pk_indices, disk_b_rows), pk_columns).await;

        let all_rows: Vec<i64> = (0..input.num_rows() as i64).collect();
        let rows_except = |blocked: &[usize]| {
            all_rows
                .iter()
                .copied()
                .filter(|row| !blocked.contains(&(*row as usize)))
                .collect::<Vec<_>>()
        };
        let mut combined = memory_rows.to_vec();
        combined.extend_from_slice(disk_a_rows);
        combined.extend_from_slice(disk_b_rows);
        let compositions: Vec<(&str, Vec<GenMembership>, Vec<i64>)> = vec![
            ("in-memory", vec![memory.clone()], rows_except(memory_rows)),
            (
                "in-memory none visible",
                vec![hidden_only],
                all_rows.clone(),
            ),
            (
                "in-memory partially visible",
                vec![partially_visible],
                rows_except(memory_rows),
            ),
            ("on-disk", vec![disk_a.clone()], rows_except(disk_a_rows)),
            (
                "mixed disk-first",
                vec![disk_a.clone(), memory.clone(), disk_b.clone()],
                rows_except(&combined),
            ),
            (
                "mixed memory-first",
                vec![memory, disk_a, disk_b],
                rows_except(&combined),
            ),
        ];
        for (name, blocked, expected) in compositions {
            let kept = assert_matches_oracle(input, pk_columns, &blocked).await;
            assert_eq!(kept, expected, "{name}");
        }
    }

    #[test]
    fn on_disk_pk_keys_matches_scalar_extraction_for_all_pk_types() {
        let int = int64_batch(&[Some(1), None, Some(-7)]);
        let utf8 = utf8_batch(&[Some("a"), None, Some("bb")]);
        let binary = binary_batch(&[Some(b"x"), None, Some(b"\0y")]);
        let composite = composite_batch(&[Some(1), None, Some(3)], &[Some("a"), Some("b"), None]);
        let cases = [
            (int, vec!["id"]),
            (utf8, vec!["id"]),
            (binary, vec!["id"]),
            (composite, vec!["id", "name"]),
        ];
        for (batch, pk_columns) in cases {
            let columns = pk_columns
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>();
            let pk_indices = resolve_pk_indices(&batch, &columns).unwrap();
            for (name, batch) in [("full", batch.clone()), ("slice", batch.slice(1, 2))] {
                let expected = (0..batch.num_rows())
                    .map(|row| {
                        let values = pk_indices
                            .iter()
                            .map(|&col| {
                                ScalarValue::try_from_array(batch.column(col), row).unwrap()
                            })
                            .collect::<Vec<_>>();
                        on_disk_pk_key(&values).unwrap()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    on_disk_pk_keys(&batch, &pk_indices).unwrap(),
                    expected,
                    "{name}: {pk_columns:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn filters_single_int64_pk_across_membership_kinds() {
        let input = int64_batch(&[
            Some(10),
            Some(20),
            Some(30),
            None,
            Some(40),
            Some(50),
            Some(60),
            Some(70),
        ]);
        assert_membership_compositions(&input, &["id"], &[1, 7], &[2], &[1, 4], &[4, 6]).await;

        let columns = ["id".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let memory = in_memory_membership(&[pick_pk(&input, &pk_indices, &[1, 7])], &["id"], 1);
        let (_tmp_a, disk_a) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[1, 4]), &["id"]).await;
        let (_tmp_b, disk_b) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[4, 6]), &["id"]).await;
        let blocked = vec![disk_a, memory, disk_b];
        assert_eq!(
            assert_matches_oracle(&input, &["id"], &blocked).await,
            vec![0, 2, 3, 5]
        );
    }

    #[tokio::test]
    async fn filters_single_utf8_pk_across_membership_kinds() {
        let input = utf8_batch(&[
            Some("k0"),
            Some("k1"),
            Some("k2"),
            None,
            Some("k4"),
            Some("k5"),
            Some("k6"),
            Some("k7"),
        ]);
        assert_membership_compositions(&input, &["id"], &[1, 7], &[2], &[1, 4], &[4, 6]).await;

        let columns = ["id".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let memory = in_memory_membership(&[pick_pk(&input, &pk_indices, &[1, 7])], &["id"], 1);
        let (_tmp, disk) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[1, 4, 6]), &["id"]).await;
        let blocked = vec![disk, memory];
        assert_eq!(
            assert_matches_oracle(&input, &["id"], &blocked).await,
            vec![0, 2, 3, 5]
        );
    }

    #[tokio::test]
    async fn filters_single_binary_pk_across_membership_kinds() {
        let input = binary_batch(&[
            Some(&b"b0"[..]),
            Some(&b"b1"[..]),
            Some(&b"b2"[..]),
            None,
            Some(&b"b4"[..]),
            Some(&b"b5"[..]),
            Some(&b"b6"[..]),
            Some(&b"b7"[..]),
        ]);
        assert_membership_compositions(&input, &["id"], &[1, 7], &[2], &[1, 4], &[4, 6]).await;

        let columns = ["id".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let memory = in_memory_membership(&[pick_pk(&input, &pk_indices, &[1, 7])], &["id"], 1);
        let (_tmp, disk) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[1, 4, 6]), &["id"]).await;
        let blocked = vec![disk, memory];
        assert_eq!(
            assert_matches_oracle(&input, &["id"], &blocked).await,
            vec![0, 2, 3, 5]
        );
    }

    #[tokio::test]
    async fn filters_composite_pk_across_membership_kinds() {
        let input = composite_batch(
            &[
                Some(1),
                Some(2),
                Some(3),
                None,
                Some(4),
                Some(5),
                Some(6),
                Some(7),
            ],
            &[
                Some("a"),
                Some("b"),
                Some("c"),
                Some("d"),
                Some("e"),
                None,
                Some("f"),
                Some("g"),
            ],
        );
        assert_membership_compositions(&input, &["id", "name"], &[1, 7], &[2], &[1, 4], &[4, 5])
            .await;

        let columns = ["id".to_string(), "name".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let memory =
            in_memory_membership(&[pick_pk(&input, &pk_indices, &[1, 7])], &["id", "name"], 1);
        let (_tmp, disk) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[1, 4, 5]), &["id", "name"]).await;
        let blocked = vec![disk, memory];
        assert_eq!(
            assert_matches_oracle(&input, &["id", "name"], &blocked).await,
            vec![0, 2, 3, 6]
        );
    }

    #[tokio::test]
    async fn zero_blocked_rows_returns_batch_without_copy() {
        let input = int64_batch(&[Some(1), Some(2), Some(3)]);
        let pk_batch = int64_batch(&[Some(99)]).project(&[0]).unwrap();
        let memory = in_memory_membership(&[pk_batch], &["id"], 1);
        let original = input.clone();
        let out = filter_batch(input, &["id".to_string()], &[memory])
            .await
            .unwrap();
        assert_eq!(out, original);
        for col in 0..original.num_columns() {
            assert!(Arc::ptr_eq(original.column(col), out.column(col)));
        }
    }

    #[tokio::test]
    async fn stream_in_memory_path_forwards_batch_without_copy() {
        let batch = int64_batch(&[Some(1), Some(2)]);
        let expected = batch.clone();
        let input =
            TestMemoryExec::try_new_exec(&[vec![batch.clone()]], batch.schema(), None).unwrap();
        let pk_batch = int64_batch(&[Some(99)]).project(&[0]).unwrap();
        let memory = in_memory_membership(&[pk_batch], &["id"], 1);
        let exec = PkBlockFilterExec::new(input, vec!["id".to_string()], vec![memory], 1);
        let ctx = SessionContext::new();
        let out: Vec<RecordBatch> = exec
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], expected);
        for col in 0..expected.num_columns() {
            assert!(Arc::ptr_eq(out[0].column(col), expected.column(col)));
        }
    }

    #[tokio::test]
    async fn multi_wave_on_disk_compacts_live_rows_between_waves() {
        // Two OnDisk memberships at io_parallelism = 1 force one wave each (the
        // tightest cap caps a wave at one generation).
        let input = int64_batch(&[Some(1), Some(2), Some(3), Some(4), Some(5), Some(6)]);
        let columns = ["id".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let (_tmp_a, disk_a) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[1, 4]), &["id"]).await;
        let (_tmp_b, disk_b) =
            on_disk_membership(&pick_pk(&input, &pk_indices, &[2, 5]), &["id"]).await;

        // No in-memory hits: wave 1 builds LiveRows, wave 2 compacts them.
        let blocked = vec![disk_a.clone(), disk_b.clone()];
        assert_eq!(
            assert_matches_oracle(&input, &["id"], &blocked).await,
            vec![0, 3]
        );

        // In-memory hits first: an initial LiveRows is built, then wave 1 and
        // wave 2 compact it in place.
        let memory = in_memory_membership(&[pick_pk(&input, &pk_indices, &[3])], &["id"], 1);
        let blocked = vec![disk_a, memory, disk_b];
        assert_eq!(
            assert_matches_oracle(&input, &["id"], &blocked).await,
            vec![0]
        );
    }

    #[tokio::test]
    async fn empty_blocked_skips_pk_column_resolution() {
        // Preserve the pre-resolution `blocked.is_empty()` short-circuit: an
        // empty block-list returns the batch unchanged even without the PK column.
        let batch = int_batch(&[1, 2, 3]);
        let input =
            TestMemoryExec::try_new_exec(&[vec![batch.clone()]], batch.schema(), None).unwrap();
        let exec = PkBlockFilterExec::new(input, vec!["missing_pk".to_string()], Vec::new(), 0);
        assert_eq!(run(exec).await, vec![1, 2, 3]);
    }

    #[tokio::test]
    async fn fully_blocked_batch_returns_empty_batch_with_same_schema() {
        let input = utf8_batch(&[Some("a"), Some("b")]);
        let columns = ["id".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let pk_batch = pick_pk(&input, &pk_indices, &[0, 1]);
        let memory = in_memory_membership(std::slice::from_ref(&pk_batch), &["id"], 1);
        let (_tmp, disk) = on_disk_membership(&pk_batch, &["id"]).await;
        for blocked in [vec![memory.clone()], vec![disk.clone()], vec![disk, memory]] {
            let out = filter_batch(input.clone(), &columns, &blocked)
                .await
                .unwrap();
            assert_eq!(out.num_rows(), 0);
            assert_eq!(out.schema(), input.schema());
            assert_eq!(out, RecordBatch::new_empty(input.schema()));
        }
    }

    #[tokio::test]
    async fn partially_blocked_batch_matches_nullable_mask_filter() {
        let input = binary_batch(&[
            Some(&b"a"[..]),
            Some(&b"b"[..]),
            Some(&b"c"[..]),
            Some(&b"d"[..]),
            Some(&b"e"[..]),
        ]);
        let columns = ["id".to_string()];
        let pk_indices = resolve_pk_indices(&input, &columns).unwrap();
        let pk_batch = pick_pk(&input, &pk_indices, &[1, 3]);
        let memory = in_memory_membership(&[pk_batch], &["id"], 1);
        let out = filter_batch(input.clone(), &columns, &[memory])
            .await
            .unwrap();
        let keep = BooleanArray::from(vec![
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            Some(true),
        ]);
        let expected = filter_record_batch(&input, &keep).unwrap();
        assert_eq!(out, expected);
        assert_eq!(payloads(&out), vec![0, 2, 4]);
    }

    #[tokio::test]
    async fn filters_sliced_batches_with_nonzero_offset() {
        let cases: Vec<(RecordBatch, Vec<&str>)> = vec![
            (
                int64_batch(&[
                    Some(1),
                    Some(2),
                    Some(3),
                    None,
                    Some(5),
                    Some(6),
                    Some(7),
                    Some(8),
                ]),
                vec!["id"],
            ),
            (
                utf8_batch(&[
                    Some("a"),
                    Some("b"),
                    Some("c"),
                    None,
                    Some("e"),
                    Some("f"),
                    Some("g"),
                    Some("h"),
                ]),
                vec!["id"],
            ),
            (
                binary_batch(&[
                    Some(&b"a"[..]),
                    Some(&b"b"[..]),
                    Some(&b"c"[..]),
                    None,
                    Some(&b"e"[..]),
                    Some(&b"f"[..]),
                    Some(&b"g"[..]),
                    Some(&b"h"[..]),
                ]),
                vec!["id"],
            ),
            (
                composite_batch(
                    &[
                        Some(1),
                        Some(2),
                        Some(3),
                        None,
                        Some(5),
                        Some(6),
                        Some(7),
                        Some(8),
                    ],
                    &[
                        Some("a"),
                        Some("b"),
                        Some("c"),
                        Some("d"),
                        Some("e"),
                        None,
                        Some("g"),
                        Some("h"),
                    ],
                ),
                vec!["id", "name"],
            ),
        ];
        for (full, pk_columns) in cases {
            let sliced = full.slice(2, 5);
            let columns = pk_columns
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>();
            let pk_indices = resolve_pk_indices(&sliced, &columns).unwrap();
            let pk_batch = pick_pk(&sliced, &pk_indices, &[1, 3]);
            let memory = in_memory_membership(&[pk_batch], &pk_columns, 1);
            let blocked = vec![memory];
            assert_eq!(
                assert_matches_oracle(&sliced, &pk_columns, &blocked).await,
                vec![2, 4, 6]
            );
        }
    }

    #[derive(Clone, Default)]
    struct WarnEvents(Arc<AtomicUsize>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for WarnEvents {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let fields = event.metadata().fields();
            if *event.metadata().level() == tracing::Level::WARN
                && fields.field("k").is_some()
                && fields.field("kept").is_some()
            {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    async fn run_with_warns(exec: PkBlockFilterExec) -> (usize, Vec<i32>) {
        let events = WarnEvents::default();
        let _guard =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(events.clone()));
        let rows = run(exec).await;
        (events.0.load(Ordering::Relaxed), rows)
    }

    #[tokio::test]
    async fn under_fetch_warning_is_identical_across_stream_paths() {
        let batch = int_batch(&[10, 20, 30]);
        let schema = batch.schema();
        let (_tmp_one, disk_one) = on_disk_membership(&int_batch(&[20]), &["id"]).await;
        let (_tmp_two, disk_two) = on_disk_membership(&int_batch(&[10, 20]), &["id"]).await;
        let memory_one = membership(&[20]);
        let memory_two = membership(&[10, 20]);

        // kept = 2 >= k = 1: no warning on the sync, async, and mixed paths.
        for blocked in [
            vec![memory_one.clone()],
            vec![disk_one.clone()],
            vec![disk_one.clone(), memory_one.clone()],
        ] {
            let input =
                TestMemoryExec::try_new_exec(&[vec![batch.clone()]], schema.clone(), None).unwrap();
            let exec = PkBlockFilterExec::new(input, vec!["id".to_string()], blocked, 1);
            let (warns, rows) = run_with_warns(exec).await;
            assert_eq!(warns, 0);
            assert_eq!(rows, vec![10, 30]);
        }

        // kept = 1 >= k = 1: no warning even though two rows were dropped.
        for blocked in [
            vec![memory_two.clone()],
            vec![disk_two.clone()],
            vec![disk_two.clone(), memory_two.clone()],
        ] {
            let input =
                TestMemoryExec::try_new_exec(&[vec![batch.clone()]], schema.clone(), None).unwrap();
            let exec = PkBlockFilterExec::new(input, vec!["id".to_string()], blocked, 1);
            let (warns, rows) = run_with_warns(exec).await;
            assert_eq!(warns, 0);
            assert_eq!(rows, vec![30]);
        }

        // input_seen = 3 >= k = 2, kept = 1 < 2: warns once on each path.
        for blocked in [
            vec![memory_two.clone()],
            vec![disk_two.clone()],
            vec![disk_one, memory_two.clone()],
        ] {
            let input =
                TestMemoryExec::try_new_exec(&[vec![batch.clone()]], schema.clone(), None).unwrap();
            let exec = PkBlockFilterExec::new(input, vec!["id".to_string()], blocked, 2);
            let (warns, rows) = run_with_warns(exec).await;
            assert_eq!(warns, 1);
            assert_eq!(rows, vec![30]);
        }

        // input_seen = 2 < k = 3: never warns even though kept = 0.
        let small = int_batch(&[10, 20]);
        let input =
            TestMemoryExec::try_new_exec(&[vec![small.clone()]], small.schema(), None).unwrap();
        let exec =
            PkBlockFilterExec::new(input, vec!["id".to_string()], vec![memory_two.clone()], 3);
        let (warns, rows) = run_with_warns(exec).await;
        assert_eq!(warns, 0);
        assert!(rows.is_empty());

        // Multiple batches under-fetch: input_seen = 4 >= k = 2, kept = 1 < 2.
        let second = int_batch(&[40]);
        let input = TestMemoryExec::try_new_exec(&[vec![batch, second]], schema, None).unwrap();
        let exec = PkBlockFilterExec::new(
            input,
            vec!["id".to_string()],
            vec![membership(&[10, 20, 30])],
            2,
        );
        let (warns, rows) = run_with_warns(exec).await;
        assert_eq!(warns, 1);
        assert_eq!(rows, vec![40]);
    }
}
