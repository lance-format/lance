// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Drop superseded rows from a per-source result by primary-key membership.
//!
//! Drops a row when any newer generation's membership ([`GenMembership`])
//! contains its primary key — in-memory generations probe their PK index by
//! value, SSTables probe their on-disk PK BTree. Used both as the KNN
//! post-filter (vector search, with over-fetch) and the cross-generation scan
//! filter (`k = 0`).
//!
//! Cross-generation only: within-gen duplicates collapse via the global dedup's
//! `(generation, freshness)` tiebreaker.
//!
//! Post-filters an over-fetched KNN (the planner's `overfetch_factor`); warns
//! when a source had >= k candidates but < k survived (over-fetch too small).
//!
//! Searches filter a few candidates, one batch at a time: each generation is
//! probed once per batch via [`GenMembership::contains_keys`], narrowing to the
//! rows no newer generation has blocked yet.
//!
//! A scan ([`PkBlockFilterExec::for_scan`]) reads whole sources, where probing
//! every newer SSTable for every row would cost rows × SSTables. It instead
//! answers each row from the scan's shared [`NewerKeys`] map with one lookup,
//! plus a direct probe of the newer in-memory generations, and filters batches
//! in parallel while emitting them in input order. A scan arm that reads its
//! whole source builds the map at once; one with a filter or a limit probes
//! until its probes would have paid for the map. When the map cannot be built
//! (its key type or memory limit), the arm keeps probing, still in parallel.

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow::compute::filter_record_batch;
use arrow_array::{BooleanArray, RecordBatch};
use arrow_schema::SchemaRef;
use datafusion::common::ScalarValue;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryPool;
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use futures::future::{BoxFuture, ready};
use futures::stream::FuturesOrdered;
use futures::{FutureExt, Stream, StreamExt, TryFutureExt};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use tracing::warn;
use uuid::Uuid;

use super::super::block_list::{GenMembership, on_disk_pk_key};
use super::super::data_source::LsmGeneration;
use super::super::newer_keys::{ArmKey, NewerKeys, NewerKeysSource};
use super::pk::resolve_pk_indices;

/// A scan arm's part of the scan's newer keys.
#[derive(Debug)]
pub struct ScanArm {
    /// The scan's map source; `None` when no newer SSTable blocks this arm.
    newer_keys: Option<Arc<NewerKeysSource>>,
    arm: Option<ArmKey>,
    /// The newer in-memory generations, probed directly.
    in_memory: Vec<GenMembership>,
    /// Newer SSTables, each probed per row while the map is not in use.
    on_disk: usize,
    /// Build the map at the first batch: the arm reads its whole source.
    eager: bool,
}

impl ScanArm {
    pub fn new(
        newer_keys: Option<Arc<NewerKeysSource>>,
        shard_id: Option<Uuid>,
        generation: LsmGeneration,
        blocked: &[GenMembership],
        eager: bool,
    ) -> Self {
        let in_memory: Vec<GenMembership> = blocked
            .iter()
            .filter(|membership| matches!(membership, GenMembership::InMemory { .. }))
            .cloned()
            .collect();
        let on_disk = blocked.len() - in_memory.len();
        let arm = newer_keys
            .as_ref()
            .filter(|_| on_disk > 0)
            .and_then(|keys| keys.arm(shard_id, generation));
        Self {
            newer_keys: newer_keys.filter(|_| arm.is_some()),
            arm,
            in_memory,
            on_disk,
            eager,
        }
    }

    /// The map for a batch of `rows`, or `None` to probe it.
    fn newer_keys(
        &self,
        rows: usize,
        pool: &Arc<dyn MemoryPool>,
        inserted: &Count,
    ) -> BoxFuture<'static, DFResult<Option<Arc<NewerKeys>>>> {
        let Some(source) = &self.newer_keys else {
            return ready(Ok(None)).boxed();
        };
        if let Some(built) = source.built() {
            return ready(Ok(built)).boxed();
        }
        if self.eager || source.charge_probes((rows * self.on_disk) as u64) {
            return source
                .get(pool.clone(), inserted.clone())
                .map_err(|e| DataFusionError::Execution(e.to_string()))
                .boxed();
        }
        ready(Ok(None)).boxed()
    }
}

#[derive(Debug, Clone)]
enum Mode {
    /// Probe each newer generation, one batch at a time.
    Probe,
    Scan(Arc<ScanArm>),
}

/// Filters out rows whose PK is contained in any newer generation's membership.
#[derive(Debug)]
pub struct PkBlockFilterExec {
    input: Arc<dyn ExecutionPlan>,
    pk_columns: Vec<String>,
    /// Newer generations' membership; a row is blocked if any contains its PK.
    blocked: Vec<GenMembership>,
    /// Target neighbor count, used only to warn on a per-source under-fetch.
    k: usize,
    mode: Mode,
    metrics: ExecutionPlanMetricsSet,
    properties: Arc<PlanProperties>,
}

impl PkBlockFilterExec {
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        pk_columns: Vec<String>,
        blocked: Vec<GenMembership>,
        k: usize,
    ) -> Self {
        Self::with_mode(input, pk_columns, blocked, k, Mode::Probe)
    }

    /// The scan filter: rows are tested against the scan's newer keys and
    /// batches are filtered in parallel, in order.
    pub fn for_scan(
        input: Arc<dyn ExecutionPlan>,
        pk_columns: Vec<String>,
        blocked: Vec<GenMembership>,
        arm: ScanArm,
    ) -> Self {
        Self::with_mode(input, pk_columns, blocked, 0, Mode::Scan(Arc::new(arm)))
    }

    fn with_mode(
        input: Arc<dyn ExecutionPlan>,
        pk_columns: Vec<String>,
        blocked: Vec<GenMembership>,
        k: usize,
        mode: Mode,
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
            mode,
            metrics: ExecutionPlanMetricsSet::new(),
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
        Ok(Arc::new(Self::with_mode(
            children[0].clone(),
            self.pk_columns.clone(),
            self.blocked.clone(),
            self.k,
            self.mode.clone(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context.clone())?;
        Ok(Box::pin(self.stream(input, partition, &context)))
    }
}

impl PkBlockFilterExec {
    fn stream(
        &self,
        input: SendableRecordBatchStream,
        partition: usize,
        context: &TaskContext,
    ) -> PkBlockFilterStream {
        let config = Arc::new(FilterConfig {
            pk_columns: self.pk_columns.clone(),
            blocked: self.blocked.clone(),
        });
        let filter = match &self.mode {
            Mode::Probe => BatchFilter::Probe(config),
            Mode::Scan(arm) => BatchFilter::Scan(Arc::new(ScanBatchFilter {
                config,
                arm: arm.clone(),
                pool: context.memory_pool().clone(),
                probed_rows: MetricBuilder::new(&self.metrics).counter("probed_rows", partition),
                mapped_rows: MetricBuilder::new(&self.metrics).counter("mapped_rows", partition),
                inserted_keys: MetricBuilder::new(&self.metrics)
                    .counter("inserted_keys", partition),
            })),
        };
        PkBlockFilterStream {
            input,
            input_done: false,
            filter,
            in_flight: FuturesOrdered::new(),
            max_in_flight: get_num_compute_intensive_cpus(),
            emitted: 0,
            k: self.k,
            schema: self.schema(),
            input_seen: 0,
            kept: 0,
            warned: false,
        }
    }
}

/// Immutable per-stream filter config. Shared into each batch's `'static` async
/// future by a single `Arc` clone, rather than deep-cloning the PK columns and
/// memberships per batch.
struct FilterConfig {
    pk_columns: Vec<String>,
    blocked: Vec<GenMembership>,
}

struct ScanBatchFilter {
    config: Arc<FilterConfig>,
    arm: Arc<ScanArm>,
    pool: Arc<dyn MemoryPool>,
    /// Rows tested by probing the newer SSTables.
    probed_rows: Count,
    /// Rows tested against the newer keys map.
    mapped_rows: Count,
    /// Keys this partition inserted while building the map.
    inserted_keys: Count,
}

impl ScanBatchFilter {
    async fn filter(self: Arc<Self>, batch: RecordBatch) -> DFResult<RecordBatch> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(batch);
        }
        let pk_indices = resolve_pk_indices(&batch, &self.config.pk_columns)?;
        let newer_keys = self
            .arm
            .newer_keys(rows, &self.pool, &self.inserted_keys)
            .await?
            .filter(|keys| keys.accepts(&batch, &pk_indices));
        if self.arm.on_disk > 0 && newer_keys.is_none() {
            self.probed_rows.add(rows);
            let config = self.config.clone();
            return SpawnedTask::spawn(async move {
                filter_batch(batch, &config.pk_columns, &config.blocked).await
            })
            .join_unwind()
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        }
        if newer_keys.is_some() {
            self.mapped_rows.add(rows);
        }
        spawn_cpu(move || {
            let blocked = match (&newer_keys, self.arm.arm) {
                (Some(keys), Some(arm)) => keys
                    .blocked_rows(&batch, &pk_indices, arm)
                    .map_err(|e| DataFusionError::Execution(e.to_string()))?,
                _ => vec![false; batch.num_rows()],
            };
            filter_in_memory(batch, &pk_indices, blocked, &self.arm.in_memory)
        })
        .await
    }
}

/// Drop the rows already `blocked`, and those a newer in-memory generation
/// visibly holds.
fn filter_in_memory(
    batch: RecordBatch,
    pk_indices: &[usize],
    mut blocked: Vec<bool>,
    in_memory: &[GenMembership],
) -> DFResult<RecordBatch> {
    if !in_memory.is_empty() {
        for (row, blocked) in blocked.iter_mut().enumerate() {
            if *blocked {
                continue;
            }
            let key = row_key(&batch, pk_indices, row)?;
            *blocked = in_memory
                .iter()
                .any(|membership| membership.contains_in_memory(&key).unwrap_or(false));
        }
    }
    let keep = BooleanArray::from_iter(blocked.into_iter().map(|b| Some(!b)));
    filter_record_batch(&batch, &keep).map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
}

/// Row `row`'s key in the index key space.
fn row_key(batch: &RecordBatch, pk_indices: &[usize], row: usize) -> DFResult<ScalarValue> {
    let values: Vec<ScalarValue> = pk_indices
        .iter()
        .map(|&col| ScalarValue::try_from_array(batch.column(col), row))
        .collect::<DFResult<_>>()?;
    on_disk_pk_key(&values).map_err(|e| DataFusionError::Execution(e.to_string()))
}

enum BatchFilter {
    Probe(Arc<FilterConfig>),
    Scan(Arc<ScanBatchFilter>),
}

impl BatchFilter {
    fn start(&self, batch: RecordBatch) -> BoxFuture<'static, DFResult<RecordBatch>> {
        match self {
            Self::Probe(config) => {
                let config = config.clone();
                async move { filter_batch(batch, &config.pk_columns, &config.blocked).await }
                    .boxed()
            }
            Self::Scan(filter) => filter.clone().filter(batch).boxed(),
        }
    }
}

struct PkBlockFilterStream {
    input: SendableRecordBatchStream,
    input_done: bool,
    filter: BatchFilter,
    /// Filters of the batches read so far and not yet emitted, in input
    /// order.
    in_flight: FuturesOrdered<BoxFuture<'static, DFResult<RecordBatch>>>,
    max_in_flight: usize,
    emitted: usize,
    k: usize,
    schema: SchemaRef,
    input_seen: usize,
    kept: usize,
    warned: bool,
}

impl PkBlockFilterStream {
    /// How many batches may be in flight. A scan widens one batch per batch
    /// emitted, so one under a limit reads at most about twice what its
    /// consumer took.
    fn window(&self) -> usize {
        match self.filter {
            BatchFilter::Probe(_) => 1,
            BatchFilter::Scan(_) => self.max_in_flight.min(self.emitted + 1),
        }
    }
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
        .map(|row| row_key(&batch, &pk_indices, row))
        .collect::<DFResult<_>>()?;

    // A row is dropped if any newer generation contains its key. Probe each
    // generation once (batched) rather than once per row, narrowing to the
    // still-live rows so an already-blocked row isn't re-probed against older
    // generations.
    let mut blocked_row = vec![false; keys.len()];
    let mut live: Vec<usize> = (0..keys.len()).collect();
    for membership in blocked {
        if live.is_empty() {
            break;
        }
        let live_keys: Vec<ScalarValue> = live.iter().map(|&i| keys[i].clone()).collect();
        let mask = membership.contains_keys(&live_keys).await.map_err(to_df)?;
        let mut next_live = Vec::with_capacity(live.len());
        for (pos, &row) in live.iter().enumerate() {
            if mask[pos] {
                blocked_row[row] = true;
            } else {
                next_live.push(row);
            }
        }
        live = next_live;
    }

    let keep = BooleanArray::from_iter(blocked_row.into_iter().map(|b| Some(!b)));
    filter_record_batch(&batch, &keep).map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
}

impl Stream for PkBlockFilterStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        while !this.input_done && this.in_flight.len() < this.window() {
            match this.input.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(batch))) => {
                    this.input_seen += batch.num_rows();
                    let filter = this.filter.start(batch);
                    this.in_flight.push_back(filter);
                }
                // Queued behind the batches read before it. A stream that
                // returned an error must not be polled again.
                Poll::Ready(Some(Err(e))) => {
                    this.input_done = true;
                    this.in_flight.push_back(ready(Err(e)).boxed());
                }
                Poll::Ready(None) => this.input_done = true,
                Poll::Pending => break,
            }
        }
        match this.in_flight.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(out))) => {
                this.emitted += 1;
                this.kept += out.num_rows();
                Poll::Ready(Some(Ok(out)))
            }
            Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(e))),
            // Nothing in flight: the input is pending, or done.
            Poll::Ready(None) if !this.input_done => Poll::Pending,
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
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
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
        BlockLists, compute_source_block_lists, write_pk_sidecar,
    };
    use crate::dataset::mem_wal::scanner::data_source::LsmDataSource;
    use crate::dataset::mem_wal::scanner::newer_keys::DEFAULT_MAX_BYTES;
    use crate::dataset::{Dataset, WriteParams};
    use arrow::compute::cast;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{
        ArrayRef, Date32Array, Int32Array, Int64Array, RecordBatchIterator, StringArray,
        UInt32Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_physical_plan::test::TestMemoryExec;
    use futures::TryStreamExt;
    use rstest::rstest;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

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

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum KeyKind {
        Int64,
        UInt32,
        Utf8,
        /// `(a Int32, b Utf8)`, `b` null for every id divisible by 11.
        Composite,
        /// Utf8 keys read dictionary-encoded: not a key type the boundary
        /// accepts, so the map leaves such batches to the probe.
        Dictionary,
        /// A key type the map does not cover.
        Date32,
    }

    impl KeyKind {
        fn pk_columns(self) -> Vec<String> {
            match self {
                Self::Composite => vec!["a".to_string(), "b".to_string()],
                _ => vec!["id".to_string()],
            }
        }
    }

    /// A deterministic pseudo-random sequence (PCG constants).
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }

        fn ids(&mut self, universe: u64, percent: u64) -> Vec<u64> {
            (0..universe)
                .filter(|_| self.below(100) < percent)
                .collect()
        }
    }

    /// The key columns of `ids` as the generations store them.
    fn stored_batch(kind: KeyKind, ids: &[u64]) -> RecordBatch {
        let (fields, columns): (Vec<Field>, Vec<ArrayRef>) = match kind {
            KeyKind::Int64 => (
                vec![Field::new("id", DataType::Int64, false)],
                vec![Arc::new(Int64Array::from_iter_values(
                    ids.iter().map(|&id| id as i64 - 100),
                ))],
            ),
            KeyKind::UInt32 => (
                vec![Field::new("id", DataType::UInt32, false)],
                vec![Arc::new(UInt32Array::from_iter_values(
                    ids.iter().map(|&id| id as u32 * 1_000_003),
                ))],
            ),
            KeyKind::Utf8 | KeyKind::Dictionary => (
                vec![Field::new("id", DataType::Utf8, false)],
                vec![Arc::new(StringArray::from_iter_values(
                    ids.iter().map(|id| format!("key-{id}")),
                ))],
            ),
            KeyKind::Composite => (
                vec![
                    Field::new("a", DataType::Int32, false),
                    Field::new("b", DataType::Utf8, true),
                ],
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        ids.iter().map(|&id| (id / 7) as i32),
                    )),
                    Arc::new(StringArray::from_iter(
                        ids.iter()
                            .map(|&id| (id % 11 != 0).then(|| format!("b{}", id % 7))),
                    )),
                ],
            ),
            KeyKind::Date32 => (
                vec![Field::new("id", DataType::Date32, false)],
                vec![Arc::new(Date32Array::from_iter_values(
                    ids.iter().map(|&id| id as i32),
                ))],
            ),
        };
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    /// `ids` as a scan arm reads them.
    fn input_batch(kind: KeyKind, ids: &[u64]) -> RecordBatch {
        let batch = stored_batch(kind, ids);
        if kind != KeyKind::Dictionary {
            return batch;
        }
        let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "id",
            dictionary.clone(),
            false,
        )]));
        RecordBatch::try_new(schema, vec![cast(batch.column(0), &dictionary).unwrap()]).unwrap()
    }

    async fn write_generation(kind: KeyKind, path: &str, ids: &[u64]) {
        let batch = stored_batch(kind, ids);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        Dataset::write(reader, path, Some(WriteParams::default()))
            .await
            .unwrap();
        let pk_columns = kind.pk_columns();
        let pk_columns: Vec<&str> = pk_columns.iter().map(String::as_str).collect();
        write_pk_sidecar(path, &[batch], &pk_columns).await.unwrap();
    }

    /// A memtable holding `visible` and, past its visible prefix, `hidden`.
    fn memtable(
        kind: KeyKind,
        shard: Uuid,
        generation: u64,
        visible: &[u64],
        hidden: &[u64],
    ) -> LsmDataSource {
        let store = BatchStore::with_capacity(16);
        let mut index = IndexStore::new();
        let pk: Vec<(String, i32)> = kind
            .pk_columns()
            .into_iter()
            .enumerate()
            .map(|(i, column)| (column, i as i32))
            .collect();
        index.enable_pk_index(&pk);
        let mut schema = None;
        for ids in [visible, hidden] {
            let batch = stored_batch(kind, ids);
            schema = Some(batch.schema());
            let (position, offset, _) = store.append(batch.clone()).unwrap();
            index
                .insert_with_batch_position(&batch, offset, Some(position))
                .unwrap();
        }
        LsmDataSource::ActiveMemTable {
            batch_store: Arc::new(store),
            index_store: Arc::new(index),
            schema: schema.unwrap(),
            shard_id: shard,
            generation: LsmGeneration::memtable(generation),
            visible_batch_count: 1,
        }
    }

    /// A base table and two shards, each with two SSTables and a partly
    /// visible memtable. Keys overlap across shards, so the per-shard rule
    /// matters.
    struct Fixture {
        kind: KeyKind,
        sources: Vec<LsmDataSource>,
        lists: BlockLists,
        rng: Lcg,
        _dir: tempfile::TempDir,
    }

    async fn fixture(kind: KeyKind, seed: u64) -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap().to_string();
        let mut rng = Lcg(seed + 1);
        let base_path = format!("{root}/base");
        write_generation(kind, &base_path, &[0]).await;
        let base = Arc::new(Dataset::open(&base_path).await.unwrap());
        let mut sources = vec![LsmDataSource::BaseTable { dataset: base }];
        for shard in [Uuid::from_u128(1), Uuid::from_u128(2)] {
            for generation in 1..=2 {
                let path = format!("{root}/{shard}/gen_{generation}");
                write_generation(kind, &path, &rng.ids(200, 30)).await;
                sources.push(LsmDataSource::SsTable {
                    path,
                    shard_id: shard,
                    generation: LsmGeneration::memtable(generation),
                });
            }
            let (visible, hidden) = (rng.ids(200, 10), rng.ids(200, 10));
            sources.push(memtable(kind, shard, 3, &visible, &hidden));
        }
        let lists = Box::pin(compute_source_block_lists(&sources, None, None, None))
            .await
            .unwrap();
        Fixture {
            kind,
            sources,
            lists,
            rng,
            _dir: dir,
        }
    }

    impl Fixture {
        /// Arms with a newer generation, with their newer memberships.
        fn arms(&self) -> Vec<(Option<Uuid>, LsmGeneration, Vec<GenMembership>)> {
            self.sources
                .iter()
                .filter_map(|source| {
                    let key = (source.shard_id(), source.generation());
                    let blocked = self.lists.by_source.get(&key)?;
                    Some((key.0, key.1, blocked.clone()))
                })
                .collect()
        }

        /// Batches of keys from the universe and past it, of uneven sizes.
        fn input(&mut self) -> Vec<RecordBatch> {
            (0..6)
                .map(|_| {
                    let rows = 1 + self.rng.below(97);
                    let ids: Vec<u64> = (0..rows).map(|_| self.rng.below(230)).collect();
                    input_batch(self.kind, &ids)
                })
                .collect()
        }

        fn source(&self, max_bytes: usize) -> Arc<NewerKeysSource> {
            Arc::new(
                NewerKeysSource::new(
                    self.lists.on_disk.clone(),
                    self.kind.pk_columns().len(),
                    max_bytes,
                )
                .unwrap(),
            )
        }
    }

    async fn probe_filter(
        batches: &[RecordBatch],
        pk_columns: &[String],
        blocked: &[GenMembership],
    ) -> DFResult<Vec<RecordBatch>> {
        let mut out = Vec::new();
        for batch in batches {
            out.push(filter_batch(batch.clone(), pk_columns, blocked).await?);
        }
        Ok(out)
    }

    fn scan_exec(
        batches: &[RecordBatch],
        pk_columns: &[String],
        blocked: &[GenMembership],
        arm: ScanArm,
    ) -> PkBlockFilterExec {
        let input =
            TestMemoryExec::try_new_exec(&[batches.to_vec()], batches[0].schema(), None).unwrap();
        PkBlockFilterExec::for_scan(input, pk_columns.to_vec(), blocked.to_vec(), arm)
    }

    fn context_with_pool(pool: Arc<dyn MemoryPool>) -> SessionContext {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .build_arc()
            .unwrap();
        SessionContext::new_with_config_rt(SessionConfig::new(), runtime)
    }

    fn metric(exec: &PkBlockFilterExec, name: &str) -> usize {
        exec.metrics()
            .unwrap()
            .sum_by_name(name)
            .map_or(0, |value| value.as_usize())
    }

    /// The scan path drops exactly the rows the per-generation probe drops,
    /// in the same order, whether it builds the map at once, after probing,
    /// or cannot build it at all.
    #[rstest]
    #[case::int64(KeyKind::Int64)]
    #[case::uint32(KeyKind::UInt32)]
    #[case::utf8(KeyKind::Utf8)]
    #[case::composite(KeyKind::Composite)]
    #[case::dictionary(KeyKind::Dictionary)]
    #[case::unsupported_type(KeyKind::Date32)]
    #[tokio::test]
    async fn scan_filter_matches_probe_filter(#[case] kind: KeyKind) {
        let pk_columns = kind.pk_columns();
        for seed in 0..2 {
            let mut fixture = fixture(kind, seed).await;
            for (shard, generation, blocked) in fixture.arms() {
                let batches = fixture.input();
                let expected = probe_filter(&batches, &pk_columns, &blocked).await;
                for (eager, max_bytes) in [
                    (true, DEFAULT_MAX_BYTES),
                    (false, DEFAULT_MAX_BYTES),
                    (true, 1),
                ] {
                    let source = fixture.source(max_bytes);
                    let arm =
                        ScanArm::new(Some(source.clone()), shard, generation, &blocked, eager);
                    let uses_map = arm.on_disk > 0;
                    let exec = scan_exec(&batches, &pk_columns, &blocked, arm);
                    let got: DFResult<Vec<RecordBatch>> = exec
                        .execute(0, SessionContext::new().task_ctx())
                        .unwrap()
                        .try_collect()
                        .await;
                    let case = format!(
                        "seed {seed}, arm {shard:?}/{generation:?}, eager {eager}, max_bytes {max_bytes}"
                    );
                    match (&got, &expected) {
                        (Ok(got), Ok(expected)) => assert_eq!(got, expected, "{case}"),
                        (Err(got), Err(expected)) => {
                            assert_eq!(got.to_string(), expected.to_string(), "{case}")
                        }
                        _ => panic!("{case}: got {got:?}, expected {expected:?}"),
                    }
                    if uses_map && eager {
                        let built = source.built().expect(&case).is_some();
                        assert_eq!(built, max_bytes > 1 && kind != KeyKind::Date32, "{case}");
                        let answered = built && kind != KeyKind::Dictionary;
                        assert_eq!(metric(&exec, "probed_rows") == 0, answered, "{case}");
                    }
                }
            }
        }
    }

    /// A pool that refuses the map part way through its build leaves the
    /// scan probing, with the same rows.
    #[tokio::test]
    async fn pool_refusal_during_build_falls_back_to_probing() {
        let kind = KeyKind::Int64;
        let pk_columns = kind.pk_columns();
        let mut fixture = fixture(kind, 7).await;
        let (shard, generation, blocked) = fixture
            .arms()
            .into_iter()
            .find(|(shard, _, _)| shard.is_none())
            .unwrap();
        let batches = fixture.input();
        let expected = probe_filter(&batches, &pk_columns, &blocked).await.unwrap();
        // Room for one SSTable's ~60 keys (a 128-bucket table), not for all.
        let pool = Arc::new(GreedyMemoryPool::new(3000));
        let source = fixture.source(DEFAULT_MAX_BYTES);
        let arm = ScanArm::new(Some(source.clone()), shard, generation, &blocked, true);
        let exec = scan_exec(&batches, &pk_columns, &blocked, arm);
        let got: Vec<RecordBatch> = exec
            .execute(0, context_with_pool(pool.clone()).task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(got, expected);
        assert!(source.built().unwrap().is_none());
        assert!(
            metric(&exec, "inserted_keys") > 0,
            "refused after inserting"
        );
        assert_eq!(pool.reserved(), 0);
    }

    /// A scan dropped part way leaves nothing running and returns the map's
    /// memory.
    #[tokio::test]
    async fn dropped_scan_releases_tasks_and_memory() {
        let kind = KeyKind::Int64;
        let pk_columns = kind.pk_columns();
        let mut fixture = fixture(kind, 3).await;
        let (shard, generation, blocked) = fixture
            .arms()
            .into_iter()
            .find(|(shard, _, _)| shard.is_none())
            .unwrap();
        let batches: Vec<RecordBatch> = (0..20).flat_map(|_| fixture.input()).collect();
        let pool = Arc::new(GreedyMemoryPool::new(1 << 30));
        let source = fixture.source(DEFAULT_MAX_BYTES);
        let tracked = Arc::downgrade(&source);
        let exec = scan_exec(
            &batches,
            &pk_columns,
            &blocked,
            ScanArm::new(Some(source), shard, generation, &blocked, true),
        );
        let mut stream = exec
            .execute(0, context_with_pool(pool.clone()).task_ctx())
            .unwrap();
        stream.next().await.unwrap().unwrap();
        stream.next().await.unwrap().unwrap();
        assert!(pool.reserved() > 0, "the map is reserved while in use");
        drop(stream);
        drop(exec);
        for _ in 0..500 {
            if tracked.upgrade().is_none() && pool.reserved() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(tracked.upgrade().is_none(), "no task holds the scan's map");
        assert_eq!(pool.reserved(), 0);
    }

    /// Under a consumer that stops early, the scan reads at most about twice
    /// the batches it emitted.
    #[tokio::test]
    async fn scan_read_ahead_grows_with_emitted_batches() {
        let batches: Vec<RecordBatch> = (0..64).map(|id| int_batch(&[id])).collect();
        let schema = batches[0].schema();
        let reads = Arc::new(AtomicUsize::new(0));
        let counted = {
            let reads = reads.clone();
            futures::stream::iter(batches.clone()).map(move |batch| {
                reads.fetch_add(1, Ordering::SeqCst);
                Ok::<_, DataFusionError>(batch)
            })
        };
        let input: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema.clone(), counted));
        let blocked = vec![membership(&[3])];
        let arm = ScanArm::new(
            None,
            Some(Uuid::from_u128(1)),
            LsmGeneration::memtable(1),
            &blocked,
            true,
        );
        let exec = scan_exec(&batches, &["id".to_string()], &blocked, arm);
        let mut stream = exec.stream(input, 0, &SessionContext::new().task_ctx());
        for taken in 1..=3 {
            stream.next().await.unwrap().unwrap();
            let read = reads.load(Ordering::SeqCst);
            assert!(read <= 2 * taken, "read {read} batches for {taken} taken");
        }
    }

    /// An input error is emitted after the batches read before it, and the
    /// input is not polled again, however wide the window.
    #[tokio::test]
    async fn scan_stops_reading_after_an_input_error() {
        let batches = vec![int_batch(&[1, 2, 3]), int_batch(&[3, 4])];
        let schema = batches[0].schema();
        let failing = futures::stream::iter(vec![
            Ok(batches[0].clone()),
            Ok(batches[1].clone()),
            Err(DataFusionError::Execution("input failed".to_string())),
        ])
        .chain(futures::stream::poll_fn(
            |_| -> Poll<Option<DFResult<RecordBatch>>> {
                panic!("input polled after it returned an error")
            },
        ));
        let input: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, failing));
        let blocked = vec![membership(&[3])];
        let arm = ScanArm::new(
            None,
            Some(Uuid::from_u128(1)),
            LsmGeneration::memtable(1),
            &blocked,
            true,
        );
        let exec = scan_exec(&batches, &["id".to_string()], &blocked, arm);
        let mut stream = exec.stream(input, 0, &SessionContext::new().task_ctx());
        stream.max_in_flight = 4;
        let ids = |batch: RecordBatch| batch["id"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(ids(stream.next().await.unwrap().unwrap()), vec![1, 2]);
        assert_eq!(ids(stream.next().await.unwrap().unwrap()), vec![4]);
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(error.to_string().contains("input failed"), "{error}");
        assert!(stream.next().await.is_none());
    }
}
