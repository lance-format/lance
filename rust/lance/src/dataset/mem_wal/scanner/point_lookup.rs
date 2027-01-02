// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Point lookup planner for LSM scanner.
//!
//! Provides efficient primary key-based point lookups across LSM levels.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::compute::{filter_record_batch, not};
use arrow_array::cast::AsArray;
use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions};
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::{Column, Literal, NotExpr};
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties, SendableRecordBatchStream,
};
use datafusion::prelude::{Expr, SessionContext};
use futures::TryStreamExt;
use lance_arrow::RecordBatchExt;
use lance_core::utils::bloomfilter::sbbf::Sbbf;
use lance_core::{Result, is_system_column};
use lance_datafusion::exec::OneShotExec;
use tracing::instrument;

use crate::blob::logical_to_prepared_blob_schema;
use crate::dataset::blob::prepared_blob_batch_to_descriptors;
use crate::dataset::mem_wal::index::{IndexStore, MemTableVisibility};
use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
use crate::dataset::mem_wal::{TOMBSTONE, relax_non_pk_nullability};

use super::block_list::sstable_io_parallelism_cap;
use super::collector::{InMemoryMemTableRef, LsmDataSourceCollector};
use super::data_source::LsmDataSource;
use super::exec::{
    BloomFilterGuardExec, CoalesceFirstExec, SsTablePointLookupExec, compute_pk_hash_from_scalars,
};
use super::generation_read::{GenerationRead, memtable_matches_table};
use super::projection::{
    DISTANCE_COLUMN, build_scanner_projection, canonical_output_schema, force_schema, null_columns,
    project_to_canonical, validate_projection_names, wants_row_address, wants_row_id,
};
use super::sstable_cache::{DatasetCache, SsTableWarmer, open_sstable};
use super::unload_blob_v2_schema;
use crate::dataset::mem_wal::reconcile::relabel_to;
use crate::session::Session;
use lance_io::storage::StorageParams;

/// Keys resolved per on-disk pass. Each unresolved key becomes a literal in
/// every source's `IN` filter, so planning memory grows with the key count;
/// past this many keys, the sources are scanned once per chunk instead.
const ON_DISK_LOOKUP_CHUNK_KEYS: usize = 4096;

/// Plans point lookup queries over LSM data.
///
/// Point lookups are optimized for primary key-based queries where we expect
/// to find at most one row. The query plan uses:
///
/// 1. **Bloom filter guards**: Skip generations that definitely don't contain the key
/// 2. **Short-circuit evaluation**: Stop after finding the first match
/// 3. **Newest-first ordering**: Check newer generations before older ones
///
/// # Query Plan Structure
///
/// Each source returns its newest visible match first. `GlobalLimitExec`
/// with limit=1 keeps that row before the newest-first coalesce.
///
/// ```text
/// CoalesceFirstExec: return_first_non_null
///   BloomFilterGuardExec: gen=3
///     GlobalLimitExec: limit=1
///       FilterExec: pk = target
///         ScanExec: memtable_gen_3
///   BloomFilterGuardExec: gen=2
///     GlobalLimitExec: limit=1
///       SsTablePointLookupExec: PK sidecar -> single-row take
///   BloomFilterGuardExec: gen=1
///     GlobalLimitExec: limit=1
///       SsTablePointLookupExec: PK sidecar -> single-row take
///   GlobalLimitExec: limit=1
///     FilterExec: pk = target
///       ScanExec: base_table
/// ```
///
/// The base table doesn't use a bloom filter guard because:
/// - It's the fallback when no memtable has the key
/// - Bloom filters for the base table would be too large
pub struct LsmPointLookupPlanner {
    /// Data source collector.
    collector: LsmDataSourceCollector,
    /// Primary key column names.
    pk_columns: Vec<String>,
    /// Schema of the base table.
    base_schema: SchemaRef,
    /// Bloom filters for each memtable generation.
    /// Map: generation -> bloom filter
    bloom_filters: std::collections::HashMap<u64, Arc<Sbbf>>,
    /// Session threaded into SSTable opens (shared caches).
    session: Option<Arc<Session>>,
    /// Store params for opening SSTables, reusing the base dataset's store.
    store_params: Option<StorageParams>,
    /// Cache of opened SSTable datasets.
    sstable_cache: Option<Arc<dyn DatasetCache>>,
    /// Optional warmer fired on first open of an SSTable.
    warmer: Option<Arc<dyn SsTableWarmer>>,
    /// Precomputed canonical output schema for the no-projection case, so the
    /// hot `lookup(.., None)` path clones an `Arc` instead of rebuilding the
    /// schema on every call.
    none_target: SchemaRef,
    /// Shared DataFusion task context for plan execution. Built once and reused
    /// across lookups: `SessionContext::new()` per lookup is a real fixed cost
    /// on the plan fallback path (the part of point-lookup latency that doesn't
    /// scale with generation count).
    task_ctx: Arc<TaskContext>,
    /// Prefix of the in-memory memtables this planner reads. Applies to the fast
    /// BTree probe and the plan fallback alike, so both resolve a key the same.
    visibility: MemTableVisibility,
    /// `base_schema` with each field's id, which is what resolves a flushed
    /// generation's columns to the table's. Defaults to `base_schema`, which
    /// carries them when the caller built it from a Lance schema.
    identity_schema: SchemaRef,
    /// Whether every in-memory memtable uses the table's current schema. The
    /// fast paths read columns by the table's names, so if any memtable was
    /// created before a schema change, lookups take the slower plan path.
    in_memory_matches_table: bool,
    /// The base schema as the caller declared it, blob columns not yet
    /// rewritten to the layout this planner returns.
    declared_base_schema: SchemaRef,
    /// The identity schema as the caller declared it (defaults to
    /// `declared_base_schema` until [`Self::with_identity_schema`] is called).
    declared_identity_schema: SchemaRef,
    /// See [`Self::with_prepared_blobs`].
    prepared_blobs: bool,
    /// Deferred schema error if [`Self::with_identity_schema`] was called after
    /// [`Self::with_prepared_blobs`] with a schema that cannot be prepared.
    prepared_blobs_error: Option<lance_core::error::CloneableError>,
    /// Source scans built so far, so tests can tell which sources a call read.
    #[cfg(test)]
    source_scans: std::sync::atomic::AtomicUsize,
}

/// Whether every in-memory memtable `collector` holds matches `table_schema`.
fn in_memory_matches_table(collector: &LsmDataSourceCollector, table_schema: &Schema) -> bool {
    collector
        .in_memory_refs_newest_first()
        .iter()
        .all(|m| memtable_matches_table(&m.schema, table_schema))
}

/// Primary-key keys handed to [`LsmPointLookupPlanner::build_source_scan`] so
/// an SSTable arm can probe its PK sidecar instead of scanning the generation.
enum IndexedPkKeys<'a> {
    /// One key, one value per primary-key column.
    Single(&'a [ScalarValue]),
    /// Several values for a single-column primary key.
    ManySingleColumn(&'a [ScalarValue]),
}

impl LsmPointLookupPlanner {
    /// Create a new planner.
    ///
    /// # Arguments
    ///
    /// * `collector` - Data source collector
    /// * `pk_columns` - Primary key column names
    /// * `base_schema` - Schema of the base table
    pub fn new(
        collector: LsmDataSourceCollector,
        pk_columns: Vec<String>,
        base_schema: SchemaRef,
    ) -> Result<Self> {
        let declared_base_schema = Arc::clone(&base_schema);
        let declared_identity_schema = Arc::clone(&base_schema);
        let base_schema = Arc::new(unload_blob_v2_schema(&base_schema));
        let none_target = canonical_output_schema(None, &base_schema, &pk_columns, false)?;
        let in_memory_matches_table = in_memory_matches_table(&collector, &base_schema);
        Ok(Self {
            collector,
            pk_columns,
            base_schema: Arc::clone(&base_schema),
            bloom_filters: std::collections::HashMap::new(),
            session: None,
            store_params: None,
            sstable_cache: None,
            warmer: None,
            none_target,
            task_ctx: SessionContext::new().task_ctx(),
            visibility: MemTableVisibility::Published,
            identity_schema: base_schema,
            in_memory_matches_table,
            declared_base_schema,
            declared_identity_schema,
            prepared_blobs: false,
            prepared_blobs_error: None,
            #[cfg(test)]
            source_scans: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Return blob columns in the writer-prepared layout instead of as
    /// descriptors: an inline payload comes back as bytes and any other as a
    /// reference to where the WAL stored it, so a caller can carry a row's blob
    /// into a new write without a second read of the generation.
    ///
    /// Only a primary-key index can answer such a lookup. One that would need a
    /// scan (the base table, a memtable without the index, a key of another
    /// type) is refused. A memtable created before a schema change is read
    /// under the table's current names.
    pub fn with_prepared_blobs(mut self) -> Result<Self> {
        let prepared_base = Arc::new(logical_to_prepared_blob_schema(&self.declared_base_schema)?);
        let prepared_identity =
            if Arc::ptr_eq(&self.declared_identity_schema, &self.declared_base_schema) {
                Arc::clone(&prepared_base)
            } else {
                Arc::new(logical_to_prepared_blob_schema(
                    &self.declared_identity_schema,
                )?)
            };
        self.none_target = canonical_output_schema(None, &prepared_base, &self.pk_columns, false)?;
        self.base_schema = prepared_base;
        self.identity_schema = prepared_identity;
        self.prepared_blobs = true;
        self.prepared_blobs_error = None;
        Ok(self)
    }

    /// Supply the table's field ids, when `base_schema` was built without them.
    pub fn with_identity_schema(mut self, identity_schema: SchemaRef) -> Self {
        self.declared_identity_schema = Arc::clone(&identity_schema);
        let unloaded = Arc::new(unload_blob_v2_schema(&identity_schema));
        self.in_memory_matches_table = in_memory_matches_table(&self.collector, &unloaded);
        if self.prepared_blobs {
            match logical_to_prepared_blob_schema(&identity_schema) {
                Ok(prepared) => {
                    self.identity_schema = Arc::new(prepared);
                    self.prepared_blobs_error = None;
                }
                Err(error) => {
                    self.prepared_blobs_error = Some(lance_core::error::CloneableError::new(error));
                }
            }
        } else {
            self.identity_schema = unloaded;
        }
        self
    }

    fn check_prepared_blobs_error(&self) -> Result<()> {
        if let Some(error) = &self.prepared_blobs_error {
            return Err(error.clone().into_inner());
        }
        Ok(())
    }

    /// Read the in-memory memtables at `visibility`. See
    /// [`MemTableVisibility::Indexed`] for when a wider bound is sound.
    pub fn with_visibility(mut self, visibility: MemTableVisibility) -> Self {
        self.visibility = visibility;
        self
    }

    /// Set the session used to open SSTables.
    pub fn with_session(mut self, session: Arc<Session>) -> Self {
        self.session = Some(session);
        self
    }

    /// Set the store params used to open SSTables.
    pub fn with_store_params(mut self, store_params: StorageParams) -> Self {
        self.store_params = Some(store_params);
        self
    }

    /// Inject a cache of opened SSTable datasets, making repeated
    /// lookups against the same generation a pure `Arc::clone`. Populate it up
    /// front during scan setup via
    /// [`DatasetMemWalExt::prewarm_mem_wal`](crate::dataset::mem_wal::DatasetMemWalExt::prewarm_mem_wal)
    /// so the first gen-key lookup does not pay the dataset open.
    pub fn with_sstable_cache(mut self, cache: Arc<dyn DatasetCache>) -> Self {
        self.sstable_cache = Some(cache);
        self
    }

    /// Inject the warmer fired on first open of an SSTable.
    pub fn with_warmer(mut self, warmer: Arc<dyn SsTableWarmer>) -> Self {
        self.warmer = Some(warmer);
        self
    }

    /// Add a bloom filter for a generation.
    ///
    /// Bloom filters are optional but improve performance by skipping
    /// generations that definitely don't contain the target key.
    pub fn with_bloom_filter(mut self, generation: u64, bloom_filter: Arc<Sbbf>) -> Self {
        self.bloom_filters.insert(generation, bloom_filter);
        self
    }

    /// Add multiple bloom filters.
    pub fn with_bloom_filters(
        mut self,
        bloom_filters: impl IntoIterator<Item = (u64, Arc<Sbbf>)>,
    ) -> Self {
        self.bloom_filters.extend(bloom_filters);
        self
    }

    /// Create a point lookup plan for the given primary key values.
    ///
    /// # Arguments
    ///
    /// * `pk_values` - Primary key values to look up (one value per pk column)
    /// * `projection` - Columns to include in output (None = all columns)
    ///
    /// # Returns
    ///
    /// An execution plan that returns at most one row - the newest version
    /// of the row with the given primary key.
    #[instrument(name = "lsm_point_lookup", level = "debug", skip_all, fields(pk_column_count = self.pk_columns.len()))]
    pub async fn plan_lookup(
        &self,
        pk_values: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match self.plan_lookup_coalesced(pk_values, projection).await? {
            // Tombstones are dropped AFTER the coalesce, never per-source: the
            // tombstone wins the newest-first coalesce (its source is the newest
            // non-empty arm), so filtering it here yields "not found". Filtering
            // per-source would empty the newest arm and let `CoalesceFirstExec`
            // fall through to an older arm — resurrecting the deleted row. Then
            // the carried `_tombstone` column is projected away.
            Some(coalesced) => {
                let canonical = canonical_output_schema(
                    projection,
                    &self.base_schema,
                    &self.pk_columns,
                    false,
                )?;
                filter_tombstones_after_coalesce(coalesced, &canonical)
            }
            None => self.empty_plan(projection),
        }
    }

    /// Build the coalesced point-lookup plan: each source scanned newest-first,
    /// unioned under `CoalesceFirstExec`, output in the *carry* schema (canonical
    /// output + the `_tombstone` marker). `None` when there are no sources at
    /// all. [`Self::plan_lookup`] drops the tombstone on top of this;
    /// [`Self::lookup_keep_tombstone`] keeps it so partial-update merge can tell
    /// a fresh-deleted key from an absent one.
    async fn plan_lookup_coalesced(
        &self,
        pk_values: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        self.check_prepared_blobs_error()?;
        validate_projection_names(projection, &self.base_schema, &[])?;
        if pk_values.len() != self.pk_columns.len() {
            return Err(lance_core::Error::invalid_input(format!(
                "Expected {} primary key values, got {}",
                self.pk_columns.len(),
                pk_values.len()
            )));
        }

        let pk_hash = compute_pk_hash_from_scalars(pk_values);
        let filter_expr = self.build_pk_filter_expr(pk_values)?;
        let sources = self.collector.collect_uncompacted().await?;

        if sources.is_empty() {
            return Ok(None);
        }

        // Sort by generation DESC (newest first)
        let mut sources: Vec<_> = sources.into_iter().collect();
        sources.sort_by_key(|b| std::cmp::Reverse(b.generation()));

        let source_refs: Vec<&LsmDataSource> = sources.iter().collect();
        let open_cap = if sources.len() <= 1 {
            1
        } else {
            self.source_io_cap(&source_refs)
                .await
                .min(sources.len())
                .max(1)
        };

        type SourceScanFut<'a> =
            futures::future::BoxFuture<'a, Result<(Arc<dyn ExecutionPlan>, bool)>>;
        let filter_expr_ref = &filter_expr;
        // Collect to erase the iterator closure lifetime for higher-ranked `Send` checks.
        let scan_futs: Vec<SourceScanFut<'_>> = sources
            .iter()
            .map(|source| {
                // Type-erased, not merely boxed: the `Send` proof recurses
                // through a boxed future's concrete type but stops at a trait
                // object. An arm resolves a generation's schema before it
                // scans, which nests deeply enough to need that.
                let fut: SourceScanFut<'_> = Box::pin(self.build_source_scan(
                    source,
                    projection,
                    filter_expr_ref,
                    Some(IndexedPkKeys::Single(pk_values)),
                    None,
                    None,
                ));
                fut
            })
            .collect();
        let scans: Vec<Arc<dyn ExecutionPlan>> =
            futures::StreamExt::buffered(futures::stream::iter(scan_futs), open_cap)
                .try_collect::<Vec<_>>()
                .await?
                .into_iter()
                .map(|(scan, _)| scan)
                .collect();

        let source_plans: Vec<Arc<dyn ExecutionPlan>> = sources
            .iter()
            .zip(scans)
            .map(|(source, scan)| {
                let generation = source.generation().as_u64();
                // Each source emits its newest visible match first.
                let limited: Arc<dyn ExecutionPlan> =
                    Arc::new(GlobalLimitExec::new(scan, 0, Some(1)));

                if let Some(bf) = self.bloom_filters.get(&generation) {
                    Arc::new(BloomFilterGuardExec::new(
                        limited,
                        bf.clone(),
                        pk_hash,
                        generation,
                    ))
                } else {
                    limited
                }
            })
            .collect();

        // Always coalesce, even for a single source: besides picking the newest
        // non-empty arm, `CoalesceFirstExec` normalizes child statistics to a
        // schema-sized "unknown", which the downstream tombstone `FilterExec`
        // needs (the in-memory mem_wal execs report empty column statistics, and
        // datafusion's projection statistics would index out of bounds without
        // this normalization).
        Ok(Some(Arc::new(CoalesceFirstExec::new(source_plans))))
    }

    /// Like [`Self::lookup`] but does NOT drop a tombstone: the returned 1-row
    /// batch carries the `_tombstone` marker (`true` ⇒ the key's newest fresh
    /// version is a delete); `None` still means the key is absent from every
    /// source. Partial-update merge uses this to treat a fresh-deleted PK as
    /// absent, so it never resurrects stale, not-yet-compacted base columns.
    /// The other columns of a tombstone carry no meaning and need not be null.
    /// Always plans (no in-memory fast path) — used off the hot read path, on
    /// small partial-update batches.
    pub async fn lookup_keep_tombstone(
        &self,
        pk_values: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<Option<RecordBatch>> {
        let Some(plan) = self.plan_lookup_coalesced(pk_values, projection).await? else {
            return Ok(None);
        };
        let batches: Vec<RecordBatch> = plan
            .execute(0, self.task_ctx.clone())?
            .try_collect()
            .await?;
        for batch in batches {
            if batch.num_rows() > 0 {
                return Ok(Some(batch.slice(0, 1)));
            }
        }
        Ok(None)
    }

    /// Tombstone-preserving [`Self::lookup_many`] for single- or multi-column
    /// keys: returns each found key's newest version in the carry schema
    /// (canonical output + `_tombstone`); keys absent from every source are
    /// omitted. Several keys that [`Self::lookup_many`] would batch are resolved
    /// the same way, with the memtables probed and each on-disk source scanned
    /// once; any other call resolves each key with [`Self::lookup_keep_tombstone`].
    pub async fn lookup_many_keep_tombstone(
        &self,
        keys: &[Vec<ScalarValue>],
        projection: Option<&[String]>,
    ) -> Result<RecordBatch> {
        self.check_prepared_blobs_error()?;
        validate_projection_names(projection, &self.base_schema, &[])?;
        let canonical =
            canonical_output_schema(projection, &self.base_schema, &self.pk_columns, false)?;
        let target = carry_schema(&canonical, &self.pk_columns);
        let single_column: Option<Vec<ScalarValue>> = keys
            .iter()
            .map(|key| match key.as_slice() {
                [value] => Some(value.clone()),
                _ => None,
            })
            .collect();
        if let Some(single_column) = single_column
            && self.batchable(&single_column, &canonical)
        {
            let distinct = distinct_keys(&single_column);
            let refs = self.collector.in_memory_refs_with_limits_newest_first();
            if let Some((hits, pending)) = self.probe_in_memory(&refs, &distinct, true)? {
                // Memtable rows keep a deleted key's nulls, so they are gathered
                // at the carry schema's nullability.
                let widened = relax_non_pk_nullability(&canonical, &self.pk_columns);
                let mut out = Vec::with_capacity(hits.len() + 1);
                for ((ri, batch_idx), rows) in hits {
                    let store = &refs[ri].0.batch_store;
                    let gathered =
                        gather_rows(store, batch_idx, &rows, &widened, self.prepared_blobs)?;
                    let tombstones = rows
                        .iter()
                        .map(|&row| is_tombstone_at(store, batch_idx, row as usize))
                        .collect::<Result<Vec<_>>>()?;
                    let mut columns = gathered.columns().to_vec();
                    columns.push(Arc::new(BooleanArray::from(tombstones)));
                    out.push(RecordBatch::try_new(target.clone(), columns)?);
                }
                if !pending.is_empty() && self.collector.has_on_disk_sources() {
                    out.extend(self.lookup_many_on_disk(pending, projection).await?);
                }
                return Ok(arrow_select::concat::concat_batches(&target, &out)?);
            }
        }
        let mut out: Vec<RecordBatch> = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(b) = self.lookup_keep_tombstone(key, projection).await? {
                out.push(b);
            }
        }
        match out.len() {
            0 => Ok(RecordBatch::new_empty(target)),
            1 => Ok(out.pop().unwrap()),
            _ => Ok(arrow_select::concat::concat_batches(&target, &out)?),
        }
    }

    /// Resolve a single-row point lookup, returning the newest matching row (a
    /// 1-row batch with the canonical output schema) or `None`.
    ///
    /// For a single-column primary key this probes the in-memory memtables'
    /// BTree index directly — no DataFusion plan — newest generation first, and
    /// returns on the first hit. Only when the lookup must consult an on-disk
    /// source (an SSTable or the base table), a memtable lacks a
    /// BTree on the key, the key is multi-column, or the projection requests
    /// system columns does it fall back to [`Self::plan_lookup`]. The result is
    /// identical to executing `plan_lookup` and taking the first row; the fast
    /// path just skips the per-lookup plan/stream construction that dominates
    /// point-lookup latency.
    #[instrument(name = "lsm_lookup", level = "debug", skip_all)]
    pub async fn lookup(
        &self,
        pk_values: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<Option<RecordBatch>> {
        self.check_prepared_blobs_error()?;
        // Fast path: exactly one key value (which must match the single PK
        // column), the key's scalar type exactly matches the PK column's Arrow
        // type, and no system columns in the output. The length check is first
        // so `pk_values[0]` is only indexed once it is known to exist (an empty
        // slice falls through to the plan path, which returns a clean
        // `invalid_input` error rather than panicking). The exact-type
        // requirement avoids the `OrderableScalarValue` panic on comparing
        // mismatched variants — the plan path coerces, so a coercible-but-
        // different literal (e.g. `Int64` for an `Int32` PK) falls back.
        let fast_eligible = self.in_memory_matches_table
            && pk_values.len() == 1
            && self.pk_columns.len() == 1
            && self
                .base_schema
                .field_with_name(&self.pk_columns[0])
                .ok()
                .map(|f| f.data_type() == &pk_values[0].data_type())
                .unwrap_or(false);
        if fast_eligible {
            // Borrow the cached schema for the common `None` case (no `Arc`
            // clone — the clone would contend on a shared refcount under
            // concurrency); only an explicit projection builds a fresh schema.
            let projected;
            let target: &SchemaRef = match projection {
                None => &self.none_target,
                Some(_) => {
                    validate_projection_names(projection, &self.base_schema, &[])?;
                    projected = canonical_output_schema(
                        projection,
                        &self.base_schema,
                        &self.pk_columns,
                        false,
                    )?;
                    &projected
                }
            };
            if !target.fields().iter().any(|f| is_system_column(f.name())) {
                // Probe in-memory memtables newest-first *by reference* (no
                // source `Arc` clones / allocation in the single-memtable case),
                // so concurrent readers don't contend on source refcounts.
                let outcome = self.collector.find_in_memory_with_limit_newest_first(
                    |m, limit| -> Result<Option<FastOutcome>> {
                        match probe_memtable(
                            &m.batch_store,
                            &m.index_store,
                            &pk_values[0],
                            target,
                            m.index_store.prefix_count(self.visibility).min(limit),
                            self.prepared_blobs,
                        )? {
                            Probe::Hit(batch) => Ok(Some(FastOutcome::Hit(batch))),
                            Probe::Deleted => Ok(Some(FastOutcome::Deleted)),
                            Probe::Miss => Ok(None),
                            Probe::NoIndex => Ok(Some(FastOutcome::NeedsFallback)),
                        }
                    },
                )?;
                match outcome {
                    Some(FastOutcome::Hit(batch)) => return Ok(Some(batch)),
                    // Newest version is a tombstone → deleted; do not consult
                    // older (on-disk) sources.
                    Some(FastOutcome::Deleted) => return Ok(None),
                    Some(FastOutcome::NeedsFallback) => { /* fall through to plan */ }
                    None => {
                        // Every in-memory memtable missed. If there is no
                        // on-disk source, the key does not exist; otherwise the
                        // plan path consults the base table / SSTables.
                        if !self.collector.has_on_disk_sources() {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        self.lookup_via_plan(pk_values, projection).await
    }

    /// Fallback: build and execute the DataFusion plan, returning its first row.
    async fn lookup_via_plan(
        &self,
        pk_values: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<Option<RecordBatch>> {
        let plan = self.plan_lookup(pk_values, projection).await?;
        let batches: Vec<RecordBatch> = plan
            .execute(0, self.task_ctx.clone())?
            .try_collect()
            .await?;
        for batch in batches {
            if batch.num_rows() > 0 {
                return Ok(Some(batch.slice(0, 1)));
            }
        }
        Ok(None)
    }

    /// Resolve many single-column keys in one pass, returning the found rows
    /// (newest visible per key) as a single `RecordBatch` in the canonical
    /// output schema. Missing keys are omitted; row order is not guaranteed to
    /// match the input (a set result, like the scan path). Amortizes per-call
    /// overhead and gathers rows columnar (one vectorized `take` per source
    /// batch). Equivalent to N× [`Self::lookup`], minus the per-key plan/stream.
    #[instrument(name = "lsm_lookup_many", level = "debug", skip_all, fields(n = keys.len()))]
    pub async fn lookup_many(
        &self,
        keys: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<RecordBatch> {
        self.check_prepared_blobs_error()?;
        let target = match projection {
            None => self.none_target.clone(),
            Some(_) => {
                validate_projection_names(projection, &self.base_schema, &[])?;
                canonical_output_schema(projection, &self.base_schema, &self.pk_columns, false)?
            }
        };
        if keys.is_empty() {
            return Ok(RecordBatch::new_empty(target));
        }
        // One key: the batch grouping (refs vec + hash map + pending) has
        // nothing to amortize, so it's pure overhead — delegate to the cheaper
        // single-lookup path. Keeps a one-element `lookup_many` (e.g. a routed
        // `pk IN (x)`) as fast as `lookup`.
        if keys.len() == 1 {
            return Ok(self
                .lookup(keys, projection)
                .await?
                .unwrap_or_else(|| RecordBatch::new_empty(target)));
        }

        if !self.batchable(keys, &target) {
            return self
                .lookup_many_via_per_key(keys, projection, &target)
                .await;
        }
        let keys = distinct_keys(keys);
        let refs = self.collector.in_memory_refs_with_limits_newest_first();
        let Some((hits, pending)) = self.probe_in_memory(&refs, &keys, false)? else {
            return self
                .lookup_many_via_per_key(&keys, projection, &target)
                .await;
        };

        let mut out: Vec<RecordBatch> = Vec::with_capacity(hits.len() + 1);
        for ((ri, batch_idx), rows) in hits {
            out.push(gather_rows(
                &refs[ri].0.batch_store,
                batch_idx,
                &rows,
                &target,
                self.prepared_blobs,
            )?);
        }
        // Keys absent from every in-memory memtable may live on disk. A key
        // whose newest version there is a delete is not found.
        if !pending.is_empty() && self.collector.has_on_disk_sources() {
            for batch in self.lookup_many_on_disk(pending, projection).await? {
                let tombstones = batch.column(batch.num_columns() - 1).as_boolean();
                let live = filter_record_batch(&batch, &not(tombstones)?)?;
                // Drop `_tombstone`, the carry schema's last column.
                let mut columns = live.columns().to_vec();
                columns.pop();
                out.push(RecordBatch::try_new(target.clone(), columns)?);
            }
        }

        match out.len() {
            0 => Ok(RecordBatch::new_empty(target)),
            1 => Ok(out.pop().unwrap()),
            _ => Ok(arrow_select::concat::concat_batches(&target, &out)?),
        }
    }

    /// Whether [`Self::lookup_many`] can resolve `keys` together: several keys
    /// on a single-column primary key, each exactly the key column's type (the
    /// per-key path coerces other types, the batched one compares values as
    /// given), every in-memory memtable on the table's schema, and no system
    /// columns in `target`.
    fn batchable(&self, keys: &[ScalarValue], target: &SchemaRef) -> bool {
        let pk_type = match self.pk_columns.as_slice() {
            [pk] => self
                .base_schema
                .field_with_name(pk)
                .ok()
                .map(|f| f.data_type()),
            _ => None,
        };
        self.in_memory_matches_table
            && keys.len() > 1
            && !target.fields().iter().any(|f| is_system_column(f.name()))
            && pk_type.is_some_and(|t| keys.iter().all(|k| &k.data_type() == t))
    }

    /// Probe the in-memory memtables (`refs`, newest first) for each key's
    /// newest visible row. Returns those rows and the keys no memtable holds.
    /// A key whose newest version is a delete is resolved without a row unless
    /// `keep_tombstones`. `None` when a memtable has no primary-key index.
    fn probe_in_memory(
        &self,
        refs: &[(&InMemoryMemTableRef, usize)],
        keys: &[ScalarValue],
        keep_tombstones: bool,
    ) -> Result<Option<(RowsByBatch, Vec<ScalarValue>)>> {
        let mut hits = RowsByBatch::new();
        let mut pending: Vec<ScalarValue> = Vec::new();
        'keys: for key in keys {
            for (ri, (m, limit)) in refs.iter().copied().enumerate() {
                let readable_count = m.index_store.prefix_count(self.visibility).min(limit);
                let key = std::slice::from_ref(key);
                match probe_position(&m.batch_store, &m.index_store, key, readable_count)? {
                    ProbePos::Found { batch_idx, row } => {
                        if keep_tombstones || !is_tombstone_at(&m.batch_store, batch_idx, row)? {
                            hits.entry((ri, batch_idx)).or_default().push(row as u32);
                        }
                        continue 'keys;
                    }
                    ProbePos::Miss => continue,
                    ProbePos::NoIndex => return Ok(None),
                }
            }
            pending.push(key.clone());
        }
        Ok(Some((hits, pending)))
    }

    /// Strictest `io_parallelism` across all backing stores referenced by
    /// `sources`, failing closed to `1` on any URI or store-resolution error.
    async fn source_io_cap(&self, sources: &[&LsmDataSource]) -> usize {
        let mut cap: Option<usize> = None;
        let mut sstable_paths = Vec::new();
        for source in sources {
            match source {
                LsmDataSource::BaseTable { dataset } => {
                    let base_cap = dataset.table_state.storage.io_parallelism().max(1);
                    cap = Some(cap.map_or(base_cap, |cur| cur.min(base_cap)));
                }
                LsmDataSource::SsTable { path, .. } => {
                    sstable_paths.push(path.as_str());
                }
                LsmDataSource::ActiveMemTable { .. } => {}
            }
        }
        if !sstable_paths.is_empty() {
            match sstable_io_parallelism_cap(
                &sstable_paths,
                self.session.as_ref(),
                self.store_params.as_ref(),
            )
            .await
            {
                Ok(sstable_cap) => {
                    let sstable_cap = sstable_cap.max(1);
                    cap = Some(cap.map_or(sstable_cap, |cur| cur.min(sstable_cap)));
                }
                Err(_) => return 1,
            }
        }
        cap.unwrap_or(1)
    }

    /// Resolve single-column `keys` from the on-disk sources, newest generation
    /// first, in the carry schema.
    ///
    /// Within each [`ON_DISK_LOOKUP_CHUNK_KEYS`] chunk, un-scanned sources are
    /// partitioned into pairwise-disjoint causal wavefronts via
    /// [`select_disjoint_wave`], stopping each wave at the first overlapping
    /// source, at an un-bloomed source (after any non-empty wave), or once
    /// every pending key is covered. Consequently each source is scanned at
    /// most once, overlapping older sources never read a key a newer source may
    /// resolve (preserving serial error semantics and avoiding superseded value
    /// retention), and each arm buffers its own matched batches until it
    /// finishes, after which wave results are yielded in wave order via
    /// `.buffered(wave_concurrency)`.
    async fn lookup_many_on_disk(
        &self,
        keys: Vec<ScalarValue>,
        projection: Option<&[String]>,
    ) -> Result<Vec<RecordBatch>> {
        use datafusion::prelude::{ident, lit};

        let pk = &self.pk_columns[0];
        let mut sources: Vec<LsmDataSource> = self
            .collector
            .collect_uncompacted()
            .await?
            .into_iter()
            .filter(|s| {
                matches!(
                    s,
                    LsmDataSource::BaseTable { .. } | LsmDataSource::SsTable { .. }
                )
            })
            .collect();
        sources.sort_by_key(|s| std::cmp::Reverse(s.generation()));

        let blooms: Vec<Option<&Arc<Sbbf>>> = sources
            .iter()
            .map(|s| self.bloom_filters.get(&s.generation().as_u64()))
            .collect();

        let mut out = Vec::new();
        for chunk in keys.chunks(ON_DISK_LOOKUP_CHUNK_KEYS) {
            let mut pending: HashMap<ScalarValue, u64> = chunk
                .iter()
                .map(|k| {
                    let hash = compute_pk_hash_from_scalars(std::slice::from_ref(k));
                    (k.clone(), hash)
                })
                .collect();
            let mut cursor = 0usize;

            while !pending.is_empty() && cursor < sources.len() {
                let (wave, next_cursor) = select_disjoint_wave(&pending, cursor, &blooms);
                cursor = next_cursor;
                if wave.is_empty() {
                    break;
                }

                // Skip extra store-registry lookups for singleton waves; the
                // SSTable executor already clamps to its opened store limit.
                let (wave_concurrency, per_source_frag_concurrency, per_source_io_buffer_size) =
                    if wave.len() == 1 {
                        (1, None, None)
                    } else {
                        let wave_sources: Vec<&LsmDataSource> =
                            wave.iter().map(|(idx, _)| &sources[*idx]).collect();
                        let io_cap = self.source_io_cap(&wave_sources).await;
                        let wave_concurrency = io_cap.min(wave.len()).max(1);
                        let per_source_frag = (io_cap / wave_concurrency).max(1);
                        let per_source_io_buffer =
                            (lance_io::scheduler::SchedulerConfig::default_io_buffer_bytes()
                                / wave_concurrency as u64)
                                .max(1);
                        (
                            wave_concurrency,
                            Some(per_source_frag),
                            Some(per_source_io_buffer),
                        )
                    };

                // Build and execute arms in a single `.buffered(wave_concurrency)`
                // stream so an earlier arm's manifest or payload error is returned
                // immediately without waiting for older arms' manifest reads.
                // Budgeted arms execute concurrently up to `wave_concurrency`;
                // any unbudgeted `dataset.scan()` fallback in a multi-arm wave
                // returns `DeferredFallback` so the consumer drops all later
                // speculative arms before running it exclusively.
                enum WaveArmOutcome {
                    Executed(WaveArmOutput),
                    DeferredFallback {
                        src_idx: usize,
                        scan: Arc<dyn ExecutionPlan>,
                        candidate_keys: Vec<ScalarValue>,
                    },
                }

                let last_arm_pos = wave.len().saturating_sub(1);
                let wave_futs =
                    wave.into_iter()
                        .enumerate()
                        .map(|(arm_pos, (src_idx, candidate_keys))| {
                            let source = &sources[src_idx];
                            let defer_tail = arm_pos == last_arm_pos;
                            async move {
                                let candidates: Vec<Expr> =
                                    candidate_keys.iter().cloned().map(lit).collect();
                                let filter = ident(pk.as_str()).in_list(candidates, false);
                                let (scan, budgeted) = self
                                    .build_source_scan(
                                        source,
                                        projection,
                                        &filter,
                                        Some(IndexedPkKeys::ManySingleColumn(&candidate_keys)),
                                        per_source_frag_concurrency,
                                        per_source_io_buffer_size,
                                    )
                                    .await?;
                                if !budgeted && wave_concurrency > 1 {
                                    return Ok::<_, lance_core::Error>(
                                        WaveArmOutcome::DeferredFallback {
                                            src_idx,
                                            scan,
                                            candidate_keys,
                                        },
                                    );
                                }
                                let output = execute_wave_arm(
                                    scan,
                                    candidate_keys,
                                    pk,
                                    defer_tail,
                                    &self.task_ctx,
                                )
                                .await?;
                                Ok::<_, lance_core::Error>(WaveArmOutcome::Executed(output))
                            }
                        });

                // Candidate sets in a wave are pairwise disjoint, so every kept
                // row is definitive; deliver completed arms in source order via
                // `buffered(wave_concurrency)`. Any un-drained stream tail is
                // polled only if global `pending` keys remain after this arm.
                let mut wave_stream = futures::StreamExt::buffered(
                    futures::stream::iter(wave_futs),
                    wave_concurrency,
                );
                while let Some(outcome) = wave_stream.try_next().await? {
                    match outcome {
                        WaveArmOutcome::Executed(output) => {
                            reconcile_wave_arm(output, pk, &mut pending, &mut out).await?;
                        }
                        WaveArmOutcome::DeferredFallback {
                            src_idx,
                            scan,
                            candidate_keys,
                        } => {
                            // Cancel any speculative later arms before running the
                            // unbudgeted scan exclusively, then re-enter the outer
                            // loop at `src_idx + 1` so cancelled arms are retried.
                            drop(wave_stream);
                            let output =
                                execute_wave_arm(scan, candidate_keys, pk, true, &self.task_ctx)
                                    .await?;
                            reconcile_wave_arm(output, pk, &mut pending, &mut out).await?;
                            cursor = src_idx + 1;
                            break;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Correctness fallback for [`Self::lookup_many`]: resolve each key with
    /// [`Self::lookup`] and concatenate.
    async fn lookup_many_via_per_key(
        &self,
        keys: &[ScalarValue],
        projection: Option<&[String]>,
        target: &SchemaRef,
    ) -> Result<RecordBatch> {
        let mut out: Vec<RecordBatch> = Vec::new();
        for key in keys {
            if let Some(b) = self.lookup(std::slice::from_ref(key), projection).await? {
                out.push(b);
            }
        }
        match out.len() {
            0 => Ok(RecordBatch::new_empty(target.clone())),
            1 => Ok(out.pop().unwrap()),
            _ => Ok(arrow_select::concat::concat_batches(target, &out)?),
        }
    }

    /// Build a composable one-shot `ExecutionPlan` that yields the point-lookup
    /// result for `keys`, so the LSM scanner can place limit / projection / etc.
    /// on top and use the fast path inside general query execution. A single
    /// key uses [`Self::lookup`]; multiple keys use [`Self::lookup_many`].
    pub async fn plan_point_lookup(
        &self,
        keys: &[ScalarValue],
        projection: Option<&[String]>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let batch = if keys.len() == 1 {
            match self.lookup(keys, projection).await? {
                Some(b) => b,
                None => RecordBatch::new_empty(canonical_output_schema(
                    projection,
                    &self.base_schema,
                    &self.pk_columns,
                    false,
                )?),
            }
        } else {
            self.lookup_many(keys, projection).await?
        };
        let schema = batch.schema();
        let stream = futures::stream::once(async move { Ok(batch) });
        let adapter = RecordBatchStreamAdapter::new(schema, stream);
        Ok(Arc::new(OneShotExec::new(Box::pin(adapter))))
    }

    /// Build the filter expression for primary key equality.
    fn build_pk_filter_expr(&self, pk_values: &[ScalarValue]) -> Result<Expr> {
        use datafusion::prelude::{ident, lit};

        let mut expr: Option<Expr> = None;

        for (col_name, value) in self.pk_columns.iter().zip(pk_values.iter()) {
            // `ident` keeps the name as it is: `col` would lowercase it.
            let eq_expr = ident(col_name.as_str()).eq(lit(value.clone()));

            expr = Some(match expr {
                Some(e) => e.and(eq_expr),
                None => eq_expr,
            });
        }

        expr.ok_or_else(|| lance_core::Error::invalid_input("No primary key columns specified"))
    }

    /// Build scan plan for a single data source.
    ///
    /// Output is projected to the canonical schema so user-requested system
    /// columns appear at the requested position — NULL where the source
    /// doesn't produce them or where per-source values aren't meaningful.
    /// Returns `(plan, budgeted)` where `budgeted` is `true` when the scan
    /// enforces `sstable_frag_concurrency` / `sstable_io_buffer_size` via
    /// [`SsTablePointLookupExec`].
    async fn build_source_scan(
        &self,
        source: &LsmDataSource,
        projection: Option<&[String]>,
        filter: &Expr,
        indexed_keys: Option<IndexedPkKeys<'_>>,
        sstable_frag_concurrency: Option<usize>,
        sstable_io_buffer_size: Option<u64>,
    ) -> Result<(Arc<dyn ExecutionPlan>, bool)> {
        #[cfg(test)]
        self.source_scans
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cols = build_scanner_projection(projection, &self.base_schema, &self.pk_columns);
        let target =
            canonical_output_schema(projection, &self.base_schema, &self.pk_columns, false)?;
        let want_row_id = wants_row_id(projection);
        let want_row_addr = wants_row_address(projection);
        let mut budgeted = false;
        let scan: Arc<dyn ExecutionPlan> = match source {
            LsmDataSource::BaseTable { .. } if self.prepared_blobs => {
                // SQL `=` never matches NULL, so short-circuit NULL keys;
                // otherwise defer the base-table refusal to execution so a
                // single-key coalesced lookup that hits an active memtable or
                // SSTable succeeds without polling the base arm.
                if let Some(IndexedPkKeys::Single(values)) = indexed_keys
                    && values.iter().any(|value| value.is_null())
                {
                    Arc::new(EmptyExec::new(target.clone()))
                } else {
                    Arc::new(PreparedLookupLeafExec::err(
                        target.clone(),
                        "the base table",
                    ))
                }
            }
            LsmDataSource::ActiveMemTable {
                batch_store,
                index_store,
                schema,
                shard_id,
                generation,
                ..
            } if self.prepared_blobs => {
                // The memtable scan converts blobs to descriptors, which drops
                // an inline payload, so the row is gathered as it is stored.
                // Refusals defer to execution so a hit in a newer generation
                // succeeds without polling an older unindexed or differently
                // typed memtable.
                match indexed_keys {
                    Some(IndexedPkKeys::Single(pk_values)) => {
                        let limit = self
                            .collector
                            .memtable_batch_limit(shard_id, generation.as_u64())
                            .unwrap_or(0);
                        let readable_count = index_store.prefix_count(self.visibility).min(limit);
                        // SQL `=` never matches NULL, even for an untyped NULL
                        // literal, and a memtable with no visible rows cannot
                        // match any key (even before a PK index is attached).
                        if pk_values.iter().any(|value| value.is_null())
                            || !memtable_has_visible_rows(batch_store, readable_count)?
                        {
                            Arc::new(EmptyExec::new(target.clone()))
                        } else if !index_store.has_pk_index() {
                            Arc::new(PreparedLookupLeafExec::err(
                                target.clone(),
                                "a memtable without one",
                            ))
                        } else {
                            // A memtable created before a schema change keeps the names and
                            // columns it had then. The index finds the row either way, and
                            // the row is brought to the table's schema as a flushed
                            // generation of that age is.
                            let cols = cols_with_tombstone(
                                &cols,
                                schema.column_with_name(TOMBSTONE).is_some(),
                            );
                            let generation = GenerationRead::for_prepared_memtable(
                                schema,
                                &self.identity_schema,
                                &self.pk_columns,
                                cols,
                            )?;
                            // The index compares a key with the ones it holds as given.
                            let stored_keys = generation.stored_pk_columns()?;
                            let typed_as_stored = stored_keys.len() == pk_values.len()
                                && stored_keys.iter().zip(pk_values).all(|(column, value)| {
                                    schema
                                        .field_with_name(column)
                                        .is_ok_and(|field| field.data_type() == &value.data_type())
                                });
                            if !typed_as_stored {
                                Arc::new(PreparedLookupLeafExec::err(
                                    target.clone(),
                                    "a memtable holding the key as another type",
                                ))
                            } else {
                                let stored = generation.stored_columns()?;
                                let row = match probe_position(
                                    batch_store,
                                    index_store,
                                    pk_values,
                                    readable_count,
                                )? {
                                    ProbePos::Found { batch_idx, row } => {
                                        let held = batch_store.get(batch_idx).ok_or_else(|| {
                                            lance_core::Error::internal(
                                                "point-lookup: gather batch missing",
                                            )
                                        })?;
                                        let columns = stored
                                            .fields()
                                            .iter()
                                            .map(|field| {
                                                held.data.schema_ref().index_of(field.name())
                                            })
                                            .collect::<std::result::Result<Vec<_>, _>>()?;
                                        held.data.project(&columns)?.slice(row, 1)
                                    }
                                    _ => RecordBatch::new_empty(stored),
                                };
                                generation
                                    .reconcile(Arc::new(PreparedLookupLeafExec::from_batch(row)))?
                            }
                        }
                    }
                    _ => Arc::new(PreparedLookupLeafExec::err(
                        target.clone(),
                        "a memtable scan",
                    )),
                }
            }
            LsmDataSource::BaseTable { dataset } => {
                let mut scanner = dataset.scan();
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(&dataset.schema().project(&cols)?)?;
                // Only the base produces row IDs callers can use against the
                // dataset (e.g. `take_rows`); non-base arms NULL via canonical.
                if want_row_id {
                    scanner.with_row_id();
                }
                if want_row_addr {
                    scanner.with_row_address();
                }
                scanner.filter_expr(filter.clone());
                // Box at the call site: `create_plan`'s inlined async layout exceeds
                // rustc's depth limit up this point-lookup chain, and boxing inside
                // `create_plan` instead triggers a `Box<Future>: Send` solver overflow
                // (E0275 downstream). Same for the other arms below.
                let scan = Box::pin(scanner.create_plan()).await?;
                // The source schema narrows a struct in declaration order, the
                // canonical one in selection order; cast the children by name.
                project_to_canonical(scan, &target)?
            }
            LsmDataSource::SsTable { path, .. } => {
                if self.prepared_blobs
                    && let Some(IndexedPkKeys::Single(values)) = indexed_keys
                    && values.iter().any(|value| value.is_null())
                {
                    Arc::new(EmptyExec::new(target.clone()))
                } else {
                    let dataset = open_sstable(
                        path,
                        self.session.as_ref(),
                        self.store_params.as_ref(),
                        self.sstable_cache.as_ref(),
                        self.warmer.as_ref(),
                    )
                    .await?;
                    // A flushed generation holds the names the table had when it was
                    // frozen, so the projection, the key filter and the output all
                    // go through the same resolution the scanner uses.
                    let cols =
                        cols_with_tombstone(&cols, dataset.schema().field(TOMBSTONE).is_some());
                    let generation = match self.prepared_blobs {
                        true => GenerationRead::with_prepared_blobs(
                            dataset.schema(),
                            &self.identity_schema,
                            &self.pk_columns,
                            cols,
                        )?,
                        false => GenerationRead::new(
                            dataset.schema(),
                            &self.identity_schema,
                            &self.pk_columns,
                            cols,
                        ),
                    };
                    // Every generation stores every primary key column — a key
                    // cannot be added or dropped — so the key filter always moves.
                    let stored_filter = generation.to_stored(filter).ok_or_else(|| {
                        lance_core::Error::internal(format!(
                            "point lookup: `{filter}` names a column generation {} does not store",
                            source.generation()
                        ))
                    })?;
                    let stored_projection =
                        dataset.schema().project(&generation.stored_projection())?;
                    // The index compares typed keys directly. Keep DataFusion's
                    // coercion semantics for literals of a different type, and the
                    // batched IN path's one scan per source.
                    let pk_columns = generation.stored_pk_columns()?;
                    let scan: Option<Arc<dyn ExecutionPlan>> = match indexed_keys {
                        Some(IndexedPkKeys::Single(values))
                            if pk_columns.iter().zip(values).all(|(column, value)| {
                                dataset
                                    .schema()
                                    .field(column)
                                    .is_some_and(|field| field.data_type() == value.data_type())
                            }) =>
                        {
                            let exec = SsTablePointLookupExec::try_new(
                                dataset,
                                values,
                                stored_projection,
                            )?;
                            Some(match self.prepared_blobs {
                                true => Arc::new(exec.with_prepared_blobs()?),
                                false => Arc::new(exec),
                            })
                        }
                        Some(IndexedPkKeys::ManySingleColumn(keys))
                            if matches!(
                                pk_columns.as_slice(),
                                [column] if dataset
                                    .schema()
                                    .field(column)
                                    .is_some_and(|field| !keys.is_empty() && keys.iter().all(|k| {
                                        k.data_type() == field.data_type()
                                    }))
                            ) =>
                        {
                            let mut exec = SsTablePointLookupExec::try_new_many(
                                dataset,
                                keys,
                                stored_projection,
                            )?;
                            if let Some(cap) = sstable_frag_concurrency {
                                exec = exec.with_io_parallelism_cap(cap);
                            }
                            if let Some(bytes) = sstable_io_buffer_size {
                                exec = exec.with_io_buffer_size(bytes);
                            }
                            if self.prepared_blobs {
                                exec = exec.with_prepared_blobs()?;
                            }
                            // Rewriting inline blobs opens the SSTable's own
                            // read handle without the per-source fragment
                            // concurrency cap, so run it exclusively instead of
                            // concurrently with other wave arms.
                            budgeted = !exec.has_prepared_blob_rewrite();
                            Some(Arc::new(exec))
                        }
                        _ if self.prepared_blobs => None,
                        _ => {
                            let mut scanner = dataset.scan();
                            scanner.project_with_schema(&stored_projection)?;
                            scanner.filter_expr(stored_filter);
                            Some(Box::pin(scanner.create_plan()).await?)
                        }
                    };
                    // `_tombstone` is carried through so the post-coalesce filter
                    // can drop a deleted key; a generation written before deletes
                    // existed lacks it and `project_to_carry` synthesizes `false`.
                    match scan {
                        Some(scan) => generation.reconcile(scan)?,
                        None => Arc::new(PreparedLookupLeafExec::err(
                            target.clone(),
                            "a generation scan",
                        )),
                    }
                }
            }
            LsmDataSource::ActiveMemTable {
                batch_store,
                index_store,
                schema,
                shard_id,
                generation,
                ..
            } => {
                use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;

                let limit = self
                    .collector
                    .memtable_batch_limit(shard_id, generation.as_u64())
                    .unwrap_or(0);
                let readable_count = index_store.prefix_count(self.visibility).min(limit);
                let mut scanner = MemTableScanner::new_at_readable_count(
                    batch_store.clone(),
                    index_store.clone(),
                    schema.clone(),
                    readable_count,
                );
                // Carry `_tombstone` through so the post-coalesce filter can drop
                // a deleted key; it survives the sort below.
                let cols = cols_with_tombstone(&cols, schema.column_with_name(TOMBSTONE).is_some());
                // A memtable created before a schema change still uses the old
                // column names, so read it like a flushed generation of that age.
                let generation =
                    (!memtable_matches_table(schema, &self.identity_schema)).then(|| {
                        GenerationRead::for_memtable(
                            schema,
                            &self.identity_schema,
                            &self.pk_columns,
                            cols.clone(),
                        )
                    });
                match &generation {
                    None => {
                        scanner.project(&cols.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
                        scanner.filter_expr(filter.clone());
                    }
                    Some(generation) => {
                        let stored_filter = generation.to_stored(filter).ok_or_else(|| {
                            lance_core::Error::internal(format!(
                                "point lookup: `{filter}` names a column memtable {} does not store",
                                source.generation()
                            ))
                        })?;
                        scanner.project(&generation.stored_projection())?;
                        scanner.filter_expr(stored_filter);
                    }
                }
                // Expose `_rowid` (the BatchStore row offset, monotonic with
                // insert order) so we can pick the most recently inserted
                // duplicate below. Without this, a `FilterExec → LIMIT 1`
                // over insert-ordered scan would return the *oldest* of
                // multiple rows sharing the target primary key.
                scanner.with_row_id();
                let raw = Box::pin(scanner.create_plan()).await?;
                // `_rowid` is not a table column; it passes through unchanged.
                let raw = match &generation {
                    None => raw,
                    Some(generation) => generation.reconcile(raw)?,
                };
                // The filter already restricts to the exact PK value, so the
                // scan yields that key's insert history. Within the active
                // memtable larger `_rowid` = newer insert, so sorting `_rowid`
                // DESC and keeping the first row picks the newest version — one
                // row per (value-exact) PK.
                let rowid_idx = raw.schema().index_of(lance_core::ROW_ID)?;
                let ordering = LexOrdering::new(vec![PhysicalSortExpr {
                    expr: Arc::new(Column::new(lance_core::ROW_ID, rowid_idx)),
                    options: SortOptions {
                        descending: true,
                        nulls_first: false,
                    },
                }])
                .ok_or_else(|| {
                    lance_core::Error::internal("point-lookup: failed to build _rowid ordering")
                })?;
                let newest: Arc<dyn ExecutionPlan> =
                    Arc::new(SortExec::new(ordering, raw).with_fetch(Some(1)));
                // Per-source `_rowid` would collide with the base table's;
                // NULL it before canonicalization (the value is internal to
                // this arm). project_to_canonical drops it entirely when
                // the user didn't request `_rowid` in the projection.
                null_columns(newest, &[lance_core::ROW_ID])?
            }
        };
        // Output carries `_tombstone` (canonical + the marker) so it survives
        // the union/coalesce to the post-coalesce filter; base / legacy sources
        // that lack the column get a synthesized `false`.
        let plan = project_to_carry(scan, &target, &self.pk_columns)?;
        // Lookups read partition 0 and take a key's first row as its newest.
        let partitions = plan.output_partitioning().partition_count();
        if partitions != 1 {
            return Err(lance_core::Error::internal(format!(
                "point-lookup: source scan has {partitions} partitions, expected 1"
            )));
        }
        Ok((plan, budgeted))
    }

    /// Create an empty execution plan with the canonical output schema.
    fn empty_plan(&self, projection: Option<&[String]>) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::physical_plan::empty::EmptyExec;

        let schema =
            canonical_output_schema(projection, &self.base_schema, &self.pk_columns, false)?;
        Ok(Arc::new(EmptyExec::new(schema)))
    }
}

/// Re-executable leaf plan for prepared-blob point lookup arms: either yields
/// a cloned single-row (or empty) batch or emits a deferred refusal error when
/// polled, so `plan_lookup` plans can be executed repeatedly and newer-arm hits
/// short-circuit older unindexed or base arms.
#[derive(Debug)]
enum PreparedLookupLeaf {
    Batch(RecordBatch),
    Error { source: &'static str },
}

#[derive(Debug)]
struct PreparedLookupLeafExec {
    leaf: PreparedLookupLeaf,
    properties: Arc<PlanProperties>,
}

impl PreparedLookupLeafExec {
    fn from_batch(batch: RecordBatch) -> Self {
        let schema = batch.schema();
        Self {
            leaf: PreparedLookupLeaf::Batch(batch),
            properties: Self::plan_properties(schema),
        }
    }

    fn err(schema: SchemaRef, source: &'static str) -> Self {
        Self {
            leaf: PreparedLookupLeaf::Error { source },
            properties: Self::plan_properties(schema),
        }
    }

    fn plan_properties(schema: SchemaRef) -> Arc<PlanProperties> {
        Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ))
    }
}

impl DisplayAs for PreparedLookupLeafExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match &self.leaf {
            PreparedLookupLeaf::Batch(_) => write!(f, "PreparedLookupLeafExec: batch"),
            PreparedLookupLeaf::Error { source } => {
                write!(f, "PreparedLookupLeafExec: error({source})")
            }
        }
    }
}

impl ExecutionPlan for PreparedLookupLeafExec {
    fn name(&self) -> &str {
        "PreparedLookupLeafExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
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
        if !children.is_empty() {
            return Err(DataFusionError::Internal(
                "PreparedLookupLeafExec requires no children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "PreparedLookupLeafExec expected partition 0, got {partition}"
            )));
        }
        let schema = self.schema();
        match &self.leaf {
            PreparedLookupLeaf::Batch(batch) => {
                let batch = batch.clone();
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    futures::stream::once(async move { Ok(batch) }),
                )))
            }
            PreparedLookupLeaf::Error { source } => {
                let source = *source;
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    futures::stream::once(async move {
                        Err(DataFusionError::from(prepared_blobs_need_pk_index(source)))
                    }),
                )))
            }
        }
    }
}

fn prepared_blobs_need_pk_index(source: &str) -> lance_core::Error {
    lance_core::Error::not_supported(format!(
        "point lookup: prepared blobs are read through a primary-key index, not {source}"
    ))
}

/// Append `_tombstone` to a scanner projection when the source carries it, so
/// the column survives to the post-coalesce tombstone filter. Sources without
/// it (base table, generations written before deletes existed) are left alone
/// and have `false` synthesized by [`project_to_carry`].
fn cols_with_tombstone(cols: &[String], present: bool) -> Vec<String> {
    if !present {
        return cols.to_vec();
    }
    let mut out = cols.to_vec();
    if !out.iter().any(|c| c == TOMBSTONE) {
        out.push(TOMBSTONE.to_string());
    }
    out
}

/// Carry schema = canonical output widened to the storage schema's
/// nullability, plus a trailing non-nullable `_tombstone` Boolean.
///
/// Widened because tombstone rows — null in every non-PK column — are still in
/// flight; [`filter_tombstones_after_coalesce`] drops them past
/// `CoalesceFirstExec`, and only then does the plan narrow back to the logical
/// schema. `_tombstone` stays non-nullable so the base arm's synthesized
/// `Literal(false)` matches the WAL arms' real column under
/// `CoalesceFirstExec`'s exact-schema check.
fn carry_schema(canonical: &SchemaRef, pk_columns: &[String]) -> SchemaRef {
    let widened = relax_non_pk_nullability(canonical, pk_columns);
    let mut fields: Vec<Arc<Field>> = widened.fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new(TOMBSTONE, DataType::Boolean, false)));
    Arc::new(Schema::new(fields))
}

/// Project a source scan to the carry schema: existing columns are forwarded, a
/// missing `_tombstone` becomes `false` (base table / legacy generations carry
/// no tombstones), and missing system / `_distance` columns are NULL-filled
/// (mirroring [`project_to_canonical`]).
fn project_to_carry(
    plan: Arc<dyn ExecutionPlan>,
    canonical: &SchemaRef,
    pk_columns: &[String],
) -> Result<Arc<dyn ExecutionPlan>> {
    let input = plan.schema();
    let carry = carry_schema(canonical, pk_columns);
    let mut project_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> =
        Vec::with_capacity(carry.fields().len());
    for field in carry.fields() {
        let name = field.name();
        let expr: Arc<dyn PhysicalExpr> = match input.column_with_name(name) {
            Some((idx, _)) => Arc::new(Column::new(name, idx)),
            None if name == TOMBSTONE => Arc::new(Literal::new(ScalarValue::Boolean(Some(false)))),
            None if is_system_column(name) => Arc::new(Literal::new(ScalarValue::UInt64(None))),
            None if name == DISTANCE_COLUMN => Arc::new(Literal::new(ScalarValue::Float32(None))),
            None => {
                return Err(lance_core::Error::internal(format!(
                    "Column '{}' missing from point-lookup carry source schema (have: {:?})",
                    name,
                    input
                        .fields()
                        .iter()
                        .map(|f| f.name().clone())
                        .collect::<Vec<_>>()
                )));
            }
        };
        project_exprs.push((expr, name.clone()));
    }
    let projected = Arc::new(ProjectionExec::try_new(project_exprs, plan).map_err(|e| {
        lance_core::Error::internal(format!("Failed to build carry ProjectionExec: {}", e))
    })?);
    // `CoalesceFirstExec` panics unless every arm lands on exactly `carry`.
    Ok(force_schema(projected, &carry))
}

/// Drop tombstone rows after `CoalesceFirstExec` has already picked the newest
/// source, then project the carried `_tombstone` column away (back to the
/// canonical schema).
fn filter_tombstones_after_coalesce(
    plan: Arc<dyn ExecutionPlan>,
    canonical: &SchemaRef,
) -> Result<Arc<dyn ExecutionPlan>> {
    let idx = plan.schema().index_of(TOMBSTONE).map_err(|e| {
        lance_core::Error::internal(format!("point-lookup carry plan missing _tombstone: {}", e))
    })?;
    let predicate: Arc<dyn PhysicalExpr> =
        Arc::new(NotExpr::new(Arc::new(Column::new(TOMBSTONE, idx))));
    let filtered: Arc<dyn ExecutionPlan> =
        Arc::new(FilterExec::try_new(predicate, plan).map_err(|e| {
            lance_core::Error::internal(format!("Failed to build tombstone FilterExec: {}", e))
        })?);
    project_to_canonical(filtered, canonical)
}

/// Whether the row at `(batch_idx, row)` of `batch_store` is a tombstone.
/// Memtables without the `_tombstone` column (legacy / direct-construction
/// tests) are treated as carrying no tombstones.
fn is_tombstone_at(batch_store: &BatchStore, batch_idx: usize, row: usize) -> Result<bool> {
    let stored = batch_store.get(batch_idx).ok_or_else(|| {
        lance_core::Error::internal("point-lookup: tombstone-check batch missing")
    })?;
    let Some(col) = stored.data.column_by_name(TOMBSTONE) else {
        return Ok(false);
    };
    let arr = col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
        lance_core::Error::internal("point-lookup: _tombstone column is not Boolean")
    })?;
    Ok(arr.is_valid(row) && arr.value(row))
}

/// Memtable rows to gather, keyed by (memtable, batch) so each batch is
/// gathered with one `take`.
type RowsByBatch = HashMap<(usize, usize), Vec<u32>>;

type WaveArmOutput = (
    Vec<RecordBatch>,
    Option<datafusion::execution::SendableRecordBatchStream>,
);

async fn execute_wave_arm(
    scan: Arc<dyn ExecutionPlan>,
    candidate_keys: Vec<ScalarValue>,
    pk: &str,
    defer_tail: bool,
    task_ctx: &Arc<TaskContext>,
) -> Result<WaveArmOutput> {
    let mut stream = scan.execute(0, task_ctx.clone())?;
    let mut remaining: HashSet<ScalarValue> = candidate_keys.into_iter().collect();
    let mut batches = Vec::new();
    let mut leftover = None;
    while let Some(batch) = stream.try_next().await? {
        let pk_values = batch.column_by_name(pk).ok_or_else(|| {
            lance_core::Error::internal("point-lookup: scan output lacks the primary key")
        })?;
        let keep: Vec<bool> = (0..batch.num_rows())
            .map(|i| Ok(remaining.remove(&ScalarValue::try_from_array(pk_values, i)?)))
            .collect::<Result<Vec<_>>>()?;
        let kept = if keep.iter().all(|&k| k) {
            batch
        } else {
            filter_record_batch(&batch, &BooleanArray::from(keep))?
        };
        if kept.num_rows() > 0 {
            batches.push(kept);
        }
        if remaining.is_empty() {
            // Drain non-final arms inside their buffered future so awaiting a
            // tail never blocks older arms holding store permits; only the final
            // arm (or a deferred exclusive fallback) defers its tail until
            // global `pending` is reconciled (when no other arm is in flight).
            if defer_tail {
                leftover = Some(stream);
                break;
            }
            while stream.try_next().await?.is_some() {}
            break;
        }
    }
    Ok((batches, leftover))
}

async fn reconcile_wave_arm(
    (batches, leftover): WaveArmOutput,
    pk: &str,
    pending: &mut HashMap<ScalarValue, u64>,
    out: &mut Vec<RecordBatch>,
) -> Result<()> {
    for batch in batches {
        let pk_values = batch.column_by_name(pk).ok_or_else(|| {
            lance_core::Error::internal("point-lookup: scan output lacks the primary key")
        })?;
        for i in 0..batch.num_rows() {
            pending.remove(&ScalarValue::try_from_array(pk_values, i)?);
        }
        out.push(batch);
    }
    if !pending.is_empty()
        && let Some(mut rest) = leftover
    {
        while rest.try_next().await?.is_some() {}
    }
    Ok(())
}

/// Select the next wave of pairwise-disjoint un-scanned sources starting at
/// `start_idx`, returning the wave and the cursor to resume from on the next
/// iteration.
///
/// Stops immediately at the first overlapping source, an un-bloomed source, or
/// once every pending key is covered so overlapping misses never re-probe the
/// remaining suffix quadratically.
fn select_disjoint_wave(
    pending: &HashMap<ScalarValue, u64>,
    start_idx: usize,
    blooms: &[Option<&Arc<Sbbf>>],
) -> (Vec<(usize, Vec<ScalarValue>)>, usize) {
    let mut covered: HashSet<ScalarValue> = HashSet::new();
    let mut wave: Vec<(usize, Vec<ScalarValue>)> = Vec::new();
    let mut next_idx = start_idx;
    while next_idx < blooms.len() {
        let Some(bf) = blooms[next_idx] else {
            if wave.is_empty() {
                wave.push((next_idx, pending.keys().cloned().collect()));
                next_idx += 1;
            }
            break;
        };
        let mut candidate_keys = Vec::new();
        let mut overlaps = false;
        for (key, &key_hash) in pending {
            if !bf.check_hash(key_hash) {
                continue;
            }
            if covered.contains(key) {
                overlaps = true;
                break;
            }
            candidate_keys.push(key.clone());
        }
        if overlaps {
            break;
        }
        if !candidate_keys.is_empty() {
            covered.extend(candidate_keys.iter().cloned());
            wave.push((next_idx, candidate_keys));
        }
        next_idx += 1;
        if covered.len() == pending.len() {
            break;
        }
    }
    (wave, next_idx)
}

/// `keys` without nulls, which match no row, or repeats.
fn distinct_keys(keys: &[ScalarValue]) -> Vec<ScalarValue> {
    let mut seen = HashSet::with_capacity(keys.len());
    keys.iter()
        .filter(|k| !k.is_null() && seen.insert(*k))
        .cloned()
        .collect()
}

/// Result of probing the in-memory memtables newest-first in `lookup()`.
enum FastOutcome {
    /// A visible row was found; here it is, projected.
    Hit(RecordBatch),
    /// The newest visible version of the key is a tombstone — the key is
    /// deleted. The search stops here (no fall-through to older sources) and
    /// resolves to "not found".
    Deleted,
    /// A memtable could not be probed directly (no BTree on the key) — the
    /// caller must fall back to the plan path.
    NeedsFallback,
}

/// Outcome of a direct BTree probe against one in-memory memtable.
enum Probe {
    /// The key was found; here is the newest visible row, projected.
    Hit(RecordBatch),
    /// The newest visible version of the key is a tombstone — deleted. Stop the
    /// search and return "not found".
    Deleted,
    /// The key is not present in this memtable (but may be in an older source).
    Miss,
    /// This memtable has no BTree on the key column, so it cannot be probed
    /// directly — the caller must fall back to the plan path.
    NoIndex,
}

/// Where a key's newest visible row lives within one in-memory memtable.
enum ProbePos {
    /// Found at `(batch_idx, row_in_batch)` in the memtable's `BatchStore`.
    Found {
        batch_idx: usize,
        row: usize,
    },
    Miss,
    NoIndex,
}

/// Whether `batch_store` holds at least one row within its `readable_count`
/// visible batch prefix.
fn memtable_has_visible_rows(batch_store: &BatchStore, readable_count: usize) -> Result<bool> {
    let len = batch_store.len();
    if len == 0 {
        return Ok(false);
    }
    let Some(last_visible_idx) = readable_count.min(len).checked_sub(1) else {
        return Ok(false);
    };
    let last = batch_store.get(last_visible_idx).ok_or_else(|| {
        lance_core::Error::internal("point-lookup: visible batch index out of range")
    })?;
    Ok(last.row_offset + last.num_rows as u64 > 0)
}

/// Resolve the `(batch_idx, row)` of a key's newest *visible* row in one
/// in-memory memtable with one seek on its primary-key index
/// ([`IndexStore::pk_newest_visible`]), honoring the MVCC watermark. No
/// materialization.
fn probe_position(
    batch_store: &BatchStore,
    index_store: &IndexStore,
    pk_values: &[ScalarValue],
    readable_count: usize,
) -> Result<ProbePos> {
    // Visible batches are the committed prefix [0, last_visible_idx]; each
    // `StoredBatch` carries its cumulative `row_offset`, so visibility and the
    // position→batch mapping are O(1)/O(log) with no per-probe allocation.
    let len = batch_store.len();
    if len == 0 {
        return Ok(ProbePos::Miss);
    }
    // The cursor is an exclusive count, so the last readable batch sits at
    // `count - 1`. A count of 0 means nothing is readable yet — not "batch 0".
    let readable_count = readable_count.min(len);
    let Some(last_visible_idx) = readable_count.checked_sub(1) else {
        return Ok(ProbePos::Miss);
    };
    let last = batch_store.get(last_visible_idx).ok_or_else(|| {
        lance_core::Error::internal("point-lookup: visible batch index out of range")
    })?;
    let visible_end = last.row_offset + last.num_rows as u64; // exclusive
    if visible_end == 0 {
        return Ok(ProbePos::Miss);
    }
    let max_visible_row = visible_end - 1;

    // One seek on the primary-key index, no re-check; without one the caller
    // plans instead.
    if !index_store.has_pk_index() {
        return Ok(ProbePos::NoIndex);
    }
    let Some(pos) = index_store.pk_newest_visible(pk_values, max_visible_row) else {
        return Ok(ProbePos::Miss);
    };
    let (batch_idx, row) = resolve_position(batch_store, last_visible_idx, pos)?;
    Ok(ProbePos::Found { batch_idx, row })
}

/// Map a global row `position` to its `(batch_idx, row_in_batch)` by binary
/// searching the visible batch prefix on cumulative `row_offset` (batches are
/// appended in order).
fn resolve_position(
    batch_store: &BatchStore,
    last_visible_idx: usize,
    position: u64,
) -> Result<(usize, usize)> {
    let (mut lo, mut hi) = (0usize, last_visible_idx);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let off = batch_store.get(mid).map(|b| b.row_offset).ok_or_else(|| {
            lance_core::Error::internal("point-lookup: batch index out of range during search")
        })?;
        if off <= position {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let stored = batch_store
        .get(lo)
        .ok_or_else(|| lance_core::Error::internal("point-lookup: resolved batch missing"))?;
    Ok((lo, (position - stored.row_offset) as usize))
}

/// Gather `rows` from `batch_store`'s batch `batch_idx` into the `target`
/// schema. A single row is a zero-copy `slice` (the common point-lookup case);
/// multiple rows use one vectorized `take` per column.
///
/// Columns are stored whole, so a nested projection (`meta.a` -> `meta:
/// Struct<a>`) leaves the gathered array wider than `target`. Those columns are
/// narrowed with one `project_by_schema` pass; a projection that selects only
/// whole columns matches the stored types and skips it.
fn gather_rows(
    batch_store: &BatchStore,
    batch_idx: usize,
    rows: &[u32],
    target: &SchemaRef,
    prepared_blobs: bool,
) -> Result<RecordBatch> {
    let stored = batch_store
        .get(batch_idx)
        .ok_or_else(|| lance_core::Error::internal("point-lookup: gather batch missing"))?;
    let indices = (rows.len() > 1).then(|| arrow_array::UInt32Array::from(rows.to_vec()));
    // Borrow the stored schema once (no `Arc` clone): `schema()` clones the
    // shared schema `Arc`, and under concurrency that refcount cache line
    // ping-pongs across cores. `schema_ref()` borrows it.
    let stored_schema = stored.data.schema_ref();
    let mut cols: Vec<Arc<dyn Array>> = Vec::with_capacity(target.fields().len());
    let mut stored_fields: Vec<Arc<Field>> = Vec::with_capacity(target.fields().len());
    let mut differs = false;
    for f in target.fields() {
        let idx = stored_schema.index_of(f.name()).map_err(|_| {
            lance_core::Error::invalid_input(format!(
                "point-lookup projection column '{}' not found in memtable batch",
                f.name()
            ))
        })?;
        let stored_field = &stored_schema.fields()[idx];
        differs |= stored_field.data_type() != f.data_type();
        stored_fields.push(stored_field.clone());
        let col = stored.data.column(idx);
        // Single row: zero-copy `slice` (the common point-lookup case, and
        // measurably faster than `take` — copying regressed single-thread
        // ~30% with no N-thread gain). Multiple rows: one vectorized `take`.
        cols.push(match &indices {
            None => col.slice(rows[0] as usize, 1),
            Some(idxs) => arrow_select::take::take(col.as_ref(), idxs, None)?,
        });
    }
    if !differs {
        return Ok(RecordBatch::try_new(target.clone(), cols)?);
    }
    // A stored column can differ from the target by the field ids the memtable
    // keeps inside a nested type, by a narrower nested shape the caller asked
    // for, or by both. Relabelling needs the two types to agree on their
    // children, so the shape is settled first.
    let gathered = RecordBatch::try_new(Arc::new(Schema::new(stored_fields)), cols)?;
    let gathered = match prepared_blobs {
        true => gathered,
        false => prepared_blob_batch_to_descriptors(&gathered)?,
    };
    let narrowed = gathered.project_by_schema(target)?;
    let cols = narrowed
        .columns()
        .iter()
        .zip(target.fields())
        .map(|(col, f)| relabel_to(col, f.data_type()))
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(target.clone(), cols)?)
}

/// Probe one in-memory memtable for a single key and materialize the newest
/// visible row into `target`. Thin wrapper over [`probe_position`] +
/// [`gather_rows`] used by [`LsmPointLookupPlanner::lookup`].
fn probe_memtable(
    batch_store: &BatchStore,
    index_store: &IndexStore,
    pk_value: &ScalarValue,
    target: &SchemaRef,
    readable_count: usize,
    prepared_blobs: bool,
) -> Result<Probe> {
    let pk_values = std::slice::from_ref(pk_value);
    match probe_position(batch_store, index_store, pk_values, readable_count)? {
        ProbePos::NoIndex => Ok(Probe::NoIndex),
        ProbePos::Miss => Ok(Probe::Miss),
        ProbePos::Found { batch_idx, row } => {
            // The newest visible version is a tombstone → the key is deleted.
            // Stop here rather than materializing or falling through to an
            // older source.
            if is_tombstone_at(batch_store, batch_idx, row)? {
                return Ok(Probe::Deleted);
            }
            Ok(Probe::Hit(gather_rows(
                batch_store,
                batch_idx,
                &[row as u32],
                target,
                prepared_blobs,
            )?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray, StructArray,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::physical_plan::displayable;
    use lance_arrow::json::{JsonArray, is_json_field, json_field};
    use rstest::rstest;
    use std::collections::HashMap;
    use uuid::Uuid;

    use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
    use crate::dataset::{Dataset, WriteParams};

    fn create_pk_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);

        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn create_test_batch(schema: &ArrowSchema, ids: &[i32], name_prefix: &str) -> RecordBatch {
        let names: Vec<String> = ids
            .iter()
            .map(|id| format!("{}_{}", name_prefix, id))
            .collect();
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from(names)),
            ],
        )
        .unwrap()
    }

    async fn create_dataset(uri: &str, batches: Vec<RecordBatch>) -> Dataset {
        let schema = batches[0].schema();
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema);
        let dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap();
        if uri.contains("/_mem_wal/") {
            super::super::block_list::write_pk_sidecar(uri, &batches, &["id"])
                .await
                .unwrap();
        }
        dataset
    }

    #[tokio::test]
    async fn test_point_lookup_plan_structure() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // Create base table
        let base_uri = format!("{}/base", base_path);
        let base_batch = create_test_batch(&schema, &[1, 2, 3], "base");
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        // Create collector without memtables
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);

        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone()).unwrap();

        let pk_values = vec![ScalarValue::Int32(Some(2))];
        let plan = planner.plan_lookup(&pk_values, None).await.unwrap();

        // Verify plan structure
        let plan_str = format!("{}", displayable(plan.as_ref()).indent(true));

        // Should have GlobalLimitExec with limit=1 (data is stored in reverse order)
        assert!(
            plan_str.contains("GlobalLimitExec"),
            "Should have GlobalLimitExec in plan: {}",
            plan_str
        );
    }

    #[tokio::test]
    async fn test_point_lookup_with_memtables() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // Create base table
        let base_uri = format!("{}/base", base_path);
        let base_batch = create_test_batch(&schema, &[1, 2, 3], "base");
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        // Create shard snapshot
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let gen1_batch = create_test_batch(&schema, &[2], "gen1"); // Update id=2
        create_dataset(&gen1_uri, vec![gen1_batch]).await;

        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        // Create collector
        let collector = LsmDataSourceCollector::new(base_dataset, vec![shard_snapshot]);

        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone()).unwrap();

        let pk_values = vec![ScalarValue::Int32(Some(2))];
        let plan = planner.plan_lookup(&pk_values, None).await.unwrap();

        // Verify plan structure - should have CoalesceFirstExec with multiple children
        let plan_str = format!("{}", displayable(plan.as_ref()).indent(true));

        assert!(
            plan_str.contains("CoalesceFirstExec") || plan_str.contains("GlobalLimitExec"),
            "Should have CoalesceFirstExec or GlobalLimitExec in plan: {}",
            plan_str
        );
    }

    #[tokio::test]
    async fn test_point_lookup_with_bloom_filter() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // Create base table
        let base_uri = format!("{}/base", base_path);
        let base_batch = create_test_batch(&schema, &[1, 2, 3], "base");
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        // Create collector
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);

        // Create a bloom filter for generation 1 (simulating a memtable)
        let mut bf = Sbbf::with_ndv_fpp(100, 0.01).unwrap();
        let pk_hash = compute_pk_hash_from_scalars(&[ScalarValue::Int32(Some(2))]);
        bf.insert_hash(pk_hash);

        let planner = LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone())
            .unwrap()
            .with_bloom_filter(1, Arc::new(bf));

        let pk_values = vec![ScalarValue::Int32(Some(2))];
        let plan = planner.plan_lookup(&pk_values, None).await.unwrap();

        // Plan should be valid
        assert!(plan.schema().field_with_name("id").is_ok());
    }

    #[tokio::test]
    async fn test_pk_filter_expr() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[1], "base");
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);

        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let pk_values = vec![ScalarValue::Int32(Some(42))];
        let expr = planner.build_pk_filter_expr(&pk_values).unwrap();

        // Verify expression is an equality
        let expr_str = format!("{}", expr);
        assert!(
            expr_str.contains("id"),
            "Expression should contain column name"
        );
    }

    #[tokio::test]
    async fn test_point_lookup_without_base_table() {
        use futures::TryStreamExt;

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // No base dataset is created. We still need a base URI so the collector
        // can resolve SSTable paths.
        let base_uri = format!("{}/base", base_path);

        // Create an SSTable under {base_uri}/_mem_wal/{shard}/gen_1
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let gen1_batch = create_test_batch(&schema, &[2, 3], "gen1");
        create_dataset(&gen1_uri, vec![gen1_batch]).await;

        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![shard_snapshot]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        // id=3 lives in the SSTable
        let pk_values = vec![ScalarValue::Int32(Some(3))];
        let plan = planner.plan_lookup(&pk_values, None).await.unwrap();

        let plan_str = format!("{}", displayable(plan.as_ref()).indent(true));
        assert!(
            !plan_str.contains("base/data"),
            "Plan must not scan base table, got: {}",
            plan_str
        );
        assert!(plan_str.contains("gen_1"));

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1);

        // id=99 doesn't exist anywhere → empty
        let plan = planner
            .plan_lookup(&[ScalarValue::Int32(Some(99))], None)
            .await
            .unwrap();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0);
    }

    #[tokio::test]
    async fn test_point_lookup_projection_with_system_columns() {
        // Regression: system columns in projection used to error in the
        // active-arm MemTableScanner or get silently dropped. Verify they're
        // surfaced at the requested position with the correct NULL/real mix.
        use futures::TryStreamExt;
        use lance_core::is_system_column;

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[1, 2, 3], "base");
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        // User requests `_rowaddr` between `id` and `name`, plus `_rowoffset` at end.
        let projection = vec![
            "id".to_string(),
            "_rowaddr".to_string(),
            "name".to_string(),
            "_rowoffset".to_string(),
        ];
        let pk_values = vec![ScalarValue::Int32(Some(2))];
        let plan = planner
            .plan_lookup(&pk_values, Some(&projection))
            .await
            .expect("planner must accept system columns in projection");

        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1, "expected exactly one matching row");

        let out_schema = batches[0].schema();
        let out_cols: Vec<String> = out_schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            out_cols,
            vec![
                "id".to_string(),
                "_rowaddr".to_string(),
                "name".to_string(),
                "_rowoffset".to_string(),
            ],
            "system columns must appear at the user's requested position"
        );

        // Hit row is from base → `_rowaddr` is real. `_rowoffset` stays
        // NULL (no scanner produces it).
        // (Test 5 — empty-plan with system columns — lives in the next
        // test below.)
        let rowaddr = batches[0].column_by_name("_rowaddr").unwrap();
        assert!(
            !rowaddr.is_null(0),
            "_rowaddr from base should be populated, got: {:?}",
            rowaddr
        );
        let rowoffset = batches[0].column_by_name("_rowoffset").unwrap();
        assert!(is_system_column("_rowoffset"));
        assert!(
            rowoffset.is_null(0),
            "_rowoffset has no per-source flag, must be NULL across LSM, got: {:?}",
            rowoffset
        );
    }

    #[tokio::test]
    async fn test_point_lookup_empty_plan_with_system_columns() {
        // Test 5 (point_lookup slice): with no sources, the empty plan
        // must still expose user-requested system columns at the
        // requested position.
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let projection = vec![
            "id".to_string(),
            "_rowaddr".to_string(),
            "name".to_string(),
            "_rowid".to_string(),
        ];
        let pk_values = vec![ScalarValue::Int32(Some(2))];
        let plan = planner
            .plan_lookup(&pk_values, Some(&projection))
            .await
            .expect("empty plan must accept system columns in projection");

        let names: Vec<String> = plan
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            names,
            vec![
                "id".to_string(),
                "_rowaddr".to_string(),
                "name".to_string(),
                "_rowid".to_string(),
            ],
            "empty point-lookup plan must honor user column order including system columns"
        );
    }

    #[tokio::test]
    async fn test_point_lookup_rejects_missing_projection_column() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let projection = vec!["missing".to_string()];
        let pk_values = vec![ScalarValue::Int32(Some(2))];
        let err = planner
            .plan_lookup(&pk_values, Some(&projection))
            .await
            .expect_err("unknown projection column should fail planning");
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing-column projection error: {err}"
        );
    }

    #[tokio::test]
    async fn test_point_lookup_active_memtable_returns_newest_duplicate() {
        // Regression: same primary key inserted twice into one active
        // memtable must return the *newest* row. The bug was that
        // `FilterExec → LIMIT 1` over an insert-ordered scan returned the
        // first (oldest) match. The plan-path active arm now sorts `_rowid`
        // DESC and keeps the first row (largest `_rowid` = newest insert).
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use futures::TryStreamExt;

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        // A B-tree on the key, so the active arm's filter goes through it.
        let index_store = btree_on_id(&schema);

        // Two writes to pk=1, then an unrelated pk=2. The "new" row goes
        // *second* so its `_rowid` is larger.
        let b_old = create_test_batch(&schema, &[1], "old");
        let b_new = create_test_batch(&schema, &[1], "new");
        let b_other = create_test_batch(&schema, &[2], "two");
        let (bp_old, off_old, _) = batch_store.append(b_old.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_old, off_old, Some(bp_old))
            .unwrap();
        let (bp_new, off_new, _) = batch_store.append(b_new.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_new, off_new, Some(bp_new))
            .unwrap();
        let (bp_other, off_other, _) = batch_store.append(b_other.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_other, off_other, Some(bp_other))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = Uuid::new_v4();
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );

        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let plan = planner
            .plan_lookup(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1, "expected exactly one row for pk=1");
        let name_col = batches[0].column_by_name("name").unwrap();
        let name_arr = name_col.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            name_arr.value(0),
            "new_1",
            "active-arm lookup must return the newer insert, not the oldest"
        );
    }

    #[tokio::test]
    async fn test_point_lookup_probes_auto_created_pk_btree() {
        // No user `add_btree` on the PK column — only `enable_pk_index`, which
        // auto-creates a BTree on the primary key (the production default). The
        // fast probe must resolve the newest visible version through that
        // collision-free BTree rather than falling back to the plan path.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        // No `add_btree` — `enable_pk_index` auto-creates the PK BTree.
        index_store.enable_pk_index(&[("id".to_string(), 0)]);

        // pk=1 written twice (the newer second), plus an unrelated pk=2.
        let b_old = create_test_batch(&schema, &[1], "old");
        let b_new = create_test_batch(&schema, &[1], "new");
        let b_other = create_test_batch(&schema, &[2], "two");
        let (bp_old, off_old, _) = batch_store.append(b_old.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_old, off_old, Some(bp_old))
            .unwrap();
        let (bp_new, off_new, _) = batch_store.append(b_new.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_new, off_new, Some(bp_new))
            .unwrap();
        let (bp_other, off_other, _) = batch_store.append(b_other.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_other, off_other, Some(bp_other))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = Uuid::new_v4();
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        // `lookup` takes the fast probe path (single-column PK, no system cols).
        let hit = planner
            .lookup(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap()
            .expect("pk=1 must be found via the PK-position index probe");
        assert_eq!(hit.num_rows(), 1);
        let name = hit
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(
            name.value(0),
            "new_1",
            "probe must return the newest version"
        );

        // An absent key resolves to None (no on-disk sources to consult).
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(999))], None)
                .await
                .unwrap()
                .is_none(),
            "absent key must miss"
        );
    }

    /// The writer's own read at [`MemTableVisibility::Indexed`] resolves a row
    /// whose WAL append is still outstanding, while the default `Published`
    /// bound does not. The projection selects which read path runs: the fast
    /// BTree probe, or the `MemTableScanner` plan fallback (a system column in
    /// the output disqualifies the probe). Both must resolve the key alike.
    #[rstest]
    #[case::fast_btree_probe(None)]
    #[case::scanner_fallback(Some(vec![
        "id".to_string(),
        "name".to_string(),
        "_rowid".to_string(),
    ]))]
    #[tokio::test]
    async fn test_indexed_visibility_reads_the_undurable_prefix(
        #[case] projection: Option<Vec<String>>,
    ) {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::index::MemTableVisibility;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::wal::WriterCursors;

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), 0)]);
        // A writer whose durability cursor never advances: the batch indexes,
        // but its append stays outstanding, so it never publishes.
        index_store.set_durability(Arc::new(WriterCursors::new(true)), 0);

        let batch = create_test_batch(&schema, &[1], "pending");
        let (bp, off, _) = batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, off, Some(bp))
            .unwrap();
        assert_eq!(index_store.indexed_count(), 1);
        assert_eq!(index_store.visible_count(), 0, "the append is outstanding");
        let index_store = Arc::new(index_store);

        let shard_id = Uuid::new_v4();
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();
        let key = [ScalarValue::Int32(Some(1))];

        assert!(
            planner
                .lookup(&key, projection.as_deref())
                .await
                .unwrap()
                .is_none(),
            "a row whose append is outstanding must stay invisible at Published"
        );

        let planner = planner.with_visibility(MemTableVisibility::Indexed);
        let hit = planner
            .lookup(&key, projection.as_deref())
            .await
            .unwrap()
            .expect("the writer must read its own indexed prefix");
        assert_eq!(hit.num_rows(), 1);
        let name = hit
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(name.value(0), "pending_1");
    }

    #[tokio::test]
    async fn test_point_lookup_sstable_returns_newest_duplicate() {
        // Regression / invariant pin: when an SSTable contains two
        // rows for the same PK, the lookup must return the newer one. The
        // SSTable dataset is reverse-written (newest at the smallest
        // physical position), so we simulate that here by writing the
        // dataset with the new row first. The point-lookup plan today
        // returns the first match (smallest `_rowid`) under reverse-write,
        // and remains so after this change.
        use futures::TryStreamExt;

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();
        let base_uri = format!("{}/base", base_path);

        // Simulated reverse-write: newest insert lives at row 0.
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let row_new = create_test_batch(&schema, &[1], "new");
        let row_old = create_test_batch(&schema, &[1], "old");
        create_dataset(&gen1_uri, vec![row_new, row_old]).await;

        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![shard_snapshot]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let plan = planner
            .plan_lookup(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1, "expected exactly one row for pk=1");
        let name_col = batches[0].column_by_name("name").unwrap();
        let name_arr = name_col.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            name_arr.value(0),
            "new_1",
            "SSTable-arm lookup must return the row at the smallest _rowid (newest under reverse-write)"
        );
    }

    #[rstest]
    #[case::integer(vec!["id"], vec![ScalarValue::Int64(Some(1))])]
    #[case::string(vec!["key"], vec![ScalarValue::Utf8(Some("one".into()))])]
    #[case::composite(
        vec!["id", "key"],
        vec![ScalarValue::Int64(Some(1)), ScalarValue::Utf8(Some("one".into()))]
    )]
    #[tokio::test]
    async fn test_sstable_point_lookup_takes_indexed_physical_row(
        #[case] pk_columns: Vec<&str>,
        #[case] key: Vec<ScalarValue>,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int64, [0, 1, 2, 1, 3, 1]),
            ("key", Utf8, ["zero", "one", "two", "one", "three", "one"]),
            ("version", Int32, [0, 1, 2, 3, 4, 5]),
            (
                "_tombstone",
                Boolean,
                [false, false, false, false, false, true]
            )
        )
        .unwrap();
        let meta = create_nested_batch(&create_nested_schema(), &[0, 1, 2, 3, 4, 5]);
        let batch = batch
            .try_with_column(
                meta.schema().field_with_name("meta").unwrap().clone(),
                meta["meta"].clone(),
            )
            .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = temp.path().to_str().unwrap();
        let shard_id = Uuid::new_v4();
        let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_1");
        // Put the live duplicate in the second fragment, beyond deleted rows.
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        super::super::block_list::write_pk_sidecar(&uri, std::slice::from_ref(&batch), &pk_columns)
            .await
            .unwrap();
        dataset.delete("version = 1 OR version = 3").await.unwrap();
        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector =
            LsmDataSourceCollector::without_base_table(base_uri.to_string(), vec![shard]);
        let planner = LsmPointLookupPlanner::new(
            collector,
            pk_columns.iter().map(|s| s.to_string()).collect(),
            batch.drop_column(TOMBSTONE).unwrap().schema(),
        )
        .unwrap();
        let projection = ["version", "meta.b", "_rowid", "_rowaddr"].map(String::from);
        let plan = planner.plan_lookup(&key, Some(&projection)).await.unwrap();
        let display = displayable(plan.as_ref()).indent(true).to_string();
        assert!(display.contains("SsTablePointLookupExec"), "{display}");
        assert!(!display.contains("LanceScan"), "{display}");
        // The newest live physical position is a tombstone. It must win the
        // coalesce, and ordinary lookup must then report the key as deleted.
        assert!(
            planner
                .lookup(&key, Some(&projection))
                .await
                .unwrap()
                .is_none()
        );
        let row = planner
            .lookup_keep_tombstone(&key, Some(&projection))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.num_rows(), 1);
        assert_eq!(
            row["version"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .value(0),
            5
        );
        assert_eq!(meta_children(&row), vec!["b"]);
        assert_eq!(
            row["meta"].as_struct()["b"].as_string::<i32>().value(0),
            "b_5"
        );
        assert!(row["_rowid"].is_null(0));
        assert!(row["_rowaddr"].is_null(0));
        assert!(tombstone_at(&row));
        let live_key: Vec<_> = pk_columns
            .iter()
            .map(|column| ScalarValue::try_from_array(&batch[*column], 4).unwrap())
            .collect();
        let live = planner.lookup(&live_key, None).await.unwrap().unwrap();
        assert_eq!(live.num_rows(), 1);
        assert_eq!(
            live["version"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .value(0),
            4
        );
        assert_eq!(meta_children(&live), vec!["a", "b"]);
        let null_key: Vec<_> = key
            .iter()
            .map(|k| ScalarValue::try_from(&k.data_type()).unwrap())
            .collect();
        assert!(planner.lookup(&null_key, None).await.unwrap().is_none());
        let missing: Vec<_> = pk_columns
            .iter()
            .map(|column| match *column {
                "id" => ScalarValue::Int64(Some(99)),
                _ => ScalarValue::Utf8(Some("absent".into())),
            })
            .collect();
        assert!(planner.lookup(&missing, None).await.unwrap().is_none());
    }

    #[rstest]
    #[case::top_level(false)]
    #[case::nested(true)]
    #[tokio::test]
    async fn test_sstable_point_lookup_preserves_json_payload(#[case] is_nested: bool) {
        let json: ArrayRef = Arc::new(
            JsonArray::try_from_iter([
                Some(r#"{"name":"Alice"}"#),
                None,
                Some("null"),
                Some(r#"{"name":"Bob"}"#),
            ])
            .unwrap()
            .into_inner(),
        );
        let doc_field = json_field("doc", true);
        let (field, payload, json_projection) = if is_nested {
            let payload = StructArray::new(vec![doc_field].into(), vec![json], None);
            (
                Field::new("meta", payload.data_type().clone(), false),
                Arc::new(payload) as ArrayRef,
                "meta.doc",
            )
        } else {
            (doc_field, json, "doc")
        };
        let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3, 4]))
            .unwrap()
            .try_with_column(field, payload)
            .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = temp.path().to_str().unwrap();
        let shard_id = Uuid::new_v4();
        let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_1");
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        super::super::block_list::write_pk_sidecar(&uri, std::slice::from_ref(&batch), &["id"])
            .await
            .unwrap();
        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector =
            LsmDataSourceCollector::without_base_table(base_uri.to_string(), vec![shard]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".into()], batch.schema()).unwrap();
        for (projection, has_json) in [
            (None, true),
            (Some(vec![json_projection.to_string()]), true),
            (Some(vec!["id".to_string()]), false),
        ] {
            let projection = projection.as_deref();
            let plan = planner
                .plan_lookup(&[ScalarValue::Int32(Some(1))], projection)
                .await
                .unwrap();
            let display = displayable(plan.as_ref()).indent(true).to_string();
            assert!(display.contains("SsTablePointLookupExec"), "{display}");
            assert!(!display.contains("LanceScan"), "{display}");
            for id in 1..=4 {
                let indexed = planner
                    .lookup(&[ScalarValue::Int32(Some(id))], projection)
                    .await
                    .unwrap()
                    .unwrap();
                // A wider literal exercises the retained scan/coercion path.
                let scanned = planner
                    .lookup(&[ScalarValue::Int64(Some(i64::from(id)))], projection)
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(indexed.num_rows(), 1);
                assert_eq!(indexed, scanned);
                if has_json {
                    let schema = indexed.schema();
                    let field = if is_nested {
                        let DataType::Struct(fields) =
                            schema.field_with_name("meta").unwrap().data_type()
                        else {
                            panic!("expected struct payload");
                        };
                        fields[0].as_ref()
                    } else {
                        schema.field_with_name("doc").unwrap()
                    };
                    assert!(is_json_field(field));
                    assert_eq!(field.data_type(), &DataType::LargeBinary);
                }
            }
            assert!(
                planner
                    .lookup(&[ScalarValue::Int32(Some(99))], projection)
                    .await
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[tokio::test]
    async fn test_sstable_point_lookup_skips_unused_sidecars() {
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = temp.path().to_str().unwrap();
        let shard_id = Uuid::new_v4();
        for generation in [1, 2] {
            let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_{generation}");
            create_dataset(&uri, vec![create_test_batch(&schema, &[1], "value")]).await;
        }
        // Opening this sidecar would fail. Both the newest-first hit and a
        // negative bloom check must avoid opening it, even during planning.
        std::fs::remove_dir_all(format!("{base_uri}/_mem_wal/{shard_id}/gen_1/_pk_index")).unwrap();
        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());
        let collector =
            LsmDataSourceCollector::without_base_table(base_uri.to_string(), vec![shard]);
        let planner = LsmPointLookupPlanner::new(collector, vec!["id".into()], schema).unwrap();
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(1))], None)
                .await
                .unwrap()
                .is_some()
        );
        let planner = planner.with_bloom_filter(1, Arc::new(Sbbf::with_ndv_fpp(1, 0.01).unwrap()));
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(2))], None)
                .await
                .unwrap()
                .is_none()
        );
    }

    /// An index store with a B-tree on `id`, which filters reach.
    fn btree_on_id(schema: &ArrowSchema) -> IndexStore {
        let lance = lance_core::datatypes::Schema::try_from(schema).unwrap();
        let field_id = lance.field("id").unwrap().id;
        IndexStore::from_specs(
            &[crate::dataset::mem_wal::index::MemIndexSpec::btree(
                "id_idx", field_id, "id",
            )],
            &lance,
            1_000,
            64,
        )
        .unwrap()
    }

    /// Build an in-memory active memtable ref from batches, with a B-tree and
    /// the primary-key index on `id` and the visibility watermark advanced so
    /// every row is visible.
    fn active_memtable_ref(
        schema: &Arc<ArrowSchema>,
        batches: &[RecordBatch],
        generation: u64,
    ) -> crate::dataset::mem_wal::scanner::collector::InMemoryMemTableRef {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTableRef;
        let batch_store = Arc::new(BatchStore::with_capacity(64));
        let mut index_store = btree_on_id(schema);
        index_store.enable_pk_index(&[("id".to_string(), 0)]);
        for b in batches {
            let (idx, row_offset, _) = batch_store.append(b.clone()).unwrap();
            index_store
                .insert_with_batch_position(b, row_offset, Some(idx))
                .unwrap();
        }
        InMemoryMemTableRef {
            batch_store,
            index_store: Arc::new(index_store),
            schema: schema.clone(),
            generation,
        }
    }

    fn id_at(batch: &RecordBatch) -> i32 {
        batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0)
    }

    fn name_at(batch: &RecordBatch) -> String {
        batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0)
            .to_string()
    }

    #[tokio::test]
    async fn test_lookup_fast_path_active_hit_and_absent() {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(
            &schema,
            &[create_test_batch(&schema, &[10, 20, 30], "v")],
            1,
        );
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone()).unwrap();

        let row = planner
            .lookup(&[ScalarValue::Int32(Some(20))], None)
            .await
            .unwrap()
            .expect("hit");
        assert_eq!(row.num_rows(), 1);
        assert_eq!(id_at(&row), 20);

        // Absent key, no on-disk source → fast path proves non-existence.
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(99))], None)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_lookup_fast_path_newest_duplicate() {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        // Same pk inserted twice; the second (larger position) is newest.
        let active = active_memtable_ref(
            &schema,
            &[
                create_test_batch(&schema, &[5], "old"),
                create_test_batch(&schema, &[5], "new"),
            ],
            1,
        );
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let row = planner
            .lookup(&[ScalarValue::Int32(Some(5))], None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(name_at(&row), "new_5", "must return the newest insert");
    }

    #[tokio::test]
    async fn test_lookup_miss_falls_back_to_base() {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&schema, &[1, 2, 3], "base")],
            )
            .await,
        );
        let active = active_memtable_ref(&schema, &[create_test_batch(&schema, &[99], "act")], 1);
        let collector = LsmDataSourceCollector::new(base, vec![]).with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active,
                frozen: vec![],
            },
        );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone()).unwrap();

        // In active only → fast-path hit.
        let row = planner
            .lookup(&[ScalarValue::Int32(Some(99))], None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(id_at(&row), 99);

        // Only in base → active misses, falls back to the plan path.
        let row = planner
            .lookup(&[ScalarValue::Int32(Some(2))], None)
            .await
            .unwrap()
            .expect("base hit via fallback");
        assert_eq!(id_at(&row), 2);
        assert_eq!(name_at(&row), "base_2");

        // Nowhere → None (fallback plan over base finds nothing).
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(1000))], None)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_lookup_projection_regular_columns() {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(
            &schema,
            &[create_test_batch(&schema, &[10, 20, 30], "v")],
            1,
        );
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let row = planner
            .lookup(&[ScalarValue::Int32(Some(20))], Some(&["name".to_string()]))
            .await
            .unwrap()
            .unwrap();
        // The canonical point-lookup schema always includes the pk column, so
        // a `name` projection yields `[name, id]` — matching the plan path.
        let row_schema = row.schema();
        let names: Vec<&str> = row_schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["name", "id"]);
        assert_eq!(name_at(&row), "v_20");
        assert_eq!(id_at(&row), 20);
    }

    /// `id` (PK) + `meta: Struct<a: Int64, b: Utf8>`, one row per id.
    fn create_nested_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_metadata),
            Field::new("meta", DataType::Struct(nested_meta_fields()), true),
        ]))
    }

    fn nested_meta_fields() -> arrow_schema::Fields {
        arrow_schema::Fields::from(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ])
    }

    fn create_nested_batch(schema: &Arc<ArrowSchema>, ids: &[i32]) -> RecordBatch {
        let a: Vec<i64> = ids.iter().map(|id| *id as i64 * 10).collect();
        let b: Vec<String> = ids.iter().map(|id| format!("b_{}", id)).collect();
        let meta = arrow_array::StructArray::new(
            nested_meta_fields(),
            vec![
                Arc::new(arrow_array::Int64Array::from(a)) as Arc<dyn Array>,
                Arc::new(StringArray::from(b)) as Arc<dyn Array>,
            ],
            None,
        );
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids.to_vec())), Arc::new(meta)],
        )
        .unwrap()
    }

    fn nested_planner(schema: &Arc<ArrowSchema>, ids: &[i32]) -> LsmPointLookupPlanner {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(schema, &[create_nested_batch(schema, ids)], 1);
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone()).unwrap()
    }

    /// The children `meta` carries in `batch`, in order.
    fn meta_children(batch: &RecordBatch) -> Vec<String> {
        let arrow_schema::DataType::Struct(fields) = batch
            .schema()
            .field_with_name("meta")
            .unwrap()
            .data_type()
            .clone()
        else {
            panic!("meta is not a struct");
        };
        fields.iter().map(|f| f.name().clone()).collect()
    }

    /// A nested projection narrows the canonical schema to `meta: Struct<a>`,
    /// but the memtable stores `meta` whole. The fast-path gather has to narrow
    /// the stored column to match — handing the whole `Struct<a, b>` to
    /// `RecordBatch::try_new` against a `Struct<a>` schema is a type error.
    #[tokio::test]
    async fn test_lookup_nested_projection_narrows_struct() {
        let schema = create_nested_schema();
        let planner = nested_planner(&schema, &[1, 2]);

        let row = planner
            .lookup(
                &[ScalarValue::Int32(Some(1))],
                Some(&["meta.a".to_string()]),
            )
            .await
            .unwrap()
            .unwrap();

        let row_schema = row.schema();
        let names: Vec<&str> = row_schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["meta", "id"]);
        assert_eq!(meta_children(&row), vec!["a"]);
        assert_eq!(id_at(&row), 1);
        let meta = row.column_by_name("meta").unwrap().as_struct();
        assert_eq!(
            meta.column_by_name("a")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap()
                .value(0),
            10
        );
    }

    /// `lookup_many` reaches the same gather through the batched
    /// group-by-source path, so it narrows identically.
    #[tokio::test]
    async fn test_lookup_many_nested_projection_narrows_struct() {
        let schema = create_nested_schema();
        let planner = nested_planner(&schema, &[1, 2]);

        let batch = planner
            .lookup_many(
                &[ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(2))],
                Some(&["meta.a".to_string()]),
            )
            .await
            .unwrap();

        assert_eq!(batch.num_rows(), 2);
        assert_eq!(meta_children(&batch), vec!["a"]);
        let a = batch
            .column_by_name("meta")
            .unwrap()
            .as_struct()
            .column_by_name("a")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::Int64Array>()
            .unwrap()
            .clone();
        let mut values: Vec<i64> = (0..batch.num_rows()).map(|i| a.value(i)).collect();
        values.sort();
        assert_eq!(values, vec![10, 20]);
    }

    /// Control for the two tests above: projecting the whole struct leaves the
    /// stored column untouched, so the narrowing pass must stay skipped.
    #[tokio::test]
    async fn test_lookup_whole_struct_projection_passes_through() {
        let schema = create_nested_schema();
        let planner = nested_planner(&schema, &[1]);

        let row = planner
            .lookup(&[ScalarValue::Int32(Some(1))], Some(&["meta".to_string()]))
            .await
            .unwrap()
            .unwrap();

        assert_eq!(meta_children(&row), vec!["a", "b"]);
    }

    #[tokio::test]
    async fn test_lookup_type_mismatch_falls_back_no_panic() {
        // PK is Int32; an Int64 literal must NOT take the direct BTree probe
        // (which could panic comparing mismatched OrderableScalarValue
        // variants) — it falls back to the coercing plan path.
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(
            &schema,
            &[create_test_batch(&schema, &[10, 20, 30], "v")],
            1,
        );
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let row = planner
            .lookup(&[ScalarValue::Int64(Some(20))], None)
            .await
            .expect("must not panic on a coercible-but-different key type")
            .expect("plan path coerces Int64 → Int32 and finds id=20");
        assert_eq!(id_at(&row), 20);
    }

    #[tokio::test]
    async fn test_lookup_empty_pk_values_errors_not_panics() {
        // Regression: the fast-path eligibility check must not index
        // `pk_values[0]` before verifying the slice is non-empty. An empty
        // slice falls through to the plan path's length validation.
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(&schema, &[create_test_batch(&schema, &[1], "v")], 1);
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let err = planner.lookup(&[], None).await;
        assert!(err.is_err(), "empty pk_values must error, not panic");
    }

    fn sorted_ids(batch: &RecordBatch) -> Vec<i32> {
        let arr = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let mut v: Vec<i32> = (0..arr.len()).map(|i| arr.value(i)).collect();
        v.sort_unstable();
        v
    }

    fn active_planner(batches: &[RecordBatch]) -> LsmPointLookupPlanner {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(&schema, batches, 1);
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap()
    }

    #[tokio::test]
    async fn test_lookup_many_hits_and_misses() {
        let schema = create_pk_schema();
        let planner = active_planner(&[create_test_batch(&schema, &[10, 20, 30], "v")]);
        // Mix present + absent keys; absent omitted, order not guaranteed.
        let keys = [
            ScalarValue::Int32(Some(30)),
            ScalarValue::Int32(Some(10)),
            ScalarValue::Int32(Some(999)),
            ScalarValue::Int32(Some(20)),
        ];
        let batch = planner.lookup_many(&keys, None).await.unwrap();
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(sorted_ids(&batch), vec![10, 20, 30]);

        // Empty input → empty batch with the canonical schema.
        let empty = planner.lookup_many(&[], None).await.unwrap();
        assert_eq!(empty.num_rows(), 0);
        assert!(empty.schema().field_with_name("id").is_ok());
    }

    #[tokio::test]
    async fn test_lookup_many_newest_duplicate() {
        let schema = create_pk_schema();
        // id=5 written twice; the batch get must return the newest ("new_5").
        let planner = active_planner(&[
            create_test_batch(&schema, &[5], "old"),
            create_test_batch(&schema, &[5, 7], "new"),
        ]);
        let batch = planner
            .lookup_many(
                &[ScalarValue::Int32(Some(5)), ScalarValue::Int32(Some(7))],
                None,
            )
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 2);
        let names = batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let mut got: Vec<&str> = (0..names.len()).map(|i| names.value(i)).collect();
        got.sort_unstable();
        assert_eq!(got, vec!["new_5", "new_7"]);
    }

    #[tokio::test]
    async fn test_lookup_many_projection_and_equivalence_to_lookup() {
        let schema = create_pk_schema();
        let planner = active_planner(&[create_test_batch(&schema, &[1, 2, 3, 4], "v")]);
        let keys = [
            ScalarValue::Int32(Some(2)),
            ScalarValue::Int32(Some(4)),
            ScalarValue::Int32(Some(1)),
        ];
        // Projected batch get == set of single lookups, same schema.
        let proj = vec!["name".to_string()];
        let batch = planner.lookup_many(&keys, Some(&proj)).await.unwrap();
        let batch_schema = batch.schema();
        let names: Vec<&str> = batch_schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["name", "id"]); // pk always appended
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(sorted_ids(&batch), vec![1, 2, 4]);
    }

    #[tokio::test]
    async fn test_plan_point_lookup_executes() {
        use futures::TryStreamExt;
        let schema = create_pk_schema();
        let planner = active_planner(&[create_test_batch(&schema, &[10, 20, 30], "v")]);
        let plan = planner
            .plan_point_lookup(
                &[ScalarValue::Int32(Some(10)), ScalarValue::Int32(Some(30))],
                None,
            )
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 2);
    }

    #[tokio::test]
    async fn test_lookup_against_from_specs_built_index() {
        // An index built as a writer builds it answers through the key index.
        use crate::dataset::mem_wal::index::{IndexStore, MemIndexSpec};
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};

        let schema = create_pk_schema();
        let batch = create_test_batch(&schema, &[10, 20, 30], "v");
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        let mut index_store = IndexStore::from_specs(
            &[MemIndexSpec::btree("id_idx", 0, "id")],
            &lance_schema,
            1000,
            100,
        )
        .unwrap();
        index_store.enable_pk_index(&[("id".to_string(), 0)]);
        let (idx, row_offset, _) = batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, row_offset, Some(idx))
            .unwrap();

        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(index_store),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let row = planner
            .lookup(&[ScalarValue::Int32(Some(20))], None)
            .await
            .unwrap()
            .expect("the key index finds the row");
        assert_eq!(id_at(&row), 20);
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(99))], None)
                .await
                .unwrap()
                .is_none(),
            "absent key must miss"
        );
    }

    // ----- tombstone (delete) point-lookup tests -----

    /// Memtable schema = base (`id`, `name`) + the `_tombstone` marker.
    fn pk_ts_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);
        Arc::new(ArrowSchema::new(vec![
            id,
            Field::new("name", DataType::Utf8, true),
            Field::new(TOMBSTONE, DataType::Boolean, false),
        ]))
    }

    fn ts_real(schema: &Arc<ArrowSchema>, ids: &[i32], prefix: &str) -> RecordBatch {
        let names: Vec<String> = ids.iter().map(|i| format!("{}_{}", prefix, i)).collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from(names)),
                Arc::new(arrow_array::BooleanArray::from(vec![false; ids.len()])),
            ],
        )
        .unwrap()
    }

    fn ts_tomb(schema: &Arc<ArrowSchema>, ids: &[i32]) -> RecordBatch {
        let names: Vec<Option<String>> = ids.iter().map(|_| None).collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(StringArray::from(names)),
                Arc::new(arrow_array::BooleanArray::from(vec![true; ids.len()])),
            ],
        )
        .unwrap()
    }

    /// Active-only planner whose memtable carries `_tombstone`; the planner's
    /// base schema stays tombstone-free (as the base table is in production).
    fn active_ts_planner(batches: &[RecordBatch]) -> LsmPointLookupPlanner {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let base_schema = create_pk_schema();
        let mem_schema = pk_ts_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let active = active_memtable_ref(&mem_schema, batches, 1);
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active,
                    frozen: vec![],
                },
            );
        LsmPointLookupPlanner::new(collector, vec!["id".to_string()], base_schema).unwrap()
    }

    /// Read the `_tombstone` marker from row 0 of a keep-tombstone result.
    fn tombstone_at(b: &RecordBatch) -> bool {
        let idx = b.schema().index_of(TOMBSTONE).expect("_tombstone column");
        b.column(idx)
            .as_any()
            .downcast_ref::<arrow_array::BooleanArray>()
            .expect("_tombstone is Boolean")
            .value(0)
    }

    #[tokio::test]
    async fn test_lookup_keep_tombstone_returns_deleted_row_with_marker() {
        // The tombstone-preserving variant keeps a deleted key that the filtered
        // `lookup` would drop: id=1 deleted, id=2 live, id=99 absent.
        let schema = pk_ts_schema();
        let planner = active_ts_planner(&[ts_real(&schema, &[1, 2], "v"), ts_tomb(&schema, &[1])]);

        // Deleted key: present with `_tombstone = true` (vs `None` from `lookup`).
        let deleted = planner
            .lookup_keep_tombstone(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap()
            .expect("deleted key kept by lookup_keep_tombstone");
        assert_eq!(id_at(&deleted), 1);
        assert!(
            tombstone_at(&deleted),
            "deleted key carries _tombstone = true"
        );

        // Live key: present with `_tombstone = false`.
        let live = planner
            .lookup_keep_tombstone(&[ScalarValue::Int32(Some(2))], None)
            .await
            .unwrap()
            .expect("live key found");
        assert_eq!(id_at(&live), 2);
        assert!(!tombstone_at(&live), "live key carries _tombstone = false");

        // Absent key: still `None` — no fresh entry at all to distinguish.
        assert!(
            planner
                .lookup_keep_tombstone(&[ScalarValue::Int32(Some(99))], None)
                .await
                .unwrap()
                .is_none(),
            "absent key has no fresh entry"
        );
    }

    #[tokio::test]
    async fn test_lookup_many_keep_tombstone_includes_tombstoned_keys() {
        // Batched variant: the tombstoned key is INCLUDED (carrying its marker),
        // unlike `lookup_many` which omits it. id=2 deleted; 1 and 3 live.
        let schema = pk_ts_schema();
        let planner =
            active_ts_planner(&[ts_real(&schema, &[1, 2, 3], "v"), ts_tomb(&schema, &[2])]);
        let batch = planner
            .lookup_many_keep_tombstone(&int32_keys([1, 2, 3]), None)
            .await
            .unwrap();
        assert_eq!(
            batch.num_rows(),
            3,
            "all three keys kept, including the tombstone"
        );
        // Exactly one row (id=2) is marked deleted.
        let deleted: Vec<i32> = (0..batch.num_rows())
            .map(|r| batch.slice(r, 1))
            .filter(tombstone_at)
            .map(|b| id_at(&b))
            .collect();
        assert_eq!(deleted, vec![2], "only id=2 is marked deleted");
    }

    #[tokio::test]
    async fn test_lookup_tombstone_within_active_not_found() {
        // Fast path: id=1 written then tombstoned (newer); id=2 is a control.
        let schema = pk_ts_schema();
        let planner = active_ts_planner(&[ts_real(&schema, &[1, 2], "v"), ts_tomb(&schema, &[1])]);

        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(1))], None)
                .await
                .unwrap()
                .is_none(),
            "deleted key must resolve to not-found, not the older real row"
        );
        let row = planner
            .lookup(&[ScalarValue::Int32(Some(2))], None)
            .await
            .unwrap()
            .expect("untouched key still found");
        assert_eq!(id_at(&row), 2);
    }

    #[tokio::test]
    async fn test_lookup_tombstone_then_reinsert() {
        // delete then re-insert the same key → the re-insert is newest.
        let schema = pk_ts_schema();
        let planner = active_ts_planner(&[
            ts_real(&schema, &[1], "old"),
            ts_tomb(&schema, &[1]),
            ts_real(&schema, &[1], "new"),
        ]);
        let row = planner
            .lookup(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap()
            .expect("re-inserted key must be found");
        assert_eq!(name_at(&row), "new_1");
    }

    #[tokio::test]
    async fn test_lookup_tombstone_of_absent_key_is_noop() {
        // Deleting a key that never existed is a no-op miss.
        let schema = pk_ts_schema();
        let planner = active_ts_planner(&[ts_real(&schema, &[1], "v"), ts_tomb(&schema, &[99])]);
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(99))], None)
                .await
                .unwrap()
                .is_none()
        );
        let row = planner
            .lookup(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap()
            .expect("unrelated key unaffected");
        assert_eq!(id_at(&row), 1);
    }

    #[tokio::test]
    async fn test_lookup_tombstone_plan_path_resurrection_guard() {
        // Force the plan path (project a system column) so the after-coalesce
        // filter — not the fast-path short-circuit — must drop the tombstone.
        // Real row lives in base; the newer active arm holds only its tombstone.
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let base_schema = create_pk_schema();
        let mem_schema = pk_ts_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &[1, 2], "base")],
            )
            .await,
        );
        let active = active_memtable_ref(&mem_schema, &[ts_tomb(&mem_schema, &[1])], 2);
        let collector = LsmDataSourceCollector::new(base, vec![]).with_in_memory_memtables(
            Uuid::new_v4(),
            InMemoryMemTables {
                active,
                frozen: vec![],
            },
        );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], base_schema).unwrap();

        let proj = vec!["id".to_string(), "_rowid".to_string()];
        assert!(
            planner
                .lookup(&[ScalarValue::Int32(Some(1))], Some(&proj))
                .await
                .unwrap()
                .is_none(),
            "plan path must not fall through to the base row for a deleted key"
        );
        let row = planner
            .lookup(&[ScalarValue::Int32(Some(2))], Some(&proj))
            .await
            .unwrap()
            .expect("untouched base row found");
        assert_eq!(id_at(&row), 2);
    }

    #[tokio::test]
    async fn test_lookup_many_skips_tombstoned_keys() {
        // Batched lookup: a tombstoned key is omitted, others resolved.
        let schema = pk_ts_schema();
        let planner =
            active_ts_planner(&[ts_real(&schema, &[1, 2, 3], "v"), ts_tomb(&schema, &[2])]);
        let keys = [
            ScalarValue::Int32(Some(1)),
            ScalarValue::Int32(Some(2)),
            ScalarValue::Int32(Some(3)),
        ];
        let batch = planner.lookup_many(&keys, None).await.unwrap();
        assert_eq!(batch.num_rows(), 2, "the tombstoned key is omitted");
        assert_eq!(sorted_ids(&batch), vec![1, 3]);
    }

    /// A lookup projecting a nested field still finds the row after an
    /// unrelated column is added.
    #[tokio::test]
    async fn a_nested_point_lookup_survives_an_unrelated_column_add() {
        let stored_schema = create_nested_schema();
        let mut fields = stored_schema.fields().to_vec();
        fields.push(Arc::new(Field::new("extra", DataType::Int64, true)));
        let evolved_schema = Arc::new(ArrowSchema::new(fields));
        for table_schema in [stored_schema.clone(), evolved_schema] {
            let active = active_memtable_ref(
                &stored_schema,
                &[create_nested_batch(&stored_schema, &[1])],
                1,
            );
            let collector =
                LsmDataSourceCollector::without_base_table("memory://".to_string(), vec![])
                    .with_in_memory_memtables(
                        Uuid::new_v4(),
                        crate::dataset::mem_wal::scanner::collector::InMemoryMemTables {
                            active,
                            frozen: vec![],
                        },
                    );
            let planner =
                LsmPointLookupPlanner::new(collector, vec!["id".to_string()], table_schema)
                    .unwrap();
            let row = planner
                .lookup(
                    &[ScalarValue::Int32(Some(1))],
                    Some(&["meta.a".to_string()]),
                )
                .await
                .expect("an unrelated added column must preserve a nested point lookup")
                .expect("the row is still present");
            assert_eq!(meta_children(&row), vec!["a"]);
            assert_eq!(id_at(&row), 1);
            let meta = row.column_by_name("meta").unwrap().as_struct();
            assert_eq!(
                meta.column_by_name("a")
                    .unwrap()
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .value(0),
                10,
            );
        }
    }

    /// Struct children selected out of declaration order come back in the
    /// selected order, so no child gets another child's values.
    #[tokio::test]
    async fn a_nested_projection_keeps_selection_order() {
        let stored_schema = create_nested_schema();
        let mut fields = stored_schema.fields().to_vec();
        fields.push(Arc::new(Field::new("extra", DataType::Int64, true)));
        let evolved_schema = Arc::new(ArrowSchema::new(fields));
        for table_schema in [stored_schema.clone(), evolved_schema] {
            let active = active_memtable_ref(
                &stored_schema,
                &[create_nested_batch(&stored_schema, &[1])],
                1,
            );
            let collector =
                LsmDataSourceCollector::without_base_table("memory://".to_string(), vec![])
                    .with_in_memory_memtables(
                        Uuid::new_v4(),
                        crate::dataset::mem_wal::scanner::collector::InMemoryMemTables {
                            active,
                            frozen: vec![],
                        },
                    );
            let planner =
                LsmPointLookupPlanner::new(collector, vec!["id".to_string()], table_schema)
                    .unwrap();
            let row = planner
                .lookup(
                    &[ScalarValue::Int32(Some(1))],
                    Some(&["meta.b".to_string(), "meta.a".to_string()]),
                )
                .await
                .expect("a reversed nested selection still resolves")
                .expect("the row is still present");
            assert_eq!(
                meta_children(&row),
                vec!["b", "a"],
                "the output follows the selection, not the declaration"
            );
        }
    }

    /// Where the planned lookup reads the key from.
    #[derive(Clone, Copy, Debug)]
    enum NestedArm {
        Base,
        SsTable,
        ActiveMemTable,
    }

    /// The planned lookup (not the in-memory fast path) narrows a struct the
    /// way the fast path does, from whichever source holds the key. A WAL shard
    /// sends a nested selection as its leaf paths, so `meta` itself is never
    /// named.
    #[rstest]
    #[case::base(NestedArm::Base)]
    #[case::sstable(NestedArm::SsTable)]
    #[case::active_memtable(NestedArm::ActiveMemTable)]
    #[tokio::test]
    async fn a_planned_lookup_narrows_a_struct_selected_by_leaf_paths(#[case] arm: NestedArm) {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        use futures::TryStreamExt;

        let schema = create_nested_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let batch = create_nested_batch(&schema, &[1, 2]);
        let collector = match arm {
            NestedArm::Base => {
                let base = Arc::new(create_dataset(&base_uri, vec![batch]).await);
                LsmDataSourceCollector::new(base, vec![])
            }
            NestedArm::SsTable => {
                let shard_id = Uuid::new_v4();
                let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
                create_dataset(&gen1_uri, vec![batch]).await;
                let shard = ShardSnapshot::new(shard_id)
                    .with_current_generation(2)
                    .with_sstable(1, "gen_1".to_string());
                LsmDataSourceCollector::without_base_table(base_uri, vec![shard])
            }
            NestedArm::ActiveMemTable => {
                LsmDataSourceCollector::without_base_table(base_uri, vec![])
                    .with_in_memory_memtables(
                        Uuid::new_v4(),
                        InMemoryMemTables {
                            active: active_memtable_ref(&schema, &[batch], 1),
                            frozen: vec![],
                        },
                    )
            }
        };
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema).unwrap();

        let projection = ["id", "meta.b", "meta.a"].map(String::from);
        let plan = planner
            .plan_lookup(&[ScalarValue::Int32(Some(2))], Some(&projection))
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rows: Vec<&RecordBatch> = batches.iter().filter(|b| b.num_rows() > 0).collect();
        assert_eq!(rows.len(), 1, "expected exactly one row for pk=2");
        let row = rows[0];

        assert_eq!(id_at(row), 2);
        assert_eq!(meta_children(row), vec!["b", "a"]);
        let meta = row.column_by_name("meta").unwrap().as_struct();
        assert_eq!(
            meta.column_by_name("a")
                .unwrap()
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            20
        );
        assert_eq!(
            meta.column_by_name("b")
                .unwrap()
                .as_string::<i32>()
                .value(0),
            "b_2"
        );
    }

    /// The newest version of key `id` in a keep-tombstone result, as
    /// `(name, _tombstone)`; `None` when the key is absent.
    fn version_of(batch: &RecordBatch, id: i32) -> Option<(Option<String>, bool)> {
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>();
        let names = batch.column_by_name("name").unwrap().as_string::<i32>();
        let rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&r| ids.value(r) == id)
            .collect();
        assert!(rows.len() <= 1, "key {id} appears {} times", rows.len());
        rows.first().map(|&r| {
            let name = names.is_valid(r).then(|| names.value(r).to_string());
            (name, tombstone_at(&batch.slice(r, 1)))
        })
    }

    /// Base table, two SSTables and two in-memory memtables, each newer one
    /// shadowing some keys of the older ones:
    ///
    /// | key | base | gen 1 | gen 2 | frozen gen 3 | active gen 4 | newest |
    /// | --- | --- | --- | --- | --- | --- | --- |
    /// | 1 | base | | | | | base |
    /// | 2 | base | g1 | | | | g1 |
    /// | 3 | base | tombstone | | g3 | | g3 |
    /// | 4 | base | | tombstone | | | tombstone |
    /// | 5 | base | | g2 | | tombstone | tombstone |
    /// | 6 | base | | | g3 | g4a then g4b | g4b |
    /// | 7 | | g1 | | | | g1 |
    /// | 8 | | | | | tombstone | tombstone |
    /// | 9 | | | | | | absent |
    /// | 10 | | | g2b then g2a | | | g2b |
    async fn layered_ts_planner() -> (tempfile::TempDir, LsmPointLookupPlanner) {
        use crate::dataset::mem_wal::scanner::collector::InMemoryMemTables;
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base_schema = create_pk_schema();
        let ts = pk_ts_schema();
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &[1, 2, 3, 4, 5, 6], "base")],
            )
            .await,
        );
        let shard_id = Uuid::new_v4();
        let gen_uri = |g: u64| format!("{}/_mem_wal/{}/gen_{}", base_uri, shard_id, g);
        create_dataset(
            &gen_uri(1),
            vec![ts_real(&ts, &[2, 7], "g1"), ts_tomb(&ts, &[3])],
        )
        .await;
        create_dataset(
            &gen_uri(2),
            // A flush writes newest first and keeps every version.
            vec![
                ts_real(&ts, &[10], "g2b"),
                ts_real(&ts, &[10], "g2a"),
                ts_real(&ts, &[5], "g2"),
                ts_tomb(&ts, &[4]),
            ],
        )
        .await;
        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(4)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());
        let frozen = active_memtable_ref(&ts, &[ts_real(&ts, &[3, 6], "g3")], 3);
        let active = active_memtable_ref(
            &ts,
            &[
                ts_tomb(&ts, &[5, 8]),
                ts_real(&ts, &[6], "g4a"),
                ts_real(&ts, &[6], "g4b"),
            ],
            4,
        );
        let collector = LsmDataSourceCollector::new(base, vec![shard]).with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active,
                frozen: vec![frozen],
            },
        );
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], base_schema).unwrap();
        (temp, planner)
    }

    fn int32_keys(ids: impl IntoIterator<Item = i32>) -> Vec<Vec<ScalarValue>> {
        ids.into_iter()
            .map(|i| vec![ScalarValue::Int32(Some(i))])
            .collect()
    }

    #[tokio::test]
    async fn test_lookup_many_keep_tombstone_newest_source_wins() {
        let (_temp, planner) = layered_ts_planner().await;

        // Keys 2 and 6 twice: a repeated key comes back once. A null key
        // matches nothing.
        let mut keys = int32_keys([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 6]);
        keys.push(vec![ScalarValue::Int32(None)]);
        let batch = planner
            .lookup_many_keep_tombstone(&keys, None)
            .await
            .unwrap();

        let live = |name: &str| Some((Some(name.to_string()), false));
        let deleted = || Some((None, true));
        let expected = [
            (1, live("base_1")),
            (2, live("g1_2")),  // gen 1 shadows base
            (3, live("g3_3")),  // re-insert shadows tombstone
            (4, deleted()),     // tombstone shadows base
            (5, deleted()),     // tombstone shadows gen 2
            (6, live("g4b_6")), // newest within a memtable
            (7, live("g1_7")),
            (8, deleted()),       // tombstone of a key held nowhere else
            (9, None),            // absent key omitted
            (10, live("g2b_10")), // newest within an SSTable
        ];
        assert_eq!(batch.num_rows(), 9);
        for (id, want) in expected {
            assert_eq!(version_of(&batch, id), want, "key {id}");
            let single = planner
                .lookup_keep_tombstone(&[ScalarValue::Int32(Some(id))], None)
                .await
                .unwrap();
            assert_eq!(
                single.and_then(|b| version_of(&b, id)),
                want,
                "key {id} per key"
            );
        }
    }

    /// `lookup_many` answers the keys no memtable holds with one scan per
    /// on-disk source, leaves out deleted keys, and agrees with
    /// [`LsmPointLookupPlanner::lookup`].
    #[tokio::test]
    async fn test_lookup_many_resolves_on_disk_keys_once_per_source() {
        use std::sync::atomic::Ordering;
        let (_temp, planner) = layered_ts_planner().await;
        let keys: Vec<ScalarValue> = (1..=10).map(|i| ScalarValue::Int32(Some(i))).collect();

        let batch = planner.lookup_many(&keys, None).await.unwrap();
        assert_eq!(planner.source_scans.load(Ordering::Relaxed), 3);
        assert_eq!(sorted_ids(&batch), vec![1, 2, 3, 6, 7, 10]);

        for id in 1..=10 {
            let single = planner
                .lookup(&[ScalarValue::Int32(Some(id))], None)
                .await
                .unwrap();
            let many = (0..batch.num_rows())
                .map(|r| batch.slice(r, 1))
                .find(|row| id_at(row) == id);
            assert_eq!(
                many.as_ref().map(name_at),
                single.as_ref().map(name_at),
                "key {id}"
            );
        }
    }

    /// Batched lookup probes the SSTable PK sidecar instead of scanning the
    /// generation, reading only the fragments holding matched rows. Asserted
    /// through the cached SSTable dataset's own IO stats: the URI pre-opened
    /// into the cache must match the path the planner resolves.
    #[tokio::test]
    async fn test_lookup_many_sstable_probes_pk_sidecar_without_full_scan() {
        use crate::dataset::mem_wal::scanner::sstable_cache::SsTableCache;
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use futures::TryStreamExt;

        const ROWS: i32 = 256;
        const FRAGMENT_ROWS: usize = 32;
        const DIM: i32 = 1024;

        let id_metadata = HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_metadata),
            Field::new(
                "payload",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
                false,
            ),
        ]));
        let ids: Vec<i32> = (0..ROWS).collect();
        let mut vb = FixedSizeListBuilder::with_capacity(
            Float32Builder::with_capacity((ROWS * DIM) as usize),
            DIM,
            ROWS as usize,
        );
        for id in &ids {
            for d in 0..DIM {
                // Noisy values so page compression cannot shrink the payload
                // enough to blur the read-bytes signal.
                vb.values()
                    .append_value((id * 7919 + d * 104729).rem_euclid(65521) as f32 / 65521.0);
            }
            vb.append(true);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), Arc::new(vb.finish())],
        )
        .unwrap();

        let temp = tempfile::tempdir().unwrap();
        let base_uri = temp.path().to_str().unwrap().to_string();
        let shard_id = Uuid::new_v4();
        let sstable_uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_1");
        let reader = RecordBatchIterator::new([Ok(batch.clone())], schema.clone());
        let dataset = Dataset::write(
            reader,
            &sstable_uri,
            Some(WriteParams {
                max_rows_per_file: FRAGMENT_ROWS,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), ROWS as usize / FRAGMENT_ROWS);
        super::super::block_list::write_pk_sidecar(&sstable_uri, &[batch], &["id"])
            .await
            .unwrap();

        // Resolve the SSTable path exactly as the planner does so the cache hit
        // shares the same dataset handle (and its IO tracker).
        let resolved =
            crate::dataset::mem_wal::util::sstable_uri(&base_uri, "", &shard_id, "gen_1");
        assert_eq!(resolved, sstable_uri);
        let cache = Arc::new(SsTableCache::new(16));
        let sstable_ds = cache.get_or_open(&resolved, None, None).await.unwrap();

        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri.clone(), vec![shard]);
        let planner = LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone())
            .unwrap()
            .with_sstable_cache(cache.clone());

        let store = &sstable_ds.table_state.storage;
        // Baseline: a full scan of the generation reads every fragment.
        let mut scanner = sstable_ds.scan();
        scanner.project(&["id", "payload"]).unwrap();
        let scanned: usize = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(scanned, ROWS as usize);
        let scan_stats = store.io_stats_incremental();
        assert!(scan_stats.read_bytes > 0, "baseline scan must read data");

        let keys: Vec<ScalarValue> = [1, 7, 15, 31]
            .into_iter()
            .map(|id| ScalarValue::Int32(Some(id)))
            .collect();
        let batch = planner.lookup_many(&keys, None).await.unwrap();
        assert_eq!(sorted_ids(&batch), vec![1, 7, 15, 31]);
        let lookup_stats = store.io_stats_incremental();

        // Four keys in the first fragment: only that fragment's pages and the
        // PK sidecar are read, far less than the full generation.
        assert!(
            lookup_stats.read_bytes > 0,
            "lookup must read through the shared SSTable store"
        );
        assert!(
            lookup_stats.read_bytes * 4 < scan_stats.read_bytes,
            "lookup_many read {} bytes vs {} for a full scan; it must probe \
             the PK sidecar instead of scanning every fragment",
            lookup_stats.read_bytes,
            scan_stats.read_bytes,
        );

        // The SQL `IN (...)` entry point must route through the same sidecar.
        use crate::dataset::mem_wal::scanner::LsmScanner;
        let _ = store.io_stats_incremental();
        let scanner_shard = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let scanner = LsmScanner::without_base_table(
            schema.clone(),
            base_uri,
            vec![scanner_shard],
            vec!["id".to_string()],
        )
        .with_sstable_cache(cache.clone())
        .filter("id IN (1, 7, 15, 31)")
        .unwrap();
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut got = Vec::new();
        for batch in &batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<arrow_array::types::Int32Type>();
            got.extend(ids.iter().flatten());
        }
        got.sort_unstable();
        assert_eq!(got, vec![1, 7, 15, 31]);
        let scanner_stats = store.io_stats_incremental();
        assert!(
            scanner_stats.read_bytes > 0,
            "LsmScanner lookup must read through the shared SSTable store"
        );
        assert!(
            scanner_stats.read_bytes * 4 < scan_stats.read_bytes,
            "LsmScanner `IN` lookup read {} bytes vs {} for a full scan",
            scanner_stats.read_bytes,
            scan_stats.read_bytes,
        );
    }

    /// Batched lookup walks fragments in physical order, skips DV-deleted rows,
    /// returns the same physical-first live row per key as single-key lookup,
    /// and fills schema-evolved columns with NULLs.
    #[tokio::test]
    async fn test_lookup_many_sstable_multi_fragment_matches_per_key() {
        let stored_schema = create_pk_schema();
        // Flush writes forward insert order (larger offset is newer) and its
        // deletion vector masks superseded earlier offsets: `old_1` (offset 1)
        // is deleted while `new_1` (offset 4, next fragment) stays live. id=2
        // has two live copies in this synthetic un-deduped data; both lookup
        // paths pick the physical-first row `first_live_2`.
        let batch = RecordBatch::try_new(
            create_pk_schema(),
            vec![
                Arc::new(Int32Array::from(vec![2, 1, 2, 3, 1, 4])),
                Arc::new(StringArray::from(vec![
                    Some("first_live_2"),
                    Some("old_1"),
                    Some("second_live_2"),
                    Some("gone_3"),
                    Some("new_1"),
                    Some("only_4"),
                ])),
            ],
        )
        .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = temp.path().to_str().unwrap().to_string();
        let shard_id = Uuid::new_v4();
        let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_1");
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            &uri,
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        super::super::block_list::write_pk_sidecar(&uri, std::slice::from_ref(&batch), &["id"])
            .await
            .unwrap();
        dataset
            .delete("name = 'old_1' OR name = 'gone_3'")
            .await
            .unwrap();

        // The table has since gained a column the stored generation lacks.
        let mut fields = stored_schema.fields().to_vec();
        fields.push(Arc::new(Field::new("extra", DataType::Int64, true)));
        let table_schema = Arc::new(ArrowSchema::new(fields));
        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![shard]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], table_schema).unwrap();

        let proj = vec!["name".to_string(), "extra".to_string()];
        let keys: Vec<ScalarValue> = [1, 2, 3, 4, 99, 1, 2]
            .into_iter()
            .map(|id| ScalarValue::Int32(Some(id)))
            .collect();
        let batch = planner.lookup_many(&keys, Some(&proj)).await.unwrap();
        assert_eq!(sorted_ids(&batch), vec![1, 2, 4]);
        // Repeated keys collapse to one probe through the many-key entry point.
        let repeated = planner
            .lookup_many(
                &[ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(1))],
                Some(&proj),
            )
            .await
            .unwrap();
        assert_eq!(sorted_ids(&repeated), vec![1]);
        assert_eq!(
            repeated
                .column_by_name("name")
                .unwrap()
                .as_string::<i32>()
                .value(0),
            "new_1"
        );
        let names = batch.column_by_name("name").unwrap().as_string::<i32>();
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>();
        let extra = batch.column_by_name("extra").unwrap();
        for r in 0..batch.num_rows() {
            let want = match ids.value(r) {
                1 => "new_1",
                2 => "first_live_2",
                4 => "only_4",
                id => panic!("unexpected id {id}"),
            };
            assert_eq!(names.value(r), want);
            assert!(extra.is_null(r), "added column must be NULL");
        }
        for id in [1, 2, 3, 4, 99] {
            let single = planner
                .lookup(&[ScalarValue::Int32(Some(id))], Some(&proj))
                .await
                .unwrap();
            let many_name = (0..batch.num_rows())
                .find(|&r| ids.value(r) == id)
                .map(|r| names.value(r).to_string());
            assert_eq!(
                many_name,
                single.as_ref().map(|b| {
                    b.column_by_name("name")
                        .unwrap()
                        .as_string::<i32>()
                        .value(0)
                        .to_string()
                }),
                "key {id}",
            );
        }

        // Tombstone-preserving variant agrees per key as well (no tombstone
        // rows here, so deleted rows are simply absent).
        let many = planner
            .lookup_many_keep_tombstone(&int32_keys([1, 2, 3, 4, 99, 1, 2]), Some(&proj))
            .await
            .unwrap();
        for id in [1, 2, 3, 4, 99] {
            let single = planner
                .lookup_keep_tombstone(&[ScalarValue::Int32(Some(id))], Some(&proj))
                .await
                .unwrap();
            assert_eq!(
                version_of(&many, id),
                single.as_ref().and_then(|b| version_of(b, id)),
                "key {id}",
            );
        }
    }

    #[tokio::test]
    async fn test_lookup_many_keep_tombstone_scans_each_on_disk_source_once() {
        use std::sync::atomic::Ordering;
        let (_temp, planner) = layered_ts_planner().await;

        // The memtables are probed, not scanned. An absent key keeps every
        // on-disk source in play, so each is scanned once whether the call
        // carries ten keys or a thousand, and once per chunk past a chunk.
        let two_chunks = 2 * ON_DISK_LOOKUP_CHUNK_KEYS as i32;
        for (n, scans) in [(10, 3), (1_000, 3), (two_chunks, 6)] {
            planner.source_scans.store(0, Ordering::Relaxed);
            let batch = planner
                .lookup_many_keep_tombstone(&int32_keys(1..=n), None)
                .await
                .unwrap();
            assert_eq!(batch.num_rows(), 9);
            assert_eq!(
                planner.source_scans.load(Ordering::Relaxed),
                scans,
                "{n} keys"
            );
        }

        // Keys the memtables resolve, including one with several versions,
        // read nothing on disk; a null key never keeps a source in play.
        planner.source_scans.store(0, Ordering::Relaxed);
        let mut keys = int32_keys([5, 6, 8]);
        keys.push(vec![ScalarValue::Int32(None)]);
        let batch = planner
            .lookup_many_keep_tombstone(&keys, None)
            .await
            .unwrap();
        assert_eq!(planner.source_scans.load(Ordering::Relaxed), 0);
        assert_eq!(
            version_of(&batch, 6),
            Some((Some("g4b_6".to_string()), false))
        );

        // Keys gen 2 resolves leave gen 1 and the base unread.
        planner.source_scans.store(0, Ordering::Relaxed);
        planner
            .lookup_many_keep_tombstone(&int32_keys([4, 10]), None)
            .await
            .unwrap();
        assert_eq!(planner.source_scans.load(Ordering::Relaxed), 1);

        // Gen 2's bloom filter rules out 7 and 9, so only gen 1 and the base are read.
        let mut bloom = Sbbf::with_ndv_fpp(100, 0.01).unwrap();
        for id in [4, 5, 10] {
            bloom.insert_hash(compute_pk_hash_from_scalars(&[ScalarValue::Int32(Some(
                id,
            ))]));
        }
        let planner = planner.with_bloom_filter(2, Arc::new(bloom));
        planner.source_scans.store(0, Ordering::Relaxed);
        let batch = planner
            .lookup_many_keep_tombstone(&int32_keys([7, 9]), None)
            .await
            .unwrap();
        assert_eq!(planner.source_scans.load(Ordering::Relaxed), 2);
        assert_eq!(sorted_ids(&batch), vec![7]);
    }

    #[tokio::test]
    async fn test_lookup_many_keys_of_another_type_resolve_per_key() {
        // A key of another type than the key column is coerced per key as a
        // single lookup would: 1.9 matches no Int32 key, an out-of-range Int64
        // matches nothing rather than erroring, and Int64 6 finds the active
        // memtable's version, not the base table's.
        let (_temp, planner) = layered_ts_planner().await;
        let keys = [
            ScalarValue::Float64(Some(1.9)),
            ScalarValue::Int64(Some(i64::MAX)),
            ScalarValue::Int32(Some(2)),
            ScalarValue::Int64(Some(6)),
        ];
        let batch = planner.lookup_many(&keys, None).await.unwrap();
        assert_eq!(sorted_ids(&batch), vec![2, 6]);
        assert!((0..batch.num_rows()).any(|r| name_at(&batch.slice(r, 1)) == "g4b_6"));

        let keys: Vec<Vec<ScalarValue>> = keys.into_iter().map(|k| vec![k]).collect();
        let batch = planner
            .lookup_many_keep_tombstone(&keys, None)
            .await
            .unwrap();
        assert_eq!(sorted_ids(&batch), vec![2, 6]);
        assert_eq!(
            version_of(&batch, 6),
            Some((Some("g4b_6".to_string()), false))
        );
    }

    #[rstest]
    #[case::lowercase("a", "b")]
    #[case::mixed_case("RegionId", "UserId")]
    #[tokio::test]
    async fn test_lookup_many_keep_tombstone_composite_key_matches_whole_key(
        #[case] first: &str,
        #[case] second: &str,
    ) {
        let mut pk = HashMap::new();
        pk.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(first, DataType::Int32, false).with_metadata(pk.clone()),
            Field::new(second, DataType::Int32, false).with_metadata(pk),
            Field::new("name", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
                Arc::new(Int32Array::from(vec![1, 2, 1, 2])),
                Arc::new(StringArray::from(vec!["11", "12", "21", "22"])),
            ],
        )
        .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(create_dataset(&base_uri, vec![batch]).await);
        let planner = LsmPointLookupPlanner::new(
            LsmDataSourceCollector::new(base, vec![]),
            vec![first.to_string(), second.to_string()],
            schema,
        )
        .unwrap();
        let keys = vec![
            vec![ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(1))],
            vec![ScalarValue::Int32(Some(2)), ScalarValue::Int32(Some(2))],
            vec![ScalarValue::Int32(Some(3)), ScalarValue::Int32(Some(1))],
        ];
        let out = planner
            .lookup_many_keep_tombstone(&keys, None)
            .await
            .unwrap();
        let names = out.column_by_name("name").unwrap().as_string::<i32>();
        let mut got: Vec<&str> = (0..out.num_rows()).map(|r| names.value(r)).collect();
        got.sort_unstable();
        assert_eq!(got, vec!["11", "22"]);
    }

    /// `userid` holds other rows' keys, so a lookup that lowercases the key
    /// name `UserId` returns another row.
    #[rstest]
    #[case::key_of_first_row(1, &[1])]
    #[case::key_of_second_row(2, &[2])]
    #[case::key_not_in_other_column(3, &[3])]
    #[case::only_in_other_column(9, &[])]
    #[tokio::test]
    async fn test_plan_lookup_with_column_named_like_the_key(
        #[case] key: i32,
        #[case] expected: &[i32],
    ) {
        let pk = HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("UserId", DataType::Int32, false).with_metadata(pk),
            Field::new("userid", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![2, 1, 9])),
            ],
        )
        .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(create_dataset(&base_uri, vec![batch]).await);
        let planner = LsmPointLookupPlanner::new(
            LsmDataSourceCollector::new(base, vec![]),
            vec!["UserId".to_string()],
            schema,
        )
        .unwrap();
        let plan = planner
            .plan_lookup(&[ScalarValue::Int32(Some(key))], None)
            .await
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx())
            .await
            .unwrap();
        let found: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch["UserId"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(found, expected);
    }

    fn assert_future_send<F: std::future::Future + Send>(_: &F) {}

    fn bloom_for(ids: &[i32]) -> Arc<Sbbf> {
        let mut bloom = Sbbf::with_ndv_fpp(100, 0.01).unwrap();
        for &id in ids {
            bloom.insert_hash(compute_pk_hash_from_scalars(&[ScalarValue::Int32(Some(
                id,
            ))]));
        }
        Arc::new(bloom)
    }

    fn file_base_uri(temp: &tempfile::TempDir) -> String {
        url::Url::from_directory_path(temp.path())
            .unwrap()
            .to_string()
            .trim_end_matches('/')
            .to_string()
    }

    #[tokio::test]
    async fn test_point_lookup_futures_are_send() {
        let (_temp, planner) = layered_ts_planner().await;
        let single_keys = [ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(2))];
        let multi_keys = int32_keys([1, 2]);
        assert_future_send(&planner.lookup_many(&single_keys, None));
        assert_future_send(&planner.lookup_many_keep_tombstone(&multi_keys, None));
        assert_future_send(&planner.plan_lookup(&[ScalarValue::Int32(Some(1))], None));
    }

    #[tokio::test]
    async fn test_lookup_many_overlaps_bloom_sstables_and_caps_io() {
        use std::sync::atomic::Ordering;
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", file_base_uri(&temp));
        let schema = create_pk_schema();
        let base = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[100], "base")]).await,
        );
        let shard_id = Uuid::new_v4();
        let mut shard = ShardSnapshot::new(shard_id).with_current_generation(5);
        for g in 1..=4i32 {
            let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_{g}");
            create_dataset(
                &uri,
                vec![create_test_batch(&schema, &[g], &format!("g{g}"))],
            )
            .await;
            shard = shard.with_sstable(g as u64, format!("gen_{g}"));
        }

        let (params, peak) = SsTablePointLookupExec::concurrency_probe("_pk_index", 2, 2);
        let collector = LsmDataSourceCollector::new(base.clone(), vec![shard.clone()]);
        let planner = LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone())
            .unwrap()
            .with_store_params(params)
            .with_bloom_filters((1..=4i32).map(|g| (g as u64, bloom_for(&[g]))));
        let keys: Vec<ScalarValue> = (1..=4).map(|i| ScalarValue::Int32(Some(i))).collect();
        let batch = planner.lookup_many(&keys, None).await.unwrap();
        assert_eq!(sorted_ids(&batch), vec![1, 2, 3, 4]);
        let peak_val = peak.load(Ordering::SeqCst);
        assert!(peak_val >= 2, "expected SSTable overlap, peak={peak_val}");
        assert!(peak_val <= 2);

        // Fail-closed io_cap = 1 on an invalid SSTable URI paired with BaseTable.
        let bad = LsmDataSource::SsTable {
            shard_id,
            generation: super::super::data_source::LsmGeneration::from(99),
            path: "not-a-valid-uri://[".to_string(),
        };
        let base_src = LsmDataSource::BaseTable { dataset: base };
        assert_eq!(planner.source_io_cap(&[&bad, &base_src]).await, 1);

        // io_parallelism = 1 keeps peak == 1.
        let (params_one, peak_one) = SsTablePointLookupExec::concurrency_probe("_pk_index", 0, 1);
        let planner_one = planner.with_store_params(params_one);
        let batch = planner_one.lookup_many(&keys, None).await.unwrap();
        assert_eq!(sorted_ids(&batch), vec![1, 2, 3, 4]);
        assert_eq!(peak_one.load(Ordering::SeqCst), 1);

        // plan_lookup_coalesced also overlaps SSTable plan builds newest-first.
        let (plan_params, plan_peak) =
            SsTablePointLookupExec::concurrency_probe("_versions/", 2, 2);
        let collector2 = LsmDataSourceCollector::without_base_table(base_uri, vec![shard]);
        let planner2 = LsmPointLookupPlanner::new(collector2, vec!["id".to_string()], schema)
            .unwrap()
            .with_store_params(plan_params)
            .with_bloom_filters((1..=4i32).map(|g| (g as u64, bloom_for(&[g]))));
        let plan = planner2
            .plan_lookup(&[ScalarValue::Int32(Some(2))], None)
            .await
            .unwrap();
        let display = displayable(plan.as_ref()).indent(true).to_string();
        assert!(display.contains("CoalesceFirstExec"), "{display}");
        let p = plan_peak.load(Ordering::SeqCst);
        assert!(p >= 2, "expected plan_lookup overlap, peak={p}");
        assert!(p <= 2);
    }

    #[tokio::test]
    async fn test_lookup_many_bloom_wave_reuses_warm_pk_index_state_cache() {
        use std::sync::atomic::Ordering;

        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", file_base_uri(&temp));
        let schema = create_pk_schema();
        let base = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[100], "base")]).await,
        );
        let shard_id = Uuid::new_v4();
        let mut shard = ShardSnapshot::new(shard_id).with_current_generation(3);
        for g in 1..=2i32 {
            let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_{g}");
            create_dataset(
                &uri,
                vec![create_test_batch(&schema, &[g], &format!("g{g}"))],
            )
            .await;
            shard = shard.with_sstable(g as u64, format!("gen_{g}"));
        }

        let session = Arc::new(Session::default());
        let keys = vec![ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(2))];
        let make_planner = |store_params| {
            let collector = LsmDataSourceCollector::new(base.clone(), vec![shard.clone()]);
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema.clone())
                .unwrap()
                .with_session(session.clone())
                .with_store_params(store_params)
                .with_bloom_filters((1..=2i32).map(|g| (g as u64, bloom_for(&[g]))))
        };

        // Multi-source wave supplies a cap even when io_parallelism = 1.
        // Reuse one probe across cold and warm runs so reads issued through
        // any cached reader holding the cold store remain observable.
        let (store_params, peak, total) =
            SsTablePointLookupExec::concurrency_total_requests_probe("_pk_index", 1);
        let cold_batch = make_planner(store_params.clone())
            .lookup_many(&keys, None)
            .await
            .unwrap();
        assert_eq!(sorted_ids(&cold_batch), vec![1, 2]);
        let after_cold = total.load(Ordering::SeqCst);
        assert!(
            after_cold >= 2,
            "expected cold _pk_index reads across both generations"
        );
        assert!(
            peak.load(Ordering::SeqCst) <= 1,
            "expected cold _pk_index concurrency <= 1"
        );

        let warm_batch = make_planner(store_params)
            .lookup_many(&keys, None)
            .await
            .unwrap();
        assert_eq!(sorted_ids(&warm_batch), vec![1, 2]);
        assert_eq!(
            total.load(Ordering::SeqCst) - after_cold,
            0,
            "warm Bloom wave lookup must issue 0 _pk_index reads"
        );
    }

    #[tokio::test]
    async fn test_lookup_many_wide_wave_respects_store_request_budget() {
        use arrow_schema::{DataType, Field};
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", file_base_uri(&temp));
        let pk_meta = HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]);
        let mut fields = vec![Field::new("id", DataType::Int32, false).with_metadata(pk_meta)];
        for i in 0..8 {
            fields.push(Field::new(format!("c{i}"), DataType::Utf8, true));
        }
        let arrow_schema = Arc::new(arrow_schema::Schema::new(fields));

        let make_batch = |ids: &[i32], tag: &str| {
            let mut cols: Vec<Arc<dyn arrow_array::Array>> =
                vec![Arc::new(Int32Array::from(ids.to_vec()))];
            for i in 0..8 {
                let vals: Vec<String> = ids.iter().map(|r| format!("{tag}_c{i}_r{r}")).collect();
                cols.push(Arc::new(StringArray::from(vals)));
            }
            RecordBatch::try_new(arrow_schema.clone(), cols).unwrap()
        };

        let base = Arc::new(create_dataset(&base_uri, vec![make_batch(&[1000], "base")]).await);
        let shard_id = Uuid::new_v4();
        let mut shard = ShardSnapshot::new(shard_id).with_current_generation(4);
        let mut blooms = Vec::new();
        let mut all_ids = Vec::new();
        for g in 1..=2i32 {
            let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_{g}");
            let ids = [g * 10 + 1, g * 10 + 2, g * 10 + 3, g * 10 + 4];
            all_ids.extend_from_slice(&ids);
            let batch = make_batch(&ids, &format!("g{g}"));
            let reader =
                arrow_array::RecordBatchIterator::new([Ok(batch.clone())], arrow_schema.clone());
            let ds = Dataset::write(
                reader,
                &uri,
                Some(crate::dataset::WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            assert_eq!(ds.get_fragments().len(), 2);
            super::super::block_list::write_pk_sidecar(&uri, &[batch], &["id"])
                .await
                .unwrap();
            shard = shard.with_sstable(g as u64, format!("gen_{g}"));
            blooms.push((g as u64, bloom_for(&ids)));
        }
        all_ids.sort();

        let keys: Vec<ScalarValue> = all_ids
            .iter()
            .map(|&i| ScalarValue::Int32(Some(i)))
            .collect();
        for io_cap in [2usize, 3usize] {
            let (params, peak_gens, peak_requests) =
                SsTablePointLookupExec::concurrency_requests_probe(
                    "/data/",
                    Some("/data/"),
                    2,
                    Duration::from_millis(25),
                    io_cap,
                );
            let collector = LsmDataSourceCollector::new(base.clone(), vec![shard.clone()]);
            let planner =
                LsmPointLookupPlanner::new(collector, vec!["id".to_string()], arrow_schema.clone())
                    .unwrap()
                    .with_store_params(params)
                    .with_bloom_filters(blooms.clone());
            let batch = planner.lookup_many(&keys, None).await.unwrap();
            assert_eq!(sorted_ids(&batch), all_ids);
            let peak_g = peak_gens.load(Ordering::SeqCst);
            let peak = peak_requests.load(Ordering::SeqCst);
            assert!(
                peak <= io_cap,
                "io_cap={io_cap}: cross-generation wide wave exceeded request budget: peak_requests={peak}"
            );
            assert!(
                peak_g >= 2,
                "io_cap={io_cap}: expected genuine overlap across distinct generations: peak_gens={peak_g}"
            );
        }
    }

    #[rstest]
    #[case::live(false, Some((Some("g2_1".to_string()), false)), true, 3)]
    #[case::tombstone(true, Some((None, true)), false, 3)]
    #[case::double_fp_promotes_older(false, Some((Some("g1_1".to_string()), false)), true, 3)]
    #[case::gen3_resolves_skips_gen2(false, Some((Some("g3_1".to_string()), false)), true, 2)]
    #[tokio::test]
    async fn test_lookup_many_deferred_shadowing_counterexample(
        #[case] gen2_tombstone: bool,
        #[case] want_a: Option<(Option<String>, bool)>,
        #[case] a_live: bool,
        #[case] expected_scans: usize,
    ) {
        use std::sync::atomic::Ordering;
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", file_base_uri(&temp));
        let ts = pk_ts_schema();
        let shard_id = Uuid::new_v4();
        let gen_uri = |g: u64| format!("{base_uri}/_mem_wal/{shard_id}/gen_{g}");

        // gen 1 admits {A=1, B=2} (deferred behind the overlap on A=1 at gen 2).
        create_dataset(&gen_uri(1), vec![ts_real(&ts, &[1, 2], "g1")]).await;
        // gen 2 admits {A=1} (deferred behind gen 3 because both admit A=1).
        let gen2_batch = if gen2_tombstone {
            ts_tomb(&ts, &[1])
        } else if matches!(want_a, Some((Some(ref n), _)) if n == "g1_1") {
            ts_real(&ts, &[88], "g2") // FP miss
        } else {
            ts_real(&ts, &[1], "g2")
        };
        create_dataset(&gen_uri(2), vec![gen2_batch]).await;
        // gen 3 admits {A=1} alone in Wave 1: FP miss unless expected_scans == 2.
        let gen3_batch = if expected_scans == 2 {
            ts_real(&ts, &[1], "g3")
        } else {
            ts_real(&ts, &[99], "g3")
        };
        create_dataset(&gen_uri(3), vec![gen3_batch]).await;

        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(4)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string())
            .with_sstable(3, "gen_3".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![shard]);
        let planner =
            LsmPointLookupPlanner::new(collector, vec!["id".to_string()], create_pk_schema())
                .unwrap()
                .with_bloom_filter(3, bloom_for(&[1]))
                .with_bloom_filter(2, bloom_for(&[1]))
                .with_bloom_filter(1, bloom_for(&[1, 2]));

        let kept = planner
            .lookup_many_keep_tombstone(&int32_keys([1, 2]), None)
            .await
            .unwrap();
        assert_eq!(planner.source_scans.load(Ordering::Relaxed), expected_scans);
        assert_eq!(version_of(&kept, 1), want_a);
        assert_eq!(
            version_of(&kept, 2),
            Some((Some("g1_2".to_string()), false))
        );

        planner.source_scans.store(0, Ordering::Relaxed);
        let live = planner
            .lookup_many(
                &[ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(2))],
                None,
            )
            .await
            .unwrap();
        assert_eq!(planner.source_scans.load(Ordering::Relaxed), expected_scans);
        let want_ids = if a_live { vec![1, 2] } else { vec![2] };
        assert_eq!(sorted_ids(&live), want_ids);
    }

    #[tokio::test]
    async fn test_lookup_many_defers_overlapping_older_source_on_resolved_key_error() {
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", file_base_uri(&temp));
        let schema = create_pk_schema();
        let shard_id = Uuid::new_v4();

        // gen 1 stores A=1 in fragment 0 and B=2 in fragment 1; remove
        // fragment 0's data file so reading A from gen 1 would fail.
        let g1_uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_1");
        let g1_batch = create_test_batch(&schema, &[1, 2], "g1");
        let g1_ds = Dataset::write(
            RecordBatchIterator::new([Ok(g1_batch.clone())], schema.clone()),
            &g1_uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        super::super::block_list::write_pk_sidecar(&g1_uri, &[g1_batch], &["id"])
            .await
            .unwrap();
        let frag0_file = &g1_ds.manifest.fragments[0].files[0].path;
        let frag0_path = g1_ds
            .table_state
            .base
            .join("data")
            .join(frag0_file.as_str());
        g1_ds.table_state.storage.delete(&frag0_path).await.unwrap();

        // gen 2 resolves A=1 cleanly.
        let g2_uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_2");
        create_dataset(&g2_uri, vec![create_test_batch(&schema, &[1], "g2")]).await;

        let shard = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![shard]);
        let planner = LsmPointLookupPlanner::new(collector, vec!["id".to_string()], schema)
            .unwrap()
            .with_bloom_filter(2, bloom_for(&[1]))
            .with_bloom_filter(1, bloom_for(&[1, 2]));

        let out = planner
            .lookup_many(
                &[ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(2))],
                None,
            )
            .await
            .unwrap();
        assert_eq!(sorted_ids(&out), vec![1, 2]);
        let g1_name = (0..out.num_rows())
            .map(|r| out.slice(r, 1))
            .find(|r| id_at(r) == 1)
            .map(|r| name_at(&r));
        assert_eq!(g1_name.as_deref(), Some("g2_1"));
    }

    #[test]
    fn test_select_disjoint_wave_stops_at_unbloomed_and_overlap() {
        let pending: HashMap<ScalarValue, u64> = (0..4)
            .map(|i| {
                let k = ScalarValue::Int32(Some(i));
                let h = compute_pk_hash_from_scalars(std::slice::from_ref(&k));
                (k, h)
            })
            .collect();
        let blooms: Vec<Option<&Arc<Sbbf>>> = vec![None; 256];
        let (wave, next) = select_disjoint_wave(&pending, 0, &blooms);
        assert_eq!(wave.len(), 1);
        assert_eq!(wave[0].0, 0);
        assert_eq!(wave[0].1.len(), 4);
        assert_eq!(next, 1);

        // 256 overlapping Bloom filters stop immediately at the first overlap.
        let bf_zero = bloom_for(&[0]);
        let overlapping: Vec<Option<&Arc<Sbbf>>> = vec![Some(&bf_zero); 256];
        let (wave, next) = select_disjoint_wave(&pending, 0, &overlapping);
        assert_eq!(wave.len(), 1);
        assert_eq!(wave[0].0, 0);
        assert_eq!(next, 1);
    }
}
