// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Query planner for LSM scanner.

use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{ExecutionPlan, limit::GlobalLimitExec};
use datafusion::prelude::{Expr, col};
use futures::{StreamExt, TryStreamExt};
use lance_core::datatypes::Schema as LanceSchema;
use lance_core::{Error, Result};
use lance_datafusion::planner::Planner;
use tokio::sync::watch;
use tracing::instrument;

use crate::dataset::mem_wal::TOMBSTONE;
use crate::dataset::mem_wal::nested_btree::NestedBTree;
use crate::dataset::scanner::ColumnOrdering;
use crate::index::DatasetIndexExt;

use super::collector::LsmDataSourceCollector;
use super::data_source::LsmDataSource;
use super::exec::{
    MEMTABLE_GEN_COLUMN, MemtableGenTagExec, OrderedConcatExec, PkBlockFilterExec,
    ROW_ADDRESS_COLUMN, ScanArm,
};
use super::generation_read::{GenerationRead, filter_above, memtable_matches_table};
use super::newer_keys::{DEFAULT_MAX_BYTES, NewerKeysSource};
use super::projection::{
    build_scanner_projection, canonical_output_schema, null_columns, project_to_canonical,
    validate_projection_names,
};
use super::sstable_cache::{DatasetCache, SsTableWarmer, open_sstable};
use crate::session::Session;
use lance_io::object_store::ObjectStoreParams;

/// Sort `plan` by `ordering`, keeping the top `offset + limit` rows.
///
/// Each key must be a top-level column `plan` emits with its full table type:
/// a struct whose projection pruned or reordered its children would compare
/// as a different key. A `LIMIT 0` validates the keys but skips the sort.
pub(super) fn sort_top_k(
    plan: Arc<dyn ExecutionPlan>,
    ordering: &[ColumnOrdering],
    table_schema: &Schema,
    limit: Option<usize>,
    offset: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = plan.schema();
    let exprs = ordering
        .iter()
        .map(|c| {
            let (index, field) = schema.column_with_name(&c.column_name).ok_or_else(|| {
                Error::invalid_input(format!(
                    "order_by column '{}' is not in the scan projection; \
                     project it to sort by it",
                    c.column_name
                ))
            })?;
            let table_field = table_schema.field_with_name(&c.column_name)?;
            if field.data_type() != table_field.data_type() {
                return Err(Error::invalid_input(format!(
                    "order_by column '{}' must be projected whole to sort by it",
                    c.column_name
                )));
            }
            Ok(PhysicalSortExpr {
                expr: Arc::new(Column::new(&c.column_name, index)),
                options: SortOptions {
                    descending: !c.ascending,
                    nulls_first: c.nulls_first,
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let ordering = LexOrdering::new(exprs)
        .ok_or_else(|| Error::invalid_input("order_by requires at least one column".to_string()))?;
    // DataFusion's top-k asserts `k > 0`; the limit above returns the empty result.
    if limit == Some(0) {
        return Ok(plan);
    }
    let fetch = limit.map(|l| l.saturating_add(offset));
    Ok(Arc::new(SortExec::new(ordering, plan).with_fetch(fetch)))
}

/// Combine the user filter (if any) with `NOT _tombstone` so tombstone rows are
/// dropped from a WAL-arm scan. Used only for sources whose schema carries the
/// column (active / SSTables written since deletes existed).
pub(super) fn fold_not_tombstone(filter: Option<&Expr>) -> Expr {
    let live = !col(TOMBSTONE);
    match filter {
        Some(expr) => expr.clone().and(live),
        None => live,
    }
}

/// Plans scan queries over LSM data.
pub struct LsmScanPlanner {
    /// Data source collector.
    collector: LsmDataSourceCollector,
    /// Primary key column names.
    pk_columns: Vec<String>,
    /// Schema of the base table.
    base_schema: SchemaRef,
    /// The same schema with each field's id, which is what resolves a
    /// generation's columns to the table's. Supplied by the caller rather than
    /// read off whichever source happens to be present.
    identity_schema: SchemaRef,
    /// Session threaded into SSTable opens (shared caches).
    session: Option<Arc<Session>>,
    /// Store params for opening SSTables, reusing the base dataset's store.
    store_params: Option<ObjectStoreParams>,
    /// Cache of opened SSTable datasets.
    sstable_cache: Option<Arc<dyn DatasetCache>>,
    /// Optional warmer fired on first open of an SSTable.
    warmer: Option<Arc<dyn SsTableWarmer>>,
    /// See [`super::LsmScanner::with_memtable_filter_indexes`].
    memtable_filter_indexes: bool,
    is_prefix_count: bool,
    count_caller: Option<watch::Receiver<()>>,
    nested_btree: Option<NestedBTree>,
}

/// Source scans (one per base table, flushed generation and memtable) built
/// at once when planning an LSM read. Each flushed generation costs a
/// manifest and a schema read against object storage; 16 in flight keeps a
/// 100-source read in the low hundreds of milliseconds instead of seconds.
const SOURCE_SCAN_BUILD_CONCURRENCY: usize = 16;

impl LsmScanPlanner {
    /// Create a new planner.
    pub fn new(
        collector: LsmDataSourceCollector,
        pk_columns: Vec<String>,
        base_schema: SchemaRef,
        identity_schema: SchemaRef,
    ) -> Self {
        Self {
            collector,
            pk_columns,
            base_schema,
            identity_schema,
            session: None,
            store_params: None,
            sstable_cache: None,
            warmer: None,
            memtable_filter_indexes: false,
            is_prefix_count: false,
            count_caller: None,
            nested_btree: None,
        }
    }

    /// See [`super::LsmScanner::with_memtable_filter_indexes`].
    pub fn with_memtable_filter_indexes(mut self, enabled: bool) -> Self {
        self.memtable_filter_indexes = enabled;
        self
    }

    pub(super) fn with_nested_btree(mut self, nested_btree: Option<NestedBTree>) -> Self {
        self.nested_btree = nested_btree;
        self
    }

    pub(super) fn with_prefix_count(mut self, is_prefix_count: bool) -> Self {
        self.is_prefix_count = is_prefix_count;
        self
    }

    pub(super) fn with_count_caller(mut self, caller: watch::Receiver<()>) -> Self {
        self.count_caller = Some(caller);
        self.with_prefix_count(true)
    }

    /// Set the session used to open SSTables.
    pub fn with_session(mut self, session: Arc<Session>) -> Self {
        self.session = Some(session);
        self
    }

    /// Set the store params used to open SSTables.
    pub fn with_store_params(mut self, store_params: ObjectStoreParams) -> Self {
        self.store_params = Some(store_params);
        self
    }

    /// Inject a cache of opened SSTable datasets, making repeated
    /// queries against the same generation a pure `Arc::clone`.
    pub fn with_sstable_cache(mut self, cache: Arc<dyn DatasetCache>) -> Self {
        self.sstable_cache = Some(cache);
        self
    }

    /// Inject the warmer fired on first open of an SSTable.
    pub fn with_warmer(mut self, warmer: Arc<dyn SsTableWarmer>) -> Self {
        self.warmer = Some(warmer);
        self
    }

    /// Create scan plan with deduplication.
    ///
    /// # Arguments
    ///
    /// * `projection` - Columns to include in output (None = all columns)
    /// * `filter` - Filter expression to apply
    /// * `limit` - Maximum rows to return
    /// * `offset` - Number of rows to skip
    /// * `ordering` - Sort keys applied above the union; `None` scans unordered
    /// * `with_memtable_gen` - Whether to include _memtable_gen in output
    /// * `keep_row_address` - Whether to include _rowaddr in output
    ///
    /// # Query plan
    ///
    /// Each source is independently newest-per-PK (active via the fused
    /// [`MemTableDedupScanExec`](super::super::memtable::scanner), flushed via
    /// its within-generation deletion vector) and a cross-generation block-list
    /// ([`PkBlockFilterExec`]) drops any PK superseded by a newer generation.
    /// Each PK therefore survives in exactly one source, so a plain
    /// `UnionExec` carries at most one row per PK — no cross-source dedup,
    /// sort, or merge needed. Its arms are concatenated in source order, so
    /// the output order, and with it any limit / offset, is the same on every
    /// run. `_memtable_gen` / `_rowaddr` are output-only and only produced
    /// when the caller opts in.
    #[allow(clippy::too_many_arguments)]
    #[instrument(name = "lsm_plan_scan", level = "debug", skip_all, fields(has_filter = filter.is_some(), limit, offset))]
    pub async fn plan_scan(
        &self,
        projection: Option<&[String]>,
        filter: Option<&Expr>,
        limit: Option<usize>,
        offset: Option<usize>,
        ordering: Option<&[ColumnOrdering]>,
        with_memtable_gen: bool,
        keep_row_address: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // If the caller explicitly listed `_rowaddr` in the projection, force
        // dedup to retain it so the canonical projection can surface real
        // values (instead of NULL-filling). Other system columns aren't
        // produced by dedup and remain NULL across LSM sources.
        let user_wants_rowaddr = projection
            .map(|p| p.iter().any(|c| c == ROW_ADDRESS_COLUMN))
            .unwrap_or(false);
        let keep_row_address = keep_row_address || user_wants_rowaddr;
        validate_projection_names(projection, &self.base_schema, &[])?;

        // 1. Collect all data sources
        let sources = self.collector.collect_uncompacted().await?;

        if sources.is_empty() {
            // Return empty plan
            return self.empty_plan(projection, with_memtable_gen, keep_row_address);
        }

        // Cross-generation block-list keyed by source: a hit drops any row
        // whose PK lives in a newer generation, applied before the union.
        // `Box::pin` keeps the future off `clippy::large_futures`.
        let block_lists = Box::pin(super::block_list::compute_source_block_lists(
            &sources,
            self.session.as_ref(),
            self.store_params.as_ref(),
            self.sstable_cache.as_ref(),
        ))
        .await?;
        // One map of the SSTables' keys, built on first use, serves every arm.
        let newer_keys = if self.pk_columns.is_empty() || block_lists.on_disk.is_empty() {
            None
        } else {
            Some(Arc::new(NewerKeysSource::new(
                block_lists.on_disk,
                self.pk_columns.len(),
                DEFAULT_MAX_BYTES,
            )?))
        };
        let block_lists = block_lists.by_source;

        // Reverse so the union lists the newest generation first. Dedup
        // correctness comes from the per-source dedup and the cross-gen
        // block-list; this order is only the order rows are emitted in.
        let sources: Vec<_> = sources.into_iter().rev().collect();

        // Per-source limit pushdown: an unordered LIMIT needs only
        // `offset + limit` live rows from each source to fill the global limit
        // (any-N semantics). However, a source with a cross-generation block
        // list can lose any number of rows after its scan, so a finite fetch
        // before that filter is not safe. Leave those scans unbounded and let
        // the LocalLimitExec below pull until it sees `n_needed` live rows or
        // reaches EOF. Sources without a block filter can still push the limit
        // down safely. The active memtable is in-memory and is never capped.
        // An ordered scan takes the sort's top-k instead, so the any-N
        // pushdown below must not run: it would hand the sort the first N rows
        // in scan order rather than the N that rank highest.
        let ordering = ordering.filter(|o| !o.is_empty());
        let n_needed = match ordering {
            Some(_) => None,
            None => limit.map(|l| l.saturating_add(offset.unwrap_or(0))),
        };
        // Without a filter or a pushed-down limit an arm reads its whole
        // source, so building the key map at once costs less than probing.
        let read_whole_source = filter.is_none() && n_needed.is_none();

        // Building a source's scan opens its dataset: for a flushed
        // generation that is a manifest read and a schema read against
        // object storage, ~100 ms each. A store with 20 shards and a modest
        // backlog has 80-100 such sources, and building them one after
        // another put every read of it at 8-13 s regardless of how little
        // data it returned. The opens are independent, so run them with
        // bounded concurrency and reassemble in source order; everything
        // after the open (block filter, limit, tagging) is pure and cheap,
        // so it stays sequential below.
        // Type-erased, not merely boxed: the `Send` proof recurses through a
        // boxed future's concrete type but stops at a trait object. An arm
        // resolves a generation's schema before it scans, which nests deeply
        // enough to need that. The arms are materialized before streaming so
        // the stream owns plain trait objects, not a closure over `sources`.
        let arms: Vec<futures::future::BoxFuture<'_, Result<Arc<dyn ExecutionPlan>>>> = sources
            .iter()
            .map(|source| {
                let is_active = matches!(source, LsmDataSource::ActiveMemTable { .. });
                let has_block_filter = block_lists
                    .contains_key(&(source.shard_id(), source.generation()))
                    && !self.pk_columns.is_empty();
                let fetch = match (n_needed, is_active, has_block_filter) {
                    (Some(n), false, false) => Some(n),
                    _ => None,
                };
                Box::pin(self.build_source_scan(source, projection, filter, fetch))
                    as futures::future::BoxFuture<'_, Result<Arc<dyn ExecutionPlan>>>
            })
            .collect();
        let scans: Vec<Arc<dyn ExecutionPlan>> = futures::stream::iter(arms)
            .buffered(SOURCE_SCAN_BUILD_CONCURRENCY)
            .try_collect()
            .await?;

        let mut source_plans = Vec::new();
        for (source, scan) in sources.into_iter().zip(scans) {
            let is_base = matches!(source, LsmDataSource::BaseTable { .. });
            let is_active = matches!(source, LsmDataSource::ActiveMemTable { .. });
            let blocked = block_lists
                .get(&(source.shard_id(), source.generation()))
                .cloned();

            // Drop cross-generation stale rows (PKs superseded by a newer gen).
            let scan = match blocked {
                Some(set) if !self.pk_columns.is_empty() => {
                    let arm = ScanArm::new(
                        newer_keys.clone(),
                        source.shard_id(),
                        source.generation(),
                        &set,
                        read_whole_source,
                    );
                    Arc::new(PkBlockFilterExec::for_scan(
                        scan,
                        self.pk_columns.clone(),
                        set,
                        arm,
                    )) as Arc<dyn ExecutionPlan>
                }
                _ => scan,
            };

            // Post-block-list cap: each source contributes at most `n_needed`
            // live rows toward the global limit.
            let scan: Arc<dyn ExecutionPlan> = match n_needed {
                Some(n) if !is_active => Arc::new(
                    datafusion::physical_plan::limit::LocalLimitExec::new(scan, n),
                ),
                _ => scan,
            };

            // When `_rowaddr` is surfaced, NULL it for non-base arms: only base
            // values are meaningful (e.g. for `take_rows`); per-source addresses
            // collide with base IDs.
            let scan: Arc<dyn ExecutionPlan> = if !is_base && keep_row_address {
                null_columns(scan, &[ROW_ADDRESS_COLUMN])?
            } else {
                scan
            };

            // Tag with generation only if the caller wants `_memtable_gen`.
            let plan: Arc<dyn ExecutionPlan> = if with_memtable_gen {
                Arc::new(MemtableGenTagExec::new(scan, source.generation()))
            } else {
                scan
            };

            source_plans.push((plan, is_base));
        }

        // Every arm has to agree before the union: a generation is written under
        // the schema the shard held when it was frozen, so one frozen before a
        // column was added does not carry it. `UnionExec` requires schema
        // equality and does not reconcile.
        //
        // The base arm is the authority when it is here — it is the only source
        // the schema change was applied to. Otherwise the newest generation is,
        // and sources arrive generation-DESC, so it is the first of them.
        let target = source_plans
            .iter()
            .find(|(_, is_base)| *is_base)
            .or_else(|| source_plans.first())
            .map(|(plan, _)| plan.schema());
        let mut source_plans = match target {
            Some(target) => source_plans
                .into_iter()
                .map(|(plan, _)| {
                    if plan.schema() == target {
                        Ok(plan)
                    } else {
                        project_to_canonical(plan, &target)
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };

        // Union, then concatenate into a single partition in arm order
        // (UnionExec emits one per arm; downstream consumers only read
        // partition 0). Arrival order would differ between runs, so an
        // offset above would page through a different row order each time.
        // A lone source can still have several partitions: a base table with
        // overlays plans its indexed rows and its overlay-corrected rows as
        // two, and reading partition 0 alone would drop the corrected rows.
        let plan = if source_plans.len() == 1 {
            source_plans.remove(0)
        } else {
            UnionExec::try_new(source_plans)?
        };
        let plan: Arc<dyn ExecutionPlan> =
            if plan.properties().output_partitioning().partition_count() > 1 {
                let concat = OrderedConcatExec::new(plan);
                let concat = if self.is_prefix_count {
                    concat.without_read_ahead()
                } else {
                    concat
                };
                Arc::new(concat)
            } else {
                plan
            };

        // Project to the canonical output schema, dropping `_rowaddr` /
        // `_memtable_gen` unless the caller opted in.
        let mut plan = project_to_canonical(
            plan,
            &self.canonical_scan_schema(projection, with_memtable_gen, keep_row_address)?,
        )?;

        // 6. Sort, then limit / offset if specified. The sort sits above the
        // union and the cross-generation block-list, so its `fetch` keeps the
        // top `offset + limit` *live* rows — capping a source before the block
        // list is what leaves the ranked arms under-filled.
        if let Some(ordering) = ordering {
            plan = sort_top_k(
                plan,
                ordering,
                &self.base_schema,
                limit,
                offset.unwrap_or(0),
            )?;
        }
        if limit.is_some() || offset.unwrap_or(0) > 0 {
            plan = Arc::new(GlobalLimitExec::new(plan, offset.unwrap_or(0), limit));
        }

        Ok(plan)
    }

    /// Canonical scan output: user projection (system cols at requested
    /// positions) + `_rowaddr` / `_memtable_gen` when their flags are set.
    fn canonical_scan_schema(
        &self,
        projection: Option<&[String]>,
        with_memtable_gen: bool,
        keep_row_address: bool,
    ) -> Result<SchemaRef> {
        let canonical = canonical_output_schema(
            projection,
            &self.base_schema,
            &self.pk_columns,
            false, // no _distance
        )?;
        let mut fields: Vec<Arc<Field>> = canonical.fields().iter().cloned().collect();
        if keep_row_address && !fields.iter().any(|f| f.name() == ROW_ADDRESS_COLUMN) {
            fields.push(Arc::new(Field::new(
                ROW_ADDRESS_COLUMN,
                DataType::UInt64,
                true,
            )));
        }
        if with_memtable_gen && !fields.iter().any(|f| f.name() == MEMTABLE_GEN_COLUMN) {
            fields.push(Arc::new(Field::new(
                MEMTABLE_GEN_COLUMN,
                DataType::UInt64,
                false,
            )));
        }
        Ok(Arc::new(Schema::new(fields)))
    }

    pub(super) fn memtable_generation(
        &self,
        schema: &Schema,
        columns: Vec<String>,
    ) -> Option<GenerationRead> {
        // Only memtables created before a schema change need reconciliation.
        (!memtable_matches_table(schema, &self.identity_schema)).then(|| {
            GenerationRead::for_memtable(schema, &self.identity_schema, &self.pk_columns, columns)
        })
    }

    /// Build scan plan for a single data source.
    pub(super) async fn build_source_scan(
        &self,
        source: &LsmDataSource,
        projection: Option<&[String]>,
        filter: Option<&Expr>,
        fetch: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match source {
            LsmDataSource::BaseTable { dataset } => {
                // Use Lance Scanner
                let mut scanner = dataset.scan();

                // Project columns + _rowaddr (needed for dedup)
                let cols =
                    build_scanner_projection(projection, &self.base_schema, &self.pk_columns);
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(&dataset.schema().project(&cols)?)?;
                scanner.with_row_address();
                // No `with_row_id()`: opting in only for base would mismatch
                // the union schema against flushed/active. `_rowid` stays NULL
                // for every row via `project_to_canonical`.

                if let Some(expr) = filter {
                    if let Some(nested) = &self.nested_btree {
                        // Legacy base BTree postings may have read a namesake
                        // top-level column. Rechecking candidates cannot
                        // recover rows that were omitted from those postings.
                        scanner.use_scalar_index(false);
                        scanner.filter_expr(nested.refine(expr.clone())?);
                    } else {
                        scanner.filter_expr(expr.clone());
                    }
                }
                // Per-source limit pushdown (post-filter rows): bounds the
                // physical scan instead of trimming above the union.
                if let Some(fetch) = fetch {
                    scanner.limit(Some(fetch as i64), None)?;
                }

                scanner.create_plan().await
            }
            LsmDataSource::SsTable {
                path,
                shard_id,
                generation: generation_id,
            } => {
                let dataset = open_sstable(
                    path,
                    self.session.as_ref(),
                    self.store_params.as_ref(),
                    self.sstable_cache.as_ref(),
                    self.warmer.as_ref(),
                )
                .await?;
                let mut scanner = dataset.scan();

                if self.is_prefix_count {
                    scanner.batch_readahead(1).fragment_readahead(1);
                }

                // Asked of this generation under its own names, so an older
                // file is only asked for columns it has. A column it never had
                // is filled in after the scan.
                let asked_for =
                    build_scanner_projection(projection, &self.base_schema, &self.pk_columns);
                let mut generation = GenerationRead::new(
                    dataset.schema(),
                    &self.identity_schema,
                    &self.pk_columns,
                    asked_for,
                );
                // A predicate the generation can answer is pushed into its scan
                // under the names it has. One it cannot — because it names a
                // column frozen before it existed, or a nested one — runs above
                // the reconciliation instead, reading its columns from this
                // scan, so they have to be in it whether the caller asked or
                // not.
                let (stored_filter, above) = generation.split_filter(filter);
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(
                    &dataset.schema().project(&generation.stored_projection())?,
                )?;
                scanner.with_row_address();

                // Drop tombstones: fold `NOT _tombstone` into the predicate so
                // it runs before the pushdown limit (counting only live rows).
                // The older real row a tombstone supersedes is dropped by the
                // cross-gen block-list, not by this filter. A generation written
                // before deletes existed lacks the column, so nothing is folded
                // and there is nothing to drop.
                let folded;
                let effective: Option<&Expr> = if dataset.schema().field(TOMBSTONE).is_some() {
                    folded = fold_not_tombstone(stored_filter.as_ref());
                    Some(&folded)
                } else {
                    stored_filter.as_ref()
                };
                if let Some(expr) = effective {
                    if let Some(nested) = self
                        .nested_btree
                        .as_ref()
                        .and_then(|nested| nested.in_schema(dataset.schema()))
                        .filter(|nested| nested.references(expr))
                    {
                        let refine = nested.refine(expr.clone())?;
                        let finalized_blob = dataset.manifest().version > 1;
                        let candidate = nested.equality_candidate(expr).and_then(|candidate| {
                            // A path cache may still hold a version warmed before
                            // publish. Only the direct open saw the published head.
                            let opened_after_publication =
                                finalized_blob && self.sstable_cache.is_none() && {
                                    let mut snapshots = self
                                        .collector
                                        .shard_snapshots()
                                        .iter()
                                        .filter(|snapshot| snapshot.shard_id == *shard_id);
                                    snapshots.next().is_some_and(|snapshot| {
                                        generation_id.as_u64() < snapshot.current_generation
                                    }) && snapshots.next().is_none()
                                };
                            nested
                                .generation_build_version(&dataset, opened_after_publication)
                                .map(|version| (candidate, version))
                        });
                        if let Some((candidate, build_version)) = candidate {
                            let indices = dataset.load_indices().await?;
                            if nested.has_generation_index(&indices, build_version, finalized_blob)
                            {
                                scanner.with_ignored_scalar_indices(
                                    indices
                                        .iter()
                                        .filter(|index| index.name != nested.name)
                                        .map(|index| index.name.as_str()),
                                );
                                scanner.filter_expr(candidate.clone().and(refine));
                            } else {
                                scanner.use_scalar_index(false);
                                scanner.filter_expr(refine);
                            }
                        } else {
                            scanner.use_scalar_index(false);
                            scanner.filter_expr(refine);
                        }
                    } else {
                        scanner.filter_expr(expr.clone());
                    }
                }
                // A limit under a filter that has not run would cut rows the
                // filter never saw.
                if let Some(fetch) = fetch.filter(|_| above.is_none()) {
                    scanner.limit(Some(fetch as i64), None)?;
                }

                // Boxed at the call site, as the point-lookup arms are: the
                // generation's own planning nests deeply enough that leaving
                // this future inlined pushes the `Send` proof past rustc's
                // recursion limit for callers stacked above it.
                self.reconcile_above(&generation, Box::pin(scanner.create_plan()).await?, &above)
            }
            LsmDataSource::ActiveMemTable {
                batch_store,
                index_store,
                schema,
                visible_batch_count,
                ..
            } => {
                use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;

                // Read the same batches the block lists cover, so every row this arm
                // returns has its older copies blocked.
                let mut scanner = MemTableScanner::new_at_readable_count(
                    batch_store.clone(),
                    index_store.clone(),
                    schema.clone(),
                    *visible_batch_count,
                );
                let cols =
                    build_scanner_projection(projection, &self.base_schema, &self.pk_columns);

                let mut generation = self.memtable_generation(schema, cols.clone());
                let (stored_filter, above) = match &mut generation {
                    Some(generation) => generation.split_filter(filter),
                    None => (filter.cloned(), None),
                };

                match &generation {
                    Some(generation) => {
                        scanner.project(&generation.stored_projection())?;
                    }
                    None => {
                        scanner.project(&cols.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
                    }
                }
                scanner.with_row_address();

                // Filter after dedup: filtering the raw scan would bring back an
                // older version of a key whose newest version fails the filter.
                // Adding `NOT _tombstone` is safe: a tombstone still wins the
                // dedup, hiding the older row, and is then dropped.
                let folded;
                let effective: Option<&Expr> = if schema.column_with_name(TOMBSTONE).is_some() {
                    folded = fold_not_tombstone(stored_filter.as_ref());
                    Some(&folded)
                } else {
                    stored_filter.as_ref()
                };
                if let Some(expr) = effective {
                    scanner.filter_expr(expr.clone());
                }
                scanner.with_memtable_filter_indexes(self.memtable_filter_indexes);

                let pk_columns = match &generation {
                    Some(generation) => generation.stored_pk_columns()?,
                    None => self.pk_columns.clone(),
                };
                let nested = if let Some(nested) = &self.nested_btree {
                    nested.in_schema(&LanceSchema::try_from(schema.as_ref())?)
                } else {
                    None
                };
                let deduped = if self.is_prefix_count {
                    Box::pin(
                        scanner.create_count_dedup_plan(&pk_columns, self.count_caller.as_ref()),
                    )
                    .await?
                } else {
                    Box::pin(scanner.create_scoped_dedup_plan(&pk_columns, nested.as_ref())).await?
                };
                match generation {
                    Some(generation) => self.reconcile_above(&generation, deduped, &above),
                    None => Ok(deduped),
                }
            }
        }
    }

    fn reconcile_above(
        &self,
        generation: &GenerationRead,
        plan: Arc<dyn ExecutionPlan>,
        filter: &Option<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (Some(nested), Some(expr)) = (&self.nested_btree, filter) else {
            return generation.reconcile_above(plan, filter);
        };
        let plan = generation.reconcile(plan)?;
        // A deferred predicate still has its SQL literal types. Coerce against
        // the reconciled schema, which can also widen nullability for old rows.
        let expr = Planner::new(plan.schema()).optimize_expr(nested.refine(expr.clone())?)?;
        filter_above(plan, &expr)
    }

    /// Create an empty execution plan with the canonical scan output schema.
    fn empty_plan(
        &self,
        projection: Option<&[String]>,
        with_memtable_gen: bool,
        keep_row_address: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::physical_plan::empty::EmptyExec;

        let schema = self.canonical_scan_schema(projection, with_memtable_gen, keep_row_address)?;
        Ok(Arc::new(EmptyExec::new(schema)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;

    fn create_test_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("value", DataType::Float64, true),
        ]))
    }

    #[test]
    fn test_build_projection_with_rowaddr() {
        let schema = create_test_schema();

        // Create a mock collector (we can't easily create a real one without a dataset)
        // Instead, test the projection building logic directly

        // When projection is Some, should include specified cols + PK
        let pk_columns = vec!["id".to_string()];

        let mut cols: Vec<String> = vec!["name".to_string()];
        for pk in &pk_columns {
            if !cols.contains(pk) {
                cols.push(pk.clone());
            }
        }
        assert!(cols.contains(&"name".to_string()));
        assert!(cols.contains(&"id".to_string()));

        // When projection is None, should include all schema fields
        let cols_all: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        assert_eq!(cols_all.len(), 3);
    }

    #[test]
    fn test_shard_snapshot() {
        let shard_id = uuid::Uuid::new_v4();
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(5)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());

        assert_eq!(snapshot.sstables.len(), 2);
        assert_eq!(snapshot.current_generation, 5);
    }
}

/// Integration tests that verify LSM scanner behavior with real datasets.
///
/// These tests validate:
/// - Query plan structure for different configurations
/// - Deduplication correctness across multiple LSM levels
/// - Both with and without BTree index optimization
#[cfg(test)]
mod integration_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{
        Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray, record_batch,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::common::ScalarValue;
    use datafusion::physical_plan::ExecutionPlan;
    use futures::TryStreamExt;
    use lance_index::mem_wal::CompactedSsTable;
    use uuid::Uuid;

    use crate::dataset::mem_wal::DatasetMemWalExt;
    use crate::dataset::mem_wal::index::{IndexStore, MemIndexSpec};
    use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
    use crate::dataset::mem_wal::scanner::collector::{
        InMemoryMemTableRef, InMemoryMemTables, LsmDataSourceCollector,
    };
    use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
    use crate::dataset::mem_wal::scanner::exec::PkBlockFilterExec;
    use crate::dataset::mem_wal::scanner::sstable_cache::RunOnOpen;
    use crate::dataset::mem_wal::scanner::{LsmPointLookupPlanner, LsmScanner};
    use crate::dataset::mem_wal::util::sstable_uri;
    use crate::dataset::scanner::ColumnOrdering;
    use crate::dataset::write::merge_insert::{MergeInsertBuilder, WhenMatched, WhenNotMatched};
    use crate::dataset::{Dataset, WriteParams};
    use crate::utils::test::assert_plan_node_equals;
    use datafusion::prelude::SessionContext;
    use lance_core::datatypes::Schema as LanceSchema;
    use rstest::rstest;

    /// Create test schema with id as primary key.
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

    /// Create a test batch with given ids and name prefix.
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

    /// Create a dataset at the given URI with the provided batches. Also writes
    /// the standalone PK sidecar (on `id`) so an SSTable source can be
    /// probed by the block-list; harmless for a base table (never probed).
    async fn create_dataset(uri: &str, batches: Vec<RecordBatch>) -> Dataset {
        let schema = batches[0].schema();
        let has_id = schema.column_with_name("id").is_some();
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema);
        let dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap();
        if has_id {
            super::super::block_list::write_pk_sidecar(uri, &batches, &["id"])
                .await
                .unwrap();
        }
        dataset
    }

    /// Build an in-memory memtable's `(batch_store, index_store)` with the PK
    /// index enabled and populated (mirrors production — the block-list needs
    /// the PK index to dedup in-memory generations).
    fn pk_indexed(batches: &[RecordBatch]) -> (Arc<BatchStore>, Arc<IndexStore>) {
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let mut index = IndexStore::new();
        index.enable_pk_index(&[("id".to_string(), 0)]);
        for b in batches {
            let (bp, off, _) = batch_store.append(b.clone()).unwrap();
            index.insert_with_batch_position(b, off, Some(bp)).unwrap();
        }
        (batch_store, Arc::new(index))
    }

    /// Setup a multi-level LSM structure with:
    /// - Base table: ids 1-5 with "base" prefix
    /// - SSTable gen1: ids 3,4 (updates) with "gen1" prefix
    /// - SSTable gen2: ids 4,5 (updates) + id 6 (new) with "gen2" prefix
    /// - Active memtable: ids 5,6 (updates) + id 7 (new) with "active" prefix
    ///
    /// Expected deduplication results:
    /// - id=1: "base_1" (only in base)
    /// - id=2: "base_2" (only in base)
    /// - id=3: "gen1_3" (updated in gen1)
    /// - id=4: "gen2_4" (updated in gen1 then gen2, keep gen2)
    /// - id=5: "active_5" (updated in gen2 then active, keep active)
    /// - id=6: "active_6" (added in gen2 then updated in active, keep active)
    /// - id=7: "active_7" (added in active)
    async fn setup_multi_level_lsm() -> (
        Arc<Dataset>,
        Vec<ShardSnapshot>,
        Option<(Uuid, InMemoryMemTables)>,
        Vec<String>,
        String, // temp_dir path for cleanup
    ) {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // Create base table
        let base_uri = format!("{}/base", base_path);
        let base_batch = create_test_batch(&schema, &[1, 2, 3, 4, 5], "base");
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        // Create SSTable gen1 as a separate dataset
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let gen1_batch = create_test_batch(&schema, &[3, 4], "gen1");
        create_dataset(&gen1_uri, vec![gen1_batch]).await;

        // Create SSTable gen2 as a separate dataset
        let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
        let gen2_batch = create_test_batch(&schema, &[4, 5, 6], "gen2");
        create_dataset(&gen2_uri, vec![gen2_batch]).await;

        // Build shard snapshot
        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());

        // Create active memtable
        let (batch_store, index_store) =
            pk_indexed(&[create_test_batch(&schema, &[5, 6, 7], "active")]);

        let active_memtable = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store,
                index_store,
                schema: schema.clone(),
                generation: 3,
            },
            frozen: vec![],
        };

        let pk_columns = vec!["id".to_string()];

        // Keep temp_dir alive by storing path
        let temp_path = temp_dir.keep().to_string_lossy().to_string();

        (
            base_dataset,
            vec![shard_snapshot],
            Some((shard_id, active_memtable)),
            pk_columns,
            temp_path,
        )
    }

    #[tokio::test]
    async fn test_lsm_scan_query_plan_without_memtable_gen() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner without requesting _memtable_gen
        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let plan = scanner.create_plan().await.unwrap();

        // Verify the plan (gen DESC order: active -> gen2 -> gen1 -> base):
        // - plain UnionExec at top
        // - active arm: MemTableDedupScanExec (newest gen, not block-listed)
        // - older arms: PkBlockFilterExec (cross-gen block-list) -> LanceRead
        assert_plan_node_equals(
            plan,
            "ProjectionExec:...
  OrderedConcatExec
    UnionExec
    MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
    PkBlockFilterExec: pk_cols=[id]...
      LanceRead:...gen_2...
    PkBlockFilterExec: pk_cols=[id]...
      LanceRead:...gen_1...
    PkBlockFilterExec: pk_cols=[id]...
      LanceRead:...base/data...refine_filter=--",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_lsm_scan_query_plan_with_memtable_gen() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner requesting _memtable_gen
        let mut scanner =
            LsmScanner::new(base_dataset, shard_snapshots, pk_columns).with_memtable_gen();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let plan = scanner.create_plan().await.unwrap();

        // Verify the plan with `_memtable_gen` tags (gen DESC order):
        // - plain UnionExec at top
        // - each arm: MemtableGenTagExec -> (PkBlockFilterExec ->) data source
        //   - gen3 (active): MemtableGenTagExec -> MemTableDedupScanExec
        //   - gen2/gen1/base: MemtableGenTagExec -> PkBlockFilterExec -> LanceRead
        assert_plan_node_equals(
            plan,
            "ProjectionExec:...
  OrderedConcatExec
    UnionExec
    MemtableGenTagExec: gen=gen3
      MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
    MemtableGenTagExec: gen=gen2
      PkBlockFilterExec: pk_cols=[id]...
        LanceRead:...gen_2...
    MemtableGenTagExec: gen=gen1
      PkBlockFilterExec: pk_cols=[id]...
        LanceRead:...gen_1...
    MemtableGenTagExec: gen=base
      PkBlockFilterExec: pk_cols=[id]...
        LanceRead:...base/data...refine_filter=--",
        )
        .await
        .unwrap();
    }

    /// Source scans are built with bounded concurrency and reassembled in
    /// source order. With more generations than the concurrency bound, every
    /// key's newest version must still win: a misordered zip of sources and
    /// scans would attach a block list or generation tag to the wrong arm.
    #[tokio::test]
    async fn test_lsm_scan_many_generations_keep_newest_per_key() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[1], "base")]).await,
        );
        let shard_id = Uuid::new_v4();
        let gens = super::SOURCE_SCAN_BUILD_CONCURRENCY * 2 + 3;
        let mut snapshot = ShardSnapshot::new(shard_id).with_current_generation(gens as u64 + 1);
        for g in 1..=gens {
            let uri = format!("{}/_mem_wal/{}/gen_{}", base_uri, shard_id, g);
            // Every generation rewrites key 1 and adds its own key.
            create_dataset(
                &uri,
                vec![create_test_batch(
                    &schema,
                    &[1, g as i32 + 1],
                    &format!("gen{g}"),
                )],
            )
            .await;
            snapshot = snapshot.with_sstable(g as u64, format!("gen_{g}"));
        }
        let scanner = LsmScanner::new(base, vec![snapshot], vec!["id".to_string()]);
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                assert!(
                    results
                        .insert(ids.value(i), names.value(i).to_string())
                        .is_none(),
                    "key {} returned twice",
                    ids.value(i)
                );
            }
        }
        assert_eq!(results.len(), gens + 1);
        assert_eq!(results.get(&1), Some(&format!("gen{gens}_1")));
        for g in 1..=gens {
            assert_eq!(
                results.get(&(g as i32 + 1)),
                Some(&format!("gen{g}_{}", g + 1))
            );
        }
    }

    #[tokio::test]
    async fn test_lsm_scan_deduplication_results() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner
        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        // Execute and collect results
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Collect all results into a map for easy verification
        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        // Verify deduplication kept the newest version of each row
        assert_eq!(results.len(), 7, "Should have 7 unique rows after dedup");

        // id=1: only in base
        assert_eq!(results.get(&1), Some(&"base_1".to_string()));
        // id=2: only in base
        assert_eq!(results.get(&2), Some(&"base_2".to_string()));
        // id=3: updated in gen1
        assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
        // id=4: updated in gen1, then gen2 -> keep gen2
        assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
        // id=5: updated in gen2, then active -> keep active
        assert_eq!(results.get(&5), Some(&"active_5".to_string()));
        // id=6: added in gen2, updated in active -> keep active
        assert_eq!(results.get(&6), Some(&"active_6".to_string()));
        // id=7: only in active
        assert_eq!(results.get(&7), Some(&"active_7".to_string()));
    }

    /// The filtered-read plan applies the cross-generation block-list (older
    /// generations whose PKs are superseded by a newer one are filtered), while
    /// results stay newest-per-PK.
    #[tokio::test]
    async fn test_lsm_scan_filtered_read_applies_block_list() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        // base/gen1/gen2 all hold PKs superseded by a newer generation, so each
        // is wrapped in a `PkBlockFilterExec`; the newest (active) arm is not.
        let plan = scanner.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_str.contains("PkBlockFilterExec"),
            "filtered-read plan must apply the cross-gen block-list, got:\n{}",
            plan_str
        );

        // Results stay correct (newest-per-PK across generations).
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }
        assert_eq!(results.len(), 7);
        assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
        assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
        assert_eq!(results.get(&5), Some(&"active_5".to_string()));
        assert_eq!(results.get(&6), Some(&"active_6".to_string()));
    }

    /// Regression for the concurrent-read-vs-flush hole: a frozen
    /// (frozen-awaiting-flush) memtable is not yet recorded as an
    /// SSTable, but its rows must still be in the scan's read union and
    /// dedup correctly by generation across the active/frozen seam.
    ///
    /// Layout: base(0) ids 1-5, SSTable gen1 ids 3,4, SSTable gen2 ids
    /// 4,5,6, frozen memtable gen3 ids 6,7, active memtable gen4 ids 7,8.
    #[tokio::test]
    async fn test_lsm_scan_frozen_memtable_in_read_union() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        let base_uri = format!("{}/base", base_path);
        let base_dataset = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&schema, &[1, 2, 3, 4, 5], "base")],
            )
            .await,
        );

        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(&gen1_uri, vec![create_test_batch(&schema, &[3, 4], "gen1")]).await;
        let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
        create_dataset(
            &gen2_uri,
            vec![create_test_batch(&schema, &[4, 5, 6], "gen2")],
        )
        .await;

        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(4)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());

        // Frozen gen3 (NOT in the manifest) and active gen4.
        let (frozen_store, frozen_index) =
            pk_indexed(&[create_test_batch(&schema, &[6, 7], "frozen")]);
        let frozen = InMemoryMemTableRef {
            batch_store: frozen_store,
            index_store: frozen_index,
            schema: schema.clone(),
            generation: 3,
        };

        let (active_store, active_index) =
            pk_indexed(&[create_test_batch(&schema, &[7, 8], "active")]);
        let in_memory = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store: active_store,
                index_store: active_index,
                schema: schema.clone(),
                generation: 4,
            },
            frozen: vec![frozen],
        };

        let scanner = LsmScanner::new(base_dataset, vec![shard_snapshot], vec!["id".to_string()])
            .with_in_memory_memtables(shard_id, in_memory);

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        assert_eq!(results.len(), 8, "ids 1-8 should all be present");
        assert_eq!(results.get(&1), Some(&"base_1".to_string()));
        assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
        assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
        assert_eq!(results.get(&5), Some(&"gen2_5".to_string()));
        // id=6: in SSTable gen2 AND frozen gen3 -> frozen wins. This is the
        // bug: pre-fix the frozen memtable fell out of the read union and
        // id=6 resolved to "gen2_6".
        assert_eq!(results.get(&6), Some(&"frozen_6".to_string()));
        // id=7: in frozen gen3 AND active gen4 -> active wins across the seam.
        assert_eq!(results.get(&7), Some(&"active_7".to_string()));
        assert_eq!(results.get(&8), Some(&"active_8".to_string()));
    }

    #[tokio::test]
    async fn test_lsm_scan_with_projection() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner with projection (only id column)
        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .project(&["id"])
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        // Execute and collect results
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Verify schema only has "id" column
        let schema = batches[0].schema();
        assert_eq!(schema.fields().len(), 1);
        assert_eq!(schema.field(0).name(), "id");

        // Count total rows
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 7, "Should have 7 unique rows after dedup");
    }

    #[tokio::test]
    async fn test_lsm_scan_with_limit() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner with limit
        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .limit(Some(3), None)
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        // Execute and collect results
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Count total rows
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 3, "Should have 3 rows due to limit");
    }

    /// Helper: collect the `id` column of a scan result.
    async fn scan_ids(scanner: LsmScanner) -> Vec<i32> {
        let batch = scanner.try_into_batch().await.unwrap();
        batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap())
            .collect()
    }

    #[tokio::test]
    async fn test_lsm_scan_order_by_ranks_across_sources() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                "id".to_string(),
            )]))
            .unwrap()
            .limit(Some(3), None)
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        assert_eq!(
            scan_ids(scanner).await,
            vec![7, 6, 5],
            "top-k must rank over every source, not the first source to yield"
        );
    }

    /// The any-N limit pushdown is unsound under a sort: it hands the sort the
    /// first `n` rows in *scan* order. With ids written ascending and a
    /// descending sort, a source-level fetch would return the k lowest ids.
    #[tokio::test]
    async fn test_lsm_scan_order_by_suppresses_any_n_pushdown() {
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let ids: Vec<i32> = (1..=10).collect();
        let base = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &ids, "base")]).await,
        );

        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                "id".to_string(),
            )]))
            .unwrap()
            .limit(Some(3), None)
            .unwrap();

        assert_eq!(scan_ids(scanner).await, vec![10, 9, 8]);
    }

    /// The sort sits above the cross-generation block-list, so a stale base row
    /// that would have out-ranked the live ones neither appears in the top-k
    /// nor consumes one of its slots.
    #[tokio::test]
    async fn test_lsm_scan_order_by_ranks_live_rows_only() {
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&schema, &[1, 2, 3], "zzz")],
            )
            .await,
        );

        // id=3's live name sorts last, so descending by name the live top-2 is
        // zzz_2, zzz_1 -- the superseded zzz_3 must not take the first slot.
        let (batch_store, index_store) = pk_indexed(&[create_test_batch(&schema, &[3], "aaa")]);
        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema,
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                "name".to_string(),
            )]))
            .unwrap()
            .limit(Some(2), None)
            .unwrap();

        assert_eq!(scan_ids(scanner).await, vec![2, 1]);
    }

    /// Base rows `id=1, meta={a:1, b:9}` and `id=2, meta={a:2, b:0}`.
    async fn struct_key_base(uri: &str) -> Arc<Dataset> {
        use arrow_array::StructArray;
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let meta_fields = vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ];
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_metadata),
            Field::new("meta", DataType::Struct(meta_fields.clone().into()), false),
        ]));
        let meta = StructArray::new(
            meta_fields.into(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![9, 0])),
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(meta)],
        )
        .unwrap();
        Arc::new(create_dataset(uri, vec![batch]).await)
    }

    /// Sorting a struct key whose projection prunes its children would compare
    /// the pruned struct, ranking by `meta.b` instead of `meta`. Both the scan
    /// and the point-lookup entry points must reject it.
    #[tokio::test]
    async fn test_lsm_scan_order_by_rejects_pruned_struct_key() {
        let temp = tempfile::tempdir().unwrap();
        let base = struct_key_base(&format!("{}/base", temp.path().to_str().unwrap())).await;
        let ordered = |filter: Option<&str>, projection: &[&str]| {
            let mut scanner = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                .project(projection)
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                    "meta".to_string(),
                )]))
                .unwrap()
                .limit(Some(1), None)
                .unwrap();
            if let Some(filter) = filter {
                scanner = scanner.filter(filter).unwrap();
            }
            scanner
        };

        for filter in [None, Some("id IN (1, 2)")] {
            assert_eq!(
                scan_ids(ordered(filter, &["id", "meta"])).await,
                vec![1],
                "full struct key ranks by meta.a first ({filter:?})"
            );
            let err = ordered(filter, &["id", "meta.b"])
                .try_into_batch()
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("meta"),
                "pruned struct key must be rejected ({filter:?}): {err}"
            );
        }
    }

    /// An ordered `LIMIT 0` returns no rows with the projected schema, on both
    /// the scan and the point-lookup entry points.
    #[tokio::test]
    async fn test_lsm_scan_order_by_limit_zero() {
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[1, 2, 3], "b")]).await,
        );

        for filter in [None, Some("id IN (1, 2)")] {
            let ordered = |limit| {
                let mut scanner = LsmScanner::new(base.clone(), vec![], vec!["id".to_string()])
                    .project(&["name"])
                    .unwrap()
                    .order_by(Some(vec![ColumnOrdering::desc_nulls_last(
                        "name".to_string(),
                    )]))
                    .unwrap()
                    .limit(Some(limit), None)
                    .unwrap();
                if let Some(filter) = filter {
                    scanner = scanner.filter(filter).unwrap();
                }
                scanner
            };
            let expected = ordered(1).try_into_batch().await.unwrap().schema();
            let batch = ordered(0).try_into_batch().await.unwrap();
            assert_eq!(batch.num_rows(), 0, "{filter:?}");
            assert_eq!(batch.schema(), expected, "{filter:?}");
        }
    }

    #[tokio::test]
    async fn test_lsm_scan_limit_offset_refills_after_update_shadow_across_fragments() {
        let schema = create_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[1, 2, 3, 4], "base");
        let reader = RecordBatchIterator::new([Ok(base_batch)], schema.clone());
        let base = Arc::new(
            Dataset::write(
                reader,
                &base_uri,
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        assert_eq!(
            base.get_fragments().len(),
            2,
            "the stale prefix and live rows must occupy separate fragments"
        );

        // The newest values for ids 1 and 2 no longer match the predicate, so
        // their matching base values are shadowed.  The second base fragment
        // still contains the live matches that must fill offset + limit.
        let (batch_store, index_store) =
            pk_indexed(&[create_test_batch(&schema, &[1, 2], "active")]);
        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema,
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
            .filter("name LIKE 'base%'")
            .unwrap()
            .limit(Some(1), Some(1))
            .unwrap();

        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(
            ids.iter().collect::<Vec<_>>(),
            vec![Some(4)],
            "offset=1, limit=1 must skip id=3 after shadow filtering"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_multi_shard_order_is_deterministic() {
        let schema = create_pk_schema();
        let shards = [(1u128, [1, 2, 3]), (2u128, [4, 5, 6])];
        let scan_ids = |reverse_registration: bool| {
            let schema = schema.clone();
            let mut shards = shards.to_vec();
            if reverse_registration {
                shards.reverse();
            }
            async move {
                let mut scanner = LsmScanner::without_base_table(
                    schema.clone(),
                    "memory://multi-shard-order",
                    vec![],
                    vec!["id".to_string()],
                );
                for (shard, ids) in shards {
                    let (batch_store, index_store) =
                        pk_indexed(&[create_test_batch(&schema, &ids, "active")]);
                    scanner = scanner.with_in_memory_memtables(
                        Uuid::from_u128(shard),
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
                }
                let batch = scanner.try_into_batch().await.unwrap();
                let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
                ids.values().to_vec()
            }
        };

        // Shard memtables are held in hash maps; the scan must not inherit
        // their iteration order, or an offset pages through a different
        // row order on each read.
        for reverse_registration in [false, true] {
            for attempt in 0..10 {
                assert_eq!(
                    scan_ids(reverse_registration).await,
                    vec![4, 5, 6, 1, 2, 3],
                    "reverse_registration={reverse_registration}, attempt={attempt}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_lsm_scan_with_offset_without_limit() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .limit(Some(3), None)
            .unwrap()
            .limit(None, Some(2))
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            total_rows, 5,
            "offset-only scan should skip 2 rows from the 7-row deduped result"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_base_only() {
        let (base_dataset, _, _, pk_columns, _temp_path) = setup_multi_level_lsm().await;

        // Create scanner with only base table (no shard snapshots or active memtable)
        let scanner = LsmScanner::new(base_dataset.clone(), vec![], pk_columns.clone());

        let plan = scanner.create_plan().await.unwrap();

        // A single source collapses to just its scan: no union, no block-list
        // (nothing supersedes the base), no dedup.
        assert_plan_node_equals(
            plan,
            "ProjectionExec:...
  LanceRead:...base/data...refine_filter=--",
        )
        .await
        .unwrap();

        // A base-only source has no cross-generation block filter, so its
        // finite limit remains safe to push into the physical Lance read.
        let scanner = LsmScanner::new(base_dataset, vec![], pk_columns)
            .limit(Some(3), None)
            .unwrap();
        let plan = scanner.create_plan().await.unwrap();
        assert_plan_node_equals(
            plan,
            "GlobalLimitExec: skip=0, fetch=3
  ProjectionExec:...
    LocalLimitExec: fetch=3
      LanceRead:...base/data...range_before=Some(0..3)...refine_filter=--",
        )
        .await
        .unwrap();

        // Execute and verify all 5 base rows are returned
        let scanner = LsmScanner::new(
            Arc::new(
                Dataset::open(&format!("{}/base", _temp_path))
                    .await
                    .unwrap(),
            ),
            vec![],
            vec!["id".to_string()],
        );
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 5, "Should have 5 rows from base table");
    }

    #[tokio::test]
    async fn test_lsm_scan_sstable_only_no_active() {
        let (base_dataset, shard_snapshots, _, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner with base + flushed (no active memtable)
        let scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns);

        // Execute and collect results
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Collect all results into a map
        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        // Verify results (without active memtable)
        assert_eq!(results.len(), 6, "Should have 6 unique rows (no id=7)");
        assert_eq!(results.get(&1), Some(&"base_1".to_string()));
        assert_eq!(results.get(&2), Some(&"base_2".to_string()));
        assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
        assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
        // Without active, gen2 is newest
        assert_eq!(results.get(&5), Some(&"gen2_5".to_string()));
        assert_eq!(results.get(&6), Some(&"gen2_6".to_string()));
        // id=7 doesn't exist without active memtable
        assert_eq!(results.get(&7), None);
    }

    #[tokio::test]
    async fn test_lsm_scan_with_row_address() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner requesting _rowaddr
        let mut scanner =
            LsmScanner::new(base_dataset, shard_snapshots, pk_columns).with_row_address();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan with keep_addr=true (no _memtable_gen, so no MemtableGenTagExec).
        // Non-base arms wrap their scan in a ProjectionExec that NULLs `_rowaddr`:
        // per-source addresses are not meaningful to the caller. The base arm
        // leaves `_rowaddr` real. Older generations are block-list filtered.
        assert_plan_node_equals(
            plan,
            "ProjectionExec:...
  OrderedConcatExec
    UnionExec
    ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
      MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
    ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
      PkBlockFilterExec: pk_cols=[id]...
        LanceRead:...gen_2...
    ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
      PkBlockFilterExec: pk_cols=[id]...
        LanceRead:...gen_1...
    PkBlockFilterExec: pk_cols=[id]...
      LanceRead:...base/data...refine_filter=--",
        )
        .await
        .unwrap();

        // Execute and verify _rowaddr column is present
        let scanner = LsmScanner::new(
            Arc::new(
                Dataset::open(&format!("{}/base", _temp_path))
                    .await
                    .unwrap(),
            ),
            vec![],
            vec!["id".to_string()],
        )
        .with_row_address();

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Verify schema includes _rowaddr
        let schema = batches[0].schema();
        assert!(
            schema.column_with_name("_rowaddr").is_some(),
            "Schema should include _rowaddr"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_with_both_memtable_gen_and_row_address() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner requesting both _memtable_gen and _rowaddr
        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .with_memtable_gen()
            .with_row_address();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan with both with_memtable_gen=true and keep_addr=true.
        // Non-base arms wrap their SortExec in a ProjectionExec that NULLs
        // `_rowaddr`; base leaves it real (so callers can still use it for
        // `take_rows`). MemtableGenTagExec sits above the NULL projection.
        assert_plan_node_equals(
            plan,
            "ProjectionExec:...
  OrderedConcatExec
    UnionExec
    MemtableGenTagExec: gen=gen3
      ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
        MemTableDedupScanExec: projection=[id, name, _rowaddr], with_row_id=false, with_row_address=true
    MemtableGenTagExec: gen=gen2
      ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
        PkBlockFilterExec: pk_cols=[id]...
          LanceRead:...gen_2...
    MemtableGenTagExec: gen=gen1
      ProjectionExec: expr=[id@0 as id, name@1 as name, NULL as _rowaddr]
        PkBlockFilterExec: pk_cols=[id]...
          LanceRead:...gen_1...
    MemtableGenTagExec: gen=base
      PkBlockFilterExec: pk_cols=[id]...
        LanceRead:...base/data...refine_filter=--",
        )
        .await
        .unwrap();
    }

    /// Setup LSM with BTree index on the primary key for filter optimization tests.
    ///
    /// Similar to setup_multi_level_lsm but:
    /// - Active memtable has a BTree index on the `id` column
    /// - SSTables have BTree index created (enabling ScalarIndexQuery)
    async fn setup_multi_level_lsm_with_btree_index() -> (
        Arc<Dataset>,
        Vec<ShardSnapshot>,
        Option<(Uuid, InMemoryMemTables)>,
        Vec<String>,
        String,
    ) {
        use crate::index::CreateIndexBuilder;
        use lance_index::IndexType;
        use lance_index::scalar::ScalarIndexParams;

        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // Create base table with BTree index
        let base_uri = format!("{}/base", base_path);
        let base_batch = create_test_batch(&schema, &[1, 2, 3, 4, 5], "base");
        let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;

        // Create BTree index on base table
        let params = ScalarIndexParams::default();
        CreateIndexBuilder::new(&mut base_dataset, &["id"], IndexType::BTree, &params)
            .await
            .unwrap();

        // Reload dataset to pick up the index
        let base_dataset = Arc::new(Dataset::open(&base_uri).await.unwrap());

        // Create SSTable gen1 with BTree index
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let gen1_batch = create_test_batch(&schema, &[3, 4], "gen1");
        let mut gen1_dataset = create_dataset(&gen1_uri, vec![gen1_batch]).await;
        CreateIndexBuilder::new(&mut gen1_dataset, &["id"], IndexType::BTree, &params)
            .await
            .unwrap();

        // Create SSTable gen2 with BTree index
        let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
        let gen2_batch = create_test_batch(&schema, &[4, 5, 6], "gen2");
        let mut gen2_dataset = create_dataset(&gen2_uri, vec![gen2_batch]).await;
        CreateIndexBuilder::new(&mut gen2_dataset, &["id"], IndexType::BTree, &params)
            .await
            .unwrap();

        // Build shard snapshot
        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());

        // Create active memtable with BTree index
        let batch_store = Arc::new(BatchStore::with_capacity(100));
        let mut index_store = IndexStore::from_specs(
            &[MemIndexSpec::btree("id_idx", 0, "id")],
            &LanceSchema::try_from(schema.as_ref()).unwrap(),
            100,
            4,
        )
        .unwrap();
        // Reuse it as the PK index so the block-list can dedup this generation.
        index_store.enable_pk_index(&[("id".to_string(), 0)]);

        let active_batch = create_test_batch(&schema, &[5, 6, 7], "active");
        let _ = batch_store.append(active_batch.clone());

        // Index the batch with row offset 0 and batch position 0
        index_store
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();

        let index_store = Arc::new(index_store);

        let active_memtable = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store,
                index_store,
                schema: schema.clone(),
                generation: 3,
            },
            frozen: vec![],
        };

        let pk_columns = vec!["id".to_string()];
        let temp_path = temp_dir.keep().to_string_lossy().to_string();

        (
            base_dataset,
            vec![shard_snapshot],
            Some((shard_id, active_memtable)),
            pk_columns,
            temp_path,
        )
    }

    #[tokio::test]
    async fn test_lsm_scan_with_btree_index_filter() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm_with_btree_index().await;

        // Use a range filter that is semantically `id = 5` but is NOT a
        // point-lookup shape, so it exercises the union/block-list/dedup/
        // pushdown structure asserted below. (The `id = 5` *equality* shape now
        // routes to the fast point-lookup node — verified separately at the end
        // of this test.)
        let mut scanner = LsmScanner::new(
            base_dataset.clone(),
            shard_snapshots.clone(),
            pk_columns.clone(),
        )
        .filter("id >= 5 AND id <= 5")
        .unwrap();
        if let Some((shard_id, memtable)) = active_memtable.clone() {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let plan = scanner.create_plan().await.unwrap();

        // Verify plan structure with a B-tree on the memtable.
        // Instead of complex pattern matching, verify key components directly:
        use datafusion::physical_plan::displayable;
        let plan_str = format!("{}", displayable(plan.as_ref()).indent(true));

        // 1. Verify overall structure
        assert!(plan_str.contains("UnionExec"), "Should have UnionExec");
        assert!(
            plan_str.contains("PkBlockFilterExec"),
            "older generations should be block-list filtered"
        );
        assert!(
            !plan_str.contains("DeduplicateExec"),
            "filtered read must not use a cross-source DeduplicateExec"
        );

        // 2. The active arm uses the fused dedup scan: it deduplicates to
        //    newest-per-PK *before* applying the predicate, so by default it
        //    forgoes the index route (the dedup must see every version). See
        //    MemTableDedupScanExec.
        assert!(
            plan_str.contains("MemTableDedupScanExec"),
            "Active memtable should use the fused dedup scan"
        );
        assert!(
            !plan_str.contains("ScalarMemIndexExec"),
            "the active memtable's filtered read reads every row unless its filter indexes are turned on"
        );

        // 3. Verify filter pushdown to flushed and base datasets
        assert!(
            plan_str.contains("gen_2") && plan_str.contains("full_filter="),
            "gen_2 should have filter pushed down"
        );
        assert!(
            plan_str.contains("gen_1") && plan_str.contains("full_filter="),
            "gen_1 should have filter pushed down"
        );
        assert!(
            plan_str.contains("base/data") && plan_str.contains("full_filter="),
            "base table should have filter pushed down"
        );

        // Execute and verify result - should return only id=5 (from active, as it's newest)
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        // Collect results
        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        // Should only have id=5 with the active version (newest wins dedup)
        assert_eq!(results.len(), 1, "Filter should return only matching rows");
        assert_eq!(
            results.get(&5),
            Some(&"active_5".to_string()),
            "Should get newest version (active) for id=5"
        );

        // Equality shape `id = 5` routes to the fast point-lookup node and must
        // return the identical newest (active) row across the LSM levels.
        let mut routed = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .filter("id = 5")
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            routed = routed.with_in_memory_memtables(shard_id, memtable);
        }
        let routed_plan = routed.create_plan().await.unwrap();
        assert!(
            format!("{}", displayable(routed_plan.as_ref()).indent(true)).contains("OneShotStream"),
            "id = 5 must route to the fast point-lookup node"
        );
        let routed_batches: Vec<RecordBatch> = routed
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut routed_results: HashMap<i32, String> = HashMap::new();
        for batch in routed_batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                routed_results.insert(ids.value(i), names.value(i).to_string());
            }
        }
        assert_eq!(routed_results.len(), 1);
        assert_eq!(
            routed_results.get(&5),
            Some(&"active_5".to_string()),
            "routed point lookup must also return newest (active) id=5"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_with_filter_no_index() {
        // Test that filter still works correctly even without BTree index
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Create scanner with SQL filter
        // This tests that type coercion works correctly (Int64 literal -> Int32 column)
        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .filter("id = 3")
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        // Execute and verify result
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        // id=3 should return gen1 version (base had 3, gen1 updated it)
        assert_eq!(results.len(), 1);
        assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
    }

    /// End-to-end regression for the active within-generation phantom: a PK
    /// inserted then updated in one memtable so its newest version fails the
    /// predicate must NOT leak the older version that still passes.
    #[tokio::test]
    async fn test_lsm_scan_active_within_gen_phantom_suppressed() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();

        // Base has an unrelated matching row, to prove real matches survive.
        let base_uri = format!("{}/base", base_path);
        let base_dataset = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[1], "base")]).await,
        );

        let shard_id = Uuid::new_v4();
        let shard_snapshot = ShardSnapshot::new(shard_id).with_current_generation(1);

        // Active memtable: id=10 inserted ("keep") then updated to NULL within
        // the same generation; id=20 ("active_20") is a control that matches.
        let active_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 10])),
                Arc::new(StringArray::from(vec![
                    Some("keep"),
                    Some("active_20"),
                    None,
                ])),
            ],
        )
        .unwrap();
        let (batch_store, index_store) = pk_indexed(&[active_batch]);

        let in_memory = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store,
                index_store,
                schema: schema.clone(),
                generation: 1,
            },
            frozen: vec![],
        };

        let scanner = LsmScanner::new(base_dataset, vec![shard_snapshot], vec!["id".to_string()])
            .filter("name IS NOT NULL")
            .unwrap()
            .with_in_memory_memtables(shard_id, in_memory);

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut results: HashMap<i32, Option<String>> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                let name = (!names.is_null(i)).then(|| names.value(i).to_string());
                results.insert(ids.value(i), name);
            }
        }

        // id=10's newest version is NULL, so it must be absent. Pre-fix the
        // predicate dropped the NULL before dedup and the stale "keep" leaked.
        assert!(
            !results.contains_key(&10),
            "id=10 newest is NULL; stale 'keep' must not leak under name IS NOT NULL, got {:?}",
            results
        );
        assert_eq!(results.get(&1), Some(&Some("base_1".to_string())));
        assert_eq!(results.get(&20), Some(&Some("active_20".to_string())));
        assert_eq!(results.len(), 2);
    }

    #[tokio::test]
    async fn test_lsm_scan_without_base_table() {
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        // Use the same base URI the SSTables were created under, so
        // relative `gen_N` folders resolve to real datasets on disk.
        let base_uri = base_dataset.uri().to_string();
        let arrow_schema: arrow_schema::Schema = base_dataset.schema().into();
        let schema = Arc::new(arrow_schema);

        let mut scanner =
            LsmScanner::without_base_table(schema, base_uri, shard_snapshots, pk_columns);
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        // Verify the plan does not include a LanceRead for the base table.
        let plan = scanner.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_str.contains("base/data"),
            "Plan must not include base table scan, got: {}",
            plan_str
        );
        assert!(
            plan_str.contains("gen_1") && plan_str.contains("gen_2"),
            "Plan must scan SSTables, got: {}",
            plan_str
        );
        assert!(
            plan_str.contains("MemTableDedupScanExec"),
            "Plan must scan the active memtable, got: {}",
            plan_str
        );

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        // Without the base table, ids that only exist in base (1, 2) are gone.
        // The fresh tier (gen1, gen2, active) supplies the rest with newest-wins.
        assert_eq!(results.len(), 5, "Fresh tier should yield 5 unique rows");
        assert_eq!(results.get(&1), None);
        assert_eq!(results.get(&2), None);
        assert_eq!(results.get(&3), Some(&"gen1_3".to_string()));
        assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
        assert_eq!(results.get(&5), Some(&"active_5".to_string()));
        assert_eq!(results.get(&6), Some(&"active_6".to_string()));
        assert_eq!(results.get(&7), Some(&"active_7".to_string()));
    }

    #[tokio::test]
    async fn test_lsm_scan_without_base_table_with_filter() {
        // Exercises filter() on a scanner built via without_base_table(): the
        // filter must parse against the supplied schema (no base dataset to
        // borrow one from) and push down to the fresh-tier sources.
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        let base_uri = base_dataset.uri().to_string();
        let arrow_schema: arrow_schema::Schema = base_dataset.schema().into();
        let schema = Arc::new(arrow_schema);

        let mut scanner =
            LsmScanner::without_base_table(schema, base_uri, shard_snapshots, pk_columns)
                .filter("id > 3")
                .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut results: HashMap<i32, String> = HashMap::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = batch
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                results.insert(ids.value(i), names.value(i).to_string());
            }
        }

        // id<=3 excluded by filter; id=1,2 also absent because base is excluded.
        // Fresh tier with newest-wins: gen2_4, active_5, active_6, active_7.
        assert_eq!(results.len(), 4);
        assert_eq!(results.get(&4), Some(&"gen2_4".to_string()));
        assert_eq!(results.get(&5), Some(&"active_5".to_string()));
        assert_eq!(results.get(&6), Some(&"active_6".to_string()));
        assert_eq!(results.get(&7), Some(&"active_7".to_string()));
    }

    #[tokio::test]
    async fn test_lsm_scan_without_base_table_no_sstable_no_active() {
        // No base, no SSTable, no active → empty result, valid plan.
        let schema = create_pk_schema();
        let scanner = LsmScanner::without_base_table(
            schema,
            "memory:///fresh-tier-empty",
            vec![],
            vec!["id".to_string()],
        );

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0);
    }

    #[tokio::test]
    async fn test_lsm_scan_projection_with_system_columns() {
        // Regression: system columns in projection used to either error in
        // the active-arm MemTableScanner or get silently dropped. Verify
        // they're now surfaced at the requested position.
        use lance_core::is_system_column;

        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .project(&["id", "_rowoffset", "name", "_rowaddr", "_rowid"])
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .expect("plan must execute when system columns are in projection")
            .try_collect()
            .await
            .expect("collecting batches must not fail");

        assert!(!batches.is_empty(), "expected at least one batch");
        let out_schema = batches[0].schema();
        let names: Vec<&str> = out_schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(
            names,
            vec!["id", "_rowoffset", "name", "_rowaddr", "_rowid"],
            "system columns must appear at the user's requested position"
        );
        for sys in ["_rowoffset", "_rowaddr", "_rowid"] {
            assert!(is_system_column(sys));
        }

        // setup_multi_level_lsm: base=[1,2,3,4,5], gen1=[3,4], gen2=[4,5,6],
        // active=[5,6,7]. Dedup picks the newest generation per pk:
        //   id=1,2 → base (2 rows, real `_rowaddr`)
        //   id=3   → gen1   (1 row,  NULL  `_rowaddr`)
        //   id=4   → gen2   (1 row,  NULL  `_rowaddr`)
        //   id=5,6 → active (2 rows, NULL  `_rowaddr`)
        //   id=7   → active (1 row,  NULL  `_rowaddr`)
        // Total 7 rows, 2 real / 5 NULL `_rowaddr`. `_rowid` and
        // `_rowoffset` are NULL everywhere (no opt-in / no scanner support).
        let mut rowaddr_real = 0usize;
        let mut rowaddr_null = 0usize;
        let mut rowid_null = 0usize;
        let mut rowoffset_null = 0usize;
        let mut total = 0usize;
        for batch in &batches {
            let rowaddr = batch.column_by_name("_rowaddr").unwrap();
            let rowid = batch.column_by_name("_rowid").unwrap();
            let rowoffset = batch.column_by_name("_rowoffset").unwrap();
            for i in 0..batch.num_rows() {
                total += 1;
                if rowaddr.is_null(i) {
                    rowaddr_null += 1;
                } else {
                    rowaddr_real += 1;
                }
                if rowid.is_null(i) {
                    rowid_null += 1;
                }
                if rowoffset.is_null(i) {
                    rowoffset_null += 1;
                }
            }
        }
        assert_eq!(total, 7, "expected 7 unique pks after dedup");
        assert_eq!(
            rowaddr_real, 2,
            "expected 2 rows (id=1,2) with real `_rowaddr` from base"
        );
        assert_eq!(
            rowaddr_null, 5,
            "expected 5 rows (id=3-7) with NULL `_rowaddr` from non-base sources"
        );
        assert_eq!(rowid_null, total, "_rowid must be NULL for every row");
        assert_eq!(
            rowoffset_null, total,
            "_rowoffset must be NULL for every row"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_projection_with_rowid_only_no_rowaddr() {
        // Test 4: when only `_rowid` (not `_rowaddr`) is requested, the
        // canonical-projection wrap activates (system column triggers it),
        // but the per-arm `null_columns(_rowaddr)` wrap stays off
        // (`keep_row_address` remains false). `_rowid` ends up NULL for
        // every row because no arm opts into `with_row_id()` in this
        // planner (a base-only opt-in would mismatch the union schema).
        let (base_dataset, shard_snapshots, active_memtable, pk_columns, _temp_path) =
            setup_multi_level_lsm().await;

        let mut scanner = LsmScanner::new(base_dataset, shard_snapshots, pk_columns)
            .project(&["id", "_rowid", "name"])
            .unwrap();
        if let Some((shard_id, memtable)) = active_memtable {
            scanner = scanner.with_in_memory_memtables(shard_id, memtable);
        }

        let plan = scanner.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        // Canonical wrap activates for the user-requested `_rowid`.
        assert!(
            plan_str.contains("ProjectionExec"),
            "expected canonical projection wrap, got:\n{plan_str}",
        );
        // The per-arm `null_columns(_rowaddr)` wrap is gated on
        // `keep_row_address`, which stays false here. So no
        // `NULL as _rowaddr` projection should appear.
        assert!(
            !plan_str.contains("NULL as _rowaddr"),
            "no per-arm `_rowaddr` NULL'ing expected when caller didn't ask for `_rowaddr`, got:\n{plan_str}",
        );

        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut total = 0usize;
        let mut rowid_null = 0usize;
        for batch in &batches {
            let rowid = batch.column_by_name("_rowid").unwrap();
            for i in 0..batch.num_rows() {
                total += 1;
                if rowid.is_null(i) {
                    rowid_null += 1;
                }
            }
        }
        assert_eq!(total, 7, "expected 7 unique pks after dedup");
        assert_eq!(
            rowid_null, total,
            "_rowid must be NULL for every row (no opt-in)"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_empty_plan_with_system_columns() {
        // Test 5 (planner.rs slice): with no sources, the empty plan must
        // still expose user-requested system columns at the requested
        // position in the canonical schema.
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let schema: super::SchemaRef = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));

        let scanner =
            LsmScanner::without_base_table(schema, base_uri, vec![], vec!["id".to_string()])
                .project(&["id", "_rowaddr", "name", "_rowid"])
                .unwrap();
        let plan = scanner.create_plan().await.unwrap();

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
            "empty plan must honor user column order including system columns"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_filter_referencing_rowaddr_is_rejected() {
        // Test 6 (planner.rs slice): documents that `LsmScanner::filter()`
        // rejects system-column references at parse time. The active-arm
        // `MemTableScanner` couldn't handle `_rowaddr` in a filter anyway,
        // and the higher-level builder validates the filter against the
        // user schema before any per-arm planning happens. Pin this
        // behavior so it doesn't silently regress to a panic deeper in the
        // pipeline.
        let (base_dataset, shard_snapshots, pk_columns, _temp_path) = {
            let (b, s, _a, p, t) = setup_multi_level_lsm().await;
            (b, s, p, t)
        };

        let result =
            LsmScanner::new(base_dataset, shard_snapshots, pk_columns).filter("_rowaddr > 0");
        let err = result.expect_err("filter referencing `_rowaddr` must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("_rowaddr"),
            "rejection message should mention the offending column, got: {msg}",
        );
    }

    // ----- tombstone (delete) filtered-read tests -----

    /// Memtable / generation schema: base (`id`, `name`) + `_tombstone`.
    fn ts_pk_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);
        Arc::new(ArrowSchema::new(vec![
            id,
            Field::new("name", DataType::Utf8, true),
            Field::new(crate::dataset::mem_wal::TOMBSTONE, DataType::Boolean, false),
        ]))
    }

    /// Build a `_tombstone`-bearing batch from `(id, name, tombstone)` rows.
    fn ts_batch(schema: &Arc<ArrowSchema>, rows: &[(i32, Option<&str>, bool)]) -> RecordBatch {
        let ids: Vec<i32> = rows.iter().map(|(i, _, _)| *i).collect();
        let names: Vec<Option<String>> = rows
            .iter()
            .map(|(_, n, _)| n.map(|s| s.to_string()))
            .collect();
        let ts: Vec<bool> = rows.iter().map(|(_, _, t)| *t).collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(names)),
                Arc::new(arrow_array::BooleanArray::from(ts)),
            ],
        )
        .unwrap()
    }

    fn collect_sorted_ids(batches: &[RecordBatch]) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        for b in batches {
            let arr = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            ids.extend((0..arr.len()).map(|i| arr.value(i)));
        }
        ids.sort_unstable();
        ids
    }

    #[tokio::test]
    async fn test_lsm_scan_active_tombstone_masks_base() {
        // Active gen tombstones id=2 (present in base) and adds real id=4. The
        // result drops id=2 (block-list masks the base row; the active arm's
        // folded `NOT _tombstone` drops the tombstone itself) and never
        // surfaces the tombstone row.
        let base_schema = create_pk_schema();
        let mem_schema = ts_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &[1, 2, 3], "base")],
            )
            .await,
        );

        let active_batch = ts_batch(
            &mem_schema,
            &[(4, Some("active_4"), false), (2, None, true)],
        );
        let (bs, ix) = pk_indexed(&[active_batch]);
        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: bs,
                        index_store: ix,
                        schema: mem_schema,
                        generation: 2,
                    },
                    frozen: vec![],
                },
            );
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            collect_sorted_ids(&batches),
            vec![1, 3, 4],
            "id=2 deleted; tombstone row not surfaced"
        );
    }

    /// Across a base table, a flushed generation, and frozen and active
    /// memtables, a scan from the memtables' filter indexes returns what
    /// reading every row returns, with and without a projection, limit and
    /// offset. That the indexes answer like reading every row is checked over
    /// many rounds at the memtable seam, in
    /// `memtable_filter_indexes_answer_like_reading_every_row`.
    #[tokio::test]
    async fn test_lsm_scan_from_memtable_filter_indexes_answers_like_a_full_read() {
        use crate::dataset::mem_wal::TOMBSTONE;
        use crate::dataset::mem_wal::index::MemIndexSpec;
        use crate::dataset::mem_wal::memtable::scanner::newest_checks;
        use crate::dataset::mem_wal::wal::WriterCursors;
        use arrow_array::BooleanArray;
        use lance_core::datatypes::Schema as LanceSchema;

        const FILTERS: [&str; 11] = [
            "cat BETWEEN 30 AND 10",
            "cat > 20 AND cat <= 20",
            "cat = 3",
            "cat IN (1, 2)",
            "name = 'n2'",
            "cat > 30 AND name = 'n1'",
            "cat = 3 OR name = 'n4'",
            "name IS NULL",
            "cat < 3",
            "cat = 3 AND id > 100",
            "cat = 3 AND name LIKE 'n%'",
        ];
        let pk_field = || {
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                "lance-schema:unenforced-primary-key".to_string(),
                "true".to_string(),
            )]))
        };
        let disk_schema = Arc::new(ArrowSchema::new(vec![
            pk_field(),
            Field::new("name", DataType::Utf8, true),
            Field::new("cat", DataType::Int32, true),
        ]));
        let mem_schema = Arc::new(ArrowSchema::new(vec![
            pk_field(),
            Field::new("name", DataType::Utf8, true),
            Field::new("cat", DataType::Int32, true),
            Field::new(TOMBSTONE, DataType::Boolean, false),
        ]));
        let lance_schema = LanceSchema::try_from(mem_schema.as_ref()).unwrap();

        let mut seed: u64 = 0x15a;
        let mut next = |bound: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        // (id, name, cat, deleted) rows.
        type Row = (i32, Option<String>, Option<i32>, bool);
        let rows = |next: &mut dyn FnMut(u64) -> u64, count: usize, deletes: bool| -> Vec<Row> {
            (0..count)
                .map(|_| {
                    let deleted = deletes && next(6) == 0;
                    let name = (!deleted && next(12) != 0).then(|| format!("n{}", next(30)));
                    let cat = (!deleted && next(12) != 0).then(|| next(40) as i32);
                    (next(400) as i32, name, cat, deleted)
                })
                .collect()
        };
        let disk_batch = |rows: &[Row]| {
            RecordBatch::try_new(
                disk_schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                    Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1.clone()))),
                    Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.2))),
                ],
            )
            .unwrap()
        };
        let mem_batch = |rows: &[Row]| {
            RecordBatch::try_new(
                mem_schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                    Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1.clone()))),
                    Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.2))),
                    Arc::new(BooleanArray::from_iter(rows.iter().map(|r| Some(r.3)))),
                ],
            )
            .unwrap()
        };
        let memtable = |batches: &[RecordBatch], durable: Option<usize>| {
            let mut indexes = IndexStore::from_specs(
                &[
                    MemIndexSpec::btree("name_idx", 1, "name"),
                    MemIndexSpec::btree("cat_idx", 2, "cat"),
                ],
                &lance_schema,
                1024,
                64,
            )
            .unwrap();
            indexes.enable_pk_index(&[("id".to_string(), 0)]);
            let cursors = Arc::new(WriterCursors::new(true));
            indexes.set_durability(cursors.clone(), 0);
            let store = Arc::new(BatchStore::with_capacity(64));
            for (position, batch) in batches.iter().enumerate() {
                let (_, offset, _) = store.append(batch.clone()).unwrap();
                indexes
                    .insert_with_batch_position(batch, offset, Some(position))
                    .unwrap();
            }
            cursors.advance_durable(durable.unwrap_or(batches.len()));
            (store, Arc::new(indexes))
        };

        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base_rows = rows(&mut next, 300, false);
        let base = Arc::new(create_dataset(&base_uri, vec![disk_batch(&base_rows)]).await);
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(&gen1_uri, vec![disk_batch(&rows(&mut next, 100, false))]).await;
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string());

        const ROUNDS: usize = 2;
        let (mut checked, mut index_reads) = (0, 0);
        for round in 0..ROUNDS {
            let frozen_batches: Vec<RecordBatch> = (0..4)
                .map(|_| mem_batch(&rows(&mut next, 60, true)))
                .collect();
            let active_count = 1 + next(4) as usize;
            let active_batches: Vec<RecordBatch> = (0..active_count)
                .map(|_| mem_batch(&rows(&mut next, 60, true)))
                .collect();
            let durable = next(active_count as u64 + 1) as usize;
            let (frozen_store, frozen_index) = memtable(&frozen_batches, None);
            let (active_store, active_index) = memtable(&active_batches, Some(durable));
            let in_memory = InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store: active_store,
                    index_store: active_index,
                    schema: mem_schema.clone(),
                    generation: 3,
                },
                frozen: vec![InMemoryMemTableRef {
                    batch_store: frozen_store,
                    index_store: frozen_index,
                    schema: mem_schema.clone(),
                    generation: 2,
                }],
            };

            let projected_limit = [(Some(3), None), (Some(4), Some(2))][round];
            for filter in FILTERS {
                for (projection, (limit, offset)) in [
                    (None, (None, None)),
                    (Some(vec!["id", "cat"]), projected_limit),
                ] {
                    let read = |enabled: bool| {
                        let mut scanner = LsmScanner::new(
                            base.clone(),
                            vec![snapshot.clone()],
                            vec!["id".to_string()],
                        )
                        .with_in_memory_memtables(shard_id, in_memory.clone())
                        .with_memtable_filter_indexes(enabled)
                        .filter(filter)
                        .unwrap();
                        if let Some(columns) = &projection {
                            scanner = scanner.project(columns).unwrap();
                        }
                        let scanner = scanner.limit(limit, offset).unwrap();
                        async move {
                            let plan = scanner.create_plan().await.unwrap();
                            let shown = datafusion::physical_plan::displayable(plan.as_ref())
                                .indent(true)
                                .to_string();
                            assert_eq!(shown.contains("newest_only=true"), enabled, "{shown}");
                            let ctx = datafusion::prelude::SessionContext::new();
                            let batches =
                                datafusion::physical_plan::collect(plan.clone(), ctx.task_ctx())
                                    .await
                                    .unwrap();
                            let mut out: Vec<(i32, Option<i32>)> = Vec::new();
                            for batch in &batches {
                                let id = batch.column_by_name("id").unwrap();
                                let id = id.as_any().downcast_ref::<Int32Array>().unwrap();
                                let cat = batch.column_by_name("cat").unwrap();
                                let cat = cat.as_any().downcast_ref::<Int32Array>().unwrap();
                                for row in 0..batch.num_rows() {
                                    out.push((
                                        id.value(row),
                                        cat.is_valid(row).then(|| cat.value(row)),
                                    ));
                                }
                            }
                            out.sort_unstable();
                            (out, newest_checks(&plan))
                        }
                    };
                    let context = format!(
                        "round {round}, filter {filter}, projection {projection:?}, limit {limit:?}, offset {offset:?}"
                    );
                    let (full, checks) = read(false).await;
                    assert_eq!(checks, 0, "{context}: the setting is off");
                    let (from_indexes, checks) = read(true).await;
                    if checks > 0 {
                        index_reads += 1;
                    }
                    if limit.is_none() {
                        assert_eq!(from_indexes, full, "{context}");
                    } else {
                        // An unordered limit may return any rows that match,
                        // each key once.
                        assert_eq!(from_indexes.len(), full.len(), "{context}");
                        let mut ids: Vec<i32> = from_indexes.iter().map(|row| row.0).collect();
                        ids.dedup();
                        assert_eq!(ids.len(), from_indexes.len(), "{context}: a key twice");
                        let mut all =
                            read_all(&base, &snapshot, shard_id, &in_memory, filter).await;
                        all.sort_unstable();
                        for row in &from_indexes {
                            assert!(all.contains(row), "{context}: {row:?} does not match");
                        }
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, ROUNDS * FILTERS.len() * 2);
        assert!(
            index_reads * 2 > checked,
            "most reads must take the index route: {index_reads} of {checked}"
        );

        async fn read_all(
            base: &Arc<Dataset>,
            snapshot: &ShardSnapshot,
            shard_id: Uuid,
            in_memory: &InMemoryMemTables,
            filter: &str,
        ) -> Vec<(i32, Option<i32>)> {
            let batches: Vec<RecordBatch> =
                LsmScanner::new(base.clone(), vec![snapshot.clone()], vec!["id".to_string()])
                    .with_in_memory_memtables(shard_id, in_memory.clone())
                    .filter(filter)
                    .unwrap()
                    .try_into_stream()
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
            let mut out = Vec::new();
            for batch in &batches {
                let id = batch.column_by_name("id").unwrap();
                let id = id.as_any().downcast_ref::<Int32Array>().unwrap();
                let cat = batch.column_by_name("cat").unwrap();
                let cat = cat.as_any().downcast_ref::<Int32Array>().unwrap();
                for row in 0..batch.num_rows() {
                    out.push((id.value(row), cat.is_valid(row).then(|| cat.value(row))));
                }
            }
            out
        }
    }

    #[tokio::test]
    async fn test_lsm_scan_limit_refills_after_active_tombstone_shadows_base() {
        let base_schema = create_pk_schema();
        let mem_schema = ts_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &[1, 2, 3], "base")],
            )
            .await,
        );

        let active_batch = ts_batch(&mem_schema, &[(1, None, true)]);
        let (batch_store, index_store) = pk_indexed(&[active_batch]);
        let scanner = LsmScanner::new(base, vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: mem_schema,
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
            .limit(Some(2), None)
            .unwrap();

        let batch = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            collect_sorted_ids(&[batch]),
            vec![2, 3],
            "the base scan must continue past the shadowed row to fill the limit"
        );
    }

    #[tokio::test]
    async fn test_lsm_scan_sstable_tombstone_masks_base() {
        // A tombstone living in an SSTable masks the older base row by
        // PK presence (block-list) and is itself dropped by the folded predicate.
        let base_schema = create_pk_schema();
        let mem_schema = ts_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_path = temp.path().to_str().unwrap();
        let base_uri = format!("{}/base", base_path);
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &[1, 2, 3], "base")],
            )
            .await,
        );

        // SSTable gen 1 holds only a tombstone for id=2 (written with the
        // `_tombstone` schema, so the SSTable arm folds `NOT _tombstone`).
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(&gen1_uri, vec![ts_batch(&mem_schema, &[(2, None, true)])]).await;
        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let scanner = LsmScanner::new(base, vec![shard_snapshot], vec!["id".to_string()]);
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            collect_sorted_ids(&batches),
            vec![1, 3],
            "id=2 deleted via an SSTable tombstone"
        );
    }

    /// `count_rows` plans its own scan, without the caller's projection; it
    /// must count what the scan returns across base, an SSTable and the
    /// active memtable: an overwritten key once, a deleted key not at all,
    /// and a filter on a column the projection leaves out.
    #[tokio::test]
    async fn test_lsm_count_rows_matches_scan_across_sources() {
        let base_schema = create_pk_schema();
        let mem_schema = ts_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &[1, 2, 3, 4, 5], "base")],
            )
            .await,
        );
        // SSTable gen 1 overwrites id=3 and deletes id=4.
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(
            &gen1_uri,
            vec![ts_batch(
                &mem_schema,
                &[(3, Some("gen1_3"), false), (4, None, true)],
            )],
        )
        .await;
        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        // The active memtable overwrites id=1, deletes id=5 and adds id=6.
        let active_batch = ts_batch(
            &mem_schema,
            &[
                (1, Some("active_1"), false),
                (5, None, true),
                (6, Some("active_6"), false),
            ],
        );
        let (bs, ix) = pk_indexed(&[active_batch]);
        let scanner = |filter: &str, offset: Option<i64>| {
            LsmScanner::new(
                base.clone(),
                vec![shard_snapshot.clone()],
                vec!["id".to_string()],
            )
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: bs.clone(),
                        index_store: ix.clone(),
                        schema: mem_schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![],
                },
            )
            .project(&["name"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .limit(None, offset)
            .unwrap()
        };

        // Live keys: 1 (active), 2 (base), 3 (gen 1), 6 (active). The
        // projection leaves out the key.
        for (filter, offset, expected) in [
            ("id > 0", None, 4),
            ("name != 'base_2'", None, 3),
            ("name LIKE 'base%'", None, 1),
            ("id = 3", None, 1),
            ("id IN (1, 4, 5, 6)", None, 2),
            ("id > 0", Some(1), 3),
        ] {
            if filter.starts_with("id =") || filter.starts_with("id IN") {
                let plan = scanner(filter, offset).create_plan().await.unwrap();
                let plan = datafusion::physical_plan::displayable(plan.as_ref())
                    .indent(true)
                    .to_string();
                assert!(
                    plan.contains("OneShotStream"),
                    "{filter} must take the point-lookup route:\n{plan}"
                );
            }
            let batches: Vec<RecordBatch> = scanner(filter, offset)
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(rows, expected, "scan, {filter}, offset {offset:?}");
            assert_eq!(
                scanner(filter, offset).count_rows().await.unwrap(),
                expected as u64,
                "count_rows, {filter}, offset {offset:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_lsm_scan_tombstone_does_not_consume_limit() {
        // A single (newest) SSTable holds both tombstones and live
        // rows. With LIMIT 2 the folded `NOT _tombstone` runs *before* the
        // per-source pushdown limit, so the limit counts only live rows — we get
        // 2 live rows, not 0 (which is what a post-limit tombstone filter, or a
        // limit that counted the tombstones, would yield).
        let base_schema = create_pk_schema();
        let mem_schema = ts_pk_schema();
        let temp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp.path().to_str().unwrap());

        // gen_1 file order: two tombstones first, then two live rows.
        let shard_id = Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(
            &gen1_uri,
            vec![ts_batch(
                &mem_schema,
                &[
                    (1, None, true),
                    (2, None, true),
                    (3, Some("live_3"), false),
                    (4, Some("live_4"), false),
                ],
            )],
        )
        .await;
        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let scanner = LsmScanner::without_base_table(
            base_schema,
            base_uri,
            vec![shard_snapshot],
            vec!["id".to_string()],
        )
        .limit(Some(2), None)
        .unwrap();
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let ids = collect_sorted_ids(&batches);
        assert_eq!(
            ids.len(),
            2,
            "limit honored with live rows only, got {:?}",
            ids
        );
        assert!(
            !ids.contains(&1) && !ids.contains(&2),
            "deleted ids must not appear, got {:?}",
            ids
        );
    }

    /// A row that becomes visible in the active memtable while a scan is being
    /// planned must not be returned alongside the older copy it replaces: the
    /// block lists and the memtable arm read the memtable at one count.
    #[tokio::test]
    async fn test_lsm_scan_write_during_planning_returns_key_once() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = Uuid::new_v4();

        // Gen 1 (SSTable) holds id=1; the active gen 2 holds only id=2.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(&gen1_uri, vec![create_test_batch(&schema, &[1], "gen1")]).await;
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let (batch_store, index_store) = pk_indexed(&[create_test_batch(&schema, &[2], "active")]);
        let memtables = InMemoryMemTables {
            active: InMemoryMemTableRef {
                batch_store: batch_store.clone(),
                index_store: index_store.clone(),
                schema: schema.clone(),
                generation: 2,
            },
            frozen: vec![],
        };

        // The concurrent write: a new version of id=1, appended and indexed so
        // the active memtable's visible count grows mid-plan.
        let update = create_test_batch(&schema, &[1], "update");
        let write = {
            let batch_store = batch_store.clone();
            let index_store = index_store.clone();
            move || {
                let (position, offset, _) = batch_store.append(update.clone()).unwrap();
                index_store
                    .insert_with_batch_position(&update, offset, Some(position))
                    .unwrap();
            }
        };
        let cache = Arc::new(RunOnOpen::new(1, write));

        let batches: Vec<RecordBatch> = LsmScanner::without_base_table(
            schema.clone(),
            base_uri,
            vec![snapshot],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(shard_id, memtables)
        .with_sstable_cache(cache.clone())
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
        assert!(cache.has_run(), "the write must land during planning");
        assert_eq!(
            collect_sorted_ids(&batches),
            vec![1, 2],
            "each key must be returned once"
        );
    }

    /// What a scan, a count, a fresh-tier membership check and a point lookup
    /// over `base` and `snapshot` return for keys 1, 2 and 3.
    async fn read_lsm(
        base: Arc<Dataset>,
        snapshot: &ShardSnapshot,
        dir_id: &str,
    ) -> (Vec<(i32, String)>, u64, Vec<bool>, Option<String>) {
        let pk_columns = vec!["id".to_string()];
        let scanner = LsmScanner::new(base.clone(), vec![snapshot.clone()], pk_columns.clone())
            .with_mem_wal_dir_id(dir_id);
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let names = batch["name"].as_string::<i32>();
        let mut rows: Vec<_> = (0..batch.num_rows())
            .map(|i| (ids.value(i), names.value(i).to_string()))
            .collect();
        rows.sort();
        let count = scanner.count_rows().await.unwrap();
        let shadowed = scanner
            .contains_pks(&record_batch!(("id", Int32, [1, 2, 3])).unwrap())
            .await
            .unwrap();

        let collector = LsmDataSourceCollector::new(base.clone(), vec![snapshot.clone()])
            .with_mem_wal_dir_id(dir_id);
        let planner =
            LsmPointLookupPlanner::new(collector, pk_columns, create_pk_schema()).unwrap();
        let looked_up = planner
            .lookup(&[ScalarValue::Int32(Some(1))], None)
            .await
            .unwrap()
            .map(|batch| batch["name"].as_string::<i32>().value(0).to_string());
        (rows, count, shadowed, looked_up)
    }

    /// A compactor records in the base table's MemWAL index the newest
    /// generation it merged from each shard. The shard manifest keeps listing
    /// that SSTable until it is garbage collected, but reads must skip it: its
    /// rows are in the base table, and its positive generation would let them
    /// outrank later base-table changes to the same keys.
    #[tokio::test]
    async fn test_lsm_reads_skip_compacted_sstables() {
        let schema = create_pk_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let mut base = create_dataset(
            &base_uri,
            vec![create_test_batch(&schema, &[1, 2, 3], "base")],
        )
        .await;
        base.initialize_mem_wal().execute().await.unwrap();
        let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
        let before_compaction = Arc::new(base);

        let shard_id = Uuid::new_v4();
        let gen1 = create_test_batch(&schema, &[1, 2], "gen1");
        let gen1_uri = sstable_uri(&base_uri, &dir_id, &shard_id, "gen_1");
        create_dataset(&gen1_uri, vec![gen1.clone()]).await;
        let gen2_uri = sstable_uri(&base_uri, &dir_id, &shard_id, "gen_2");
        create_dataset(&gen2_uri, vec![create_test_batch(&schema, &[2], "gen2")]).await;
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());

        // Compact generation 1, then delete one of its keys in the base table.
        MergeInsertBuilder::try_new(before_compaction.clone(), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .mark_sstables_as_compacted(dir_id.clone(), vec![CompactedSsTable::new(shard_id, 1)])
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                vec![Ok(gen1)],
                schema.clone(),
            )))
            .await
            .unwrap();
        let mut after_compaction = Dataset::open(&base_uri).await.unwrap();
        after_compaction.delete("id = 1").await.unwrap();

        // The base version read before compaction still needs generation 1.
        assert_eq!(
            Box::pin(read_lsm(before_compaction, &snapshot, &dir_id)).await,
            (
                vec![
                    (1, "gen1_1".to_string()),
                    (2, "gen2_2".to_string()),
                    (3, "base_3".to_string()),
                ],
                3,
                vec![true, true, false],
                Some("gen1_1".to_string()),
            )
        );
        assert_eq!(
            Box::pin(read_lsm(Arc::new(after_compaction), &snapshot, &dir_id)).await,
            (
                vec![(2, "gen2_2".to_string()), (3, "base_3".to_string())],
                2,
                vec![false, true, false],
                None,
            )
        );
    }

    /// A base of `base_rows` ids, and per shard `per_shard` SSTables (a tenth
    /// of their rows tombstones) and a memtable. Keys overlap across shards.
    /// Returns a scanner factory and the rows a scan must return, as
    /// `(id, name)`.
    async fn key_map_store(
        root: &str,
        base_rows: i32,
        shards: u128,
        per_shard: u64,
    ) -> (impl Fn() -> LsmScanner, Vec<(i32, String)>) {
        let base_schema = create_pk_schema();
        let ts_schema = ts_pk_schema();
        let base_uri = format!("{root}/base");
        let base_ids: Vec<i32> = (0..base_rows).collect();
        let base = Arc::new(
            create_dataset(
                &base_uri,
                vec![create_test_batch(&base_schema, &base_ids, "base")],
            )
            .await,
        );
        let mut seed = shards as u64 * 31 + per_shard;
        let mut below = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let mut snapshots = Vec::new();
        let mut memtables = Vec::new();
        let mut expected = Vec::new();
        let mut in_any_shard = std::collections::HashSet::new();
        for shard in 1..=shards {
            let shard_id = Uuid::from_u128(shard);
            // Newest version per id in this shard: `None` is a tombstone.
            let mut newest: HashMap<i32, Option<String>> = HashMap::new();
            let mut snapshot = ShardSnapshot::new(shard_id).with_current_generation(per_shard + 1);
            for generation in 1..=per_shard {
                let mut rows: Vec<(i32, String, bool)> = Vec::new();
                for id in 0..base_rows + 200 {
                    if below(100) < 5 {
                        rows.push((id, format!("s{shard}g{generation}_{id}"), below(10) == 0));
                    }
                }
                let batch = ts_batch(
                    &ts_schema,
                    &rows
                        .iter()
                        .map(|(id, name, tombstone)| (*id, Some(name.as_str()), *tombstone))
                        .collect::<Vec<_>>(),
                );
                let uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_{generation}");
                create_dataset(&uri, vec![batch]).await;
                snapshot = snapshot.with_sstable(generation, format!("gen_{generation}"));
                for (id, name, tombstone) in rows {
                    newest.insert(id, (!tombstone).then_some(name));
                }
            }
            let ids: Vec<i32> = (0..base_rows + 200).filter(|_| below(100) < 2).collect();
            let prefix = format!("s{shard}m");
            for &id in &ids {
                newest.insert(id, Some(format!("{prefix}_{id}")));
            }
            let (batch_store, index_store) =
                pk_indexed(&[create_test_batch(&base_schema, &ids, &prefix)]);
            memtables.push((
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: base_schema.clone(),
                        generation: per_shard + 1,
                    },
                    frozen: vec![],
                },
            ));
            snapshots.push(snapshot);
            for (id, name) in newest {
                in_any_shard.insert(id);
                if let Some(name) = name {
                    expected.push((id, name));
                }
            }
        }
        expected.extend(
            base_ids
                .into_iter()
                .filter(|id| !in_any_shard.contains(id))
                .map(|id| (id, format!("base_{id}"))),
        );
        expected.sort();
        let scanner = move || {
            let mut scanner =
                LsmScanner::new(base.clone(), snapshots.clone(), vec!["id".to_string()]);
            for (shard_id, memtable) in &memtables {
                scanner = scanner.with_in_memory_memtables(*shard_id, memtable.clone());
            }
            scanner
        };
        (scanner, expected)
    }

    fn id_name_rows(batches: &[RecordBatch]) -> Vec<(i32, String)> {
        batches
            .iter()
            .flat_map(|batch| {
                let ids = batch["id"].as_primitive::<Int32Type>().clone();
                let names = batch["name"].as_string::<i32>().clone();
                (0..batch.num_rows()).map(move |row| (ids.value(row), names.value(row).to_string()))
            })
            .collect()
    }

    fn block_filters(plan: &Arc<dyn ExecutionPlan>, found: &mut Vec<Arc<dyn ExecutionPlan>>) {
        if plan.downcast_ref::<PkBlockFilterExec>().is_some() {
            found.push(plan.clone());
        }
        for child in plan.children() {
            block_filters(child, found);
        }
    }

    fn metric_sum(filters: &[Arc<dyn ExecutionPlan>], name: &str) -> usize {
        filters
            .iter()
            .filter_map(|filter| filter.metrics()?.sum_by_name(name))
            .map(|value| value.as_usize())
            .sum()
    }

    /// The scan returns each key's newest live version per shard, and base
    /// rows no shard holds. An unfiltered scan tests every row against one
    /// map of the SSTables' keys, so it makes no B-tree probe and inserts each
    /// SSTable key once, however many SSTables a shard has. Limit and offset
    /// page through the full scan's order, and a filtered scan agrees too.
    #[rstest]
    #[case::one_shard_two_sstables(1, 2)]
    #[case::one_shard_eight_sstables(1, 8)]
    #[case::four_shards_two_sstables(4, 2)]
    #[tokio::test]
    async fn test_lsm_scan_key_map_across_shards(#[case] shards: u128, #[case] per_shard: u64) {
        let temp = tempfile::tempdir().unwrap();
        let base_rows = 3000;
        let (scanner, expected) =
            key_map_store(temp.path().to_str().unwrap(), base_rows, shards, per_shard).await;

        let plan = scanner().create_plan().await.unwrap();
        let batches: Vec<RecordBatch> = plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let full = id_name_rows(&batches);
        let mut sorted = full.clone();
        sorted.sort();
        assert_eq!(sorted, expected);

        let mut filters = Vec::new();
        block_filters(&plan, &mut filters);
        assert_eq!(metric_sum(&filters, "probed_rows"), 0);
        assert!(metric_sum(&filters, "mapped_rows") >= base_rows as usize);
        let sstable_rows: usize = futures::future::join_all((1..=shards).flat_map(|shard| {
            let root = temp.path().to_str().unwrap().to_string();
            (1..=per_shard).map(move |generation| {
                let uri = format!(
                    "{root}/base/_mem_wal/{}/gen_{generation}",
                    Uuid::from_u128(shard)
                );
                async move {
                    Dataset::open(&uri)
                        .await
                        .unwrap()
                        .count_rows(None)
                        .await
                        .unwrap()
                }
            })
        }))
        .await
        .into_iter()
        .sum();
        assert_eq!(metric_sum(&filters, "inserted_keys"), sstable_rows);

        for (offset, limit) in [(0, 7), (5, 50), (full.len() / 2, 100)] {
            let page = id_name_rows(&[scanner()
                .limit(Some(limit as i64), Some(offset as i64))
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()]);
            let end = (offset + limit).min(full.len());
            assert_eq!(page, full[offset..end], "offset {offset}, limit {limit}");
        }

        let filtered = scanner().filter("id >= 10").unwrap();
        let mut rows = id_name_rows(&[filtered.try_into_batch().await.unwrap()]);
        rows.sort();
        let expected: Vec<_> = expected.into_iter().filter(|(id, _)| *id >= 10).collect();
        assert_eq!(rows, expected);
    }
}
