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
    ROW_ADDRESS_COLUMN,
};
use super::generation_read::{GenerationRead, filter_above, memtable_matches_table};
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
pub(crate) const SOURCE_SCAN_BUILD_CONCURRENCY: usize = 16;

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
            // Plain scans refill exactly, so keep the approximate-search
            // under-fetch warning disabled with k = 0.
            let scan = match blocked {
                Some(set) if !self.pk_columns.is_empty() => Arc::new(PkBlockFilterExec::new(
                    scan,
                    self.pk_columns.clone(),
                    set,
                    0,
                ))
                    as Arc<dyn ExecutionPlan>,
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
