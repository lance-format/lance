// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector search planner for LSM scanner.
//!
//! Provides KNN (K-Nearest Neighbors) search across LSM levels with staleness detection.

use std::sync::Arc;

use arrow_array::{Array, FixedSizeListArray};
use arrow_schema::{SchemaRef, SortOptions};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::ExecutionPlan;
#[allow(deprecated)]
use datafusion::physical_plan::coalesce_batches::CoalesceBatchesExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::prelude::Expr;
use lance_core::datatypes::OnMissing;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use tracing::instrument;

use crate::dataset::Dataset;
use crate::dataset::scanner::Scanner;
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::details::vector_index_distance_scales;
use crate::io::exec::knn::scale_distance;
use crate::io::exec::{AddRowAddrExec, TakeExec};

use super::block_list::GenMembership;
use super::collector::LsmDataSourceCollector;
use super::data_source::{LsmDataSource, LsmGeneration};
use super::exec::{PkBlockFilterExec, SearchRefillExec};
use super::generation_read::{GenerationRead, memtable_matches_table};
use super::projection::{
    DISTANCE_COLUMN, SystemColumns, build_scanner_projection, canonical_output_schema,
    null_columns, project_to_canonical, validate_projection_names, wants_row_address, wants_row_id,
};
use super::sstable_cache::{DatasetCache, SsTableWarmer, open_sstable};
use super::unload_blob_v2_schema;
use crate::session::Session;
use lance_io::storage::StorageParams;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ProbeBounds {
    pub minimum_nprobes: Option<usize>,
    pub maximum_nprobes: Option<usize>,
}

impl ProbeBounds {
    pub(super) fn exact(nprobes: usize) -> Self {
        Self {
            minimum_nprobes: Some(nprobes),
            maximum_nprobes: Some(nprobes),
        }
    }
}

enum KnnCandidates {
    /// Cross-generation shadowing was filtered before choosing the candidates.
    Prefiltered,
    /// The source sets its candidate budget to its row count, so refill cannot widen it.
    FullSourceBudget,
    /// The source may return more candidates when requested.
    Bounded,
}

fn prefilter_shadowed_flat_knn(
    scanner: &mut Scanner,
    pk_columns: Vec<String>,
    blocked: &[GenMembership],
) {
    let blocked = blocked.to_vec();
    scanner.with_flat_knn_prefilter(pk_columns.clone(), move |input| {
        Arc::new(PkBlockFilterExec::new(
            input,
            pk_columns.clone(),
            blocked.clone(),
            0,
        ))
    });
}

/// Plans vector search queries over LSM data.
///
/// Each source is independently newest-per-PK before the union — the active
/// memtable via exact brute-force KNN when PK rewrites or a filter require it
/// (append-only active data can still use HNSW),
/// SSTables via their within-generation deletion vector — and the
/// cross-generation block-list drops any PK superseded by a newer generation.
/// By default, a wholly flat dataset scan filters shadowed rows before
/// scoring. A bounded search can refill when shadowed rows exhaust its
/// candidates. An explicit over-fetch factor fixes that candidate budget.
/// Each PK reaches the union from exactly one source, and a distance-ordered
/// merge yields the global top-k.
///
/// # Query Plan Structure
///
/// ```text
/// TakeExec (optional: fetch user-projected cols from base dataset)
///   SortPreservingMergeExec: order_by=[_distance ASC], fetch=k
///     SortExec: order_by=[_distance ASC], fetch=k          (per partition, parallel)
///       UnionExec
///         ProjectionExec (canonical output schema)
///           ProjectionExec (_distance rescaled, unrefined only; see `with_distance_scale`)
///             SortExec(_distance, fetch=k)
///               MemTableBruteForceVectorExec or VectorIndexExec: active memtable KNN
///         ProjectionExec (canonical output schema)
///           ProjectionExec (null_columns _rowid)
///             VectorRefillExec / PkBlockFilterExec: block-list (SSTable)
///               ProjectionExec (_distance rescaled, unrefined only)
///                 KNNExec: SSTable gen N (indexed or flat)
///         … one per SSTable gen …
///         ProjectionExec (canonical output schema)
///           Base KNN (shadowing prefilter for flat scans,
///                     refill or bounded filtering for ANN)
/// ```
///
/// # Index-Only Search (fast_search)
///
/// The base table is searched with `fast_search()` — index-only — when its
/// vector index is usable for the query (matching column and metric) and covers
/// every fragment of the base; otherwise the arm forces the scanner's flat KNN,
/// which reports exact distances, rescaled to the plan's scale. A filtered
/// search leaves `fast_search()` off, because it would also skip the fragments
/// that the scalar index behind the filter does not cover. Each SSTable is
/// searched without `fast_search()`, so its scanner plans the indexed fragments
/// and the flat fallback together. `fast_search()` over a source without a
/// usable, covering index returns nothing for the rows it cannot see, so gating
/// it is what keeps an unindexed base or generation visible instead of silently
/// dropping its rows.
#[derive(Clone)]
pub struct LsmVectorSearchPlanner {
    /// Data source collector.
    collector: Arc<LsmDataSourceCollector>,
    /// Primary key column names (used by within-source dedup and block-list).
    pk_columns: Vec<String>,
    /// Schema of the base table.
    base_schema: SchemaRef,
    /// The same schema with each field's id, which resolves a generation's
    /// stored columns to the table's.
    identity_schema: SchemaRef,
    /// Vector column name.
    vector_column: String,
    /// Distance metric type (L2, Cosine, Dot, etc.).
    distance_type: lance_linalg::distance::DistanceType,
    /// Base dataset for the post-rerank take: after the cross-source distance
    /// merge, `TakeExec` materializes user-projected columns that weren't in
    /// the per-source KNN output. Memtable rows already carry all columns;
    /// the take only fetches additional data for base rows (real `_rowid`).
    dataset: Option<Arc<Dataset>>,
    /// Session threaded into SSTable opens (shared caches).
    session: Option<Arc<Session>>,
    /// Store params for opening SSTables, reusing the base dataset's store.
    store_params: Option<StorageParams>,
    /// Cache of opened SSTable datasets.
    sstable_cache: Option<Arc<dyn DatasetCache>>,
    /// Optional warmer fired on first open of an SSTable.
    warmer: Option<Arc<dyn SsTableWarmer>>,
    /// Optional prefilter predicate applied to every source arm before its KNN
    /// search, so rows failing the predicate never enter the top-k. Base and
    /// SSTable arms use the dataset scanner's native prefilter; memtable arms
    /// route to a filtered brute-force scan.
    filter: Option<Expr>,
    /// Optional `lower <= _distance < upper` bound, applied inside every source
    /// arm's KNN so an out-of-range row never consumes a top-k slot.
    distance_range: (Option<f32>, Option<f32>),
    /// Optional HNSW search-list size, forwarded to every arm. It bites on the
    /// HNSW-backed ones — the active memtable's graph and each flushed
    /// generation's `IVF_HNSW_SQ` — and is ignored by an arm whose index is not
    /// a graph. `None` leaves each arm at its own default.
    ef: Option<usize>,
    /// See [`Self::with_refine_factor`].
    refine_factor: Option<u32>,
    /// See [`Self::with_distance_scale`].
    distance_scale: f32,
    system_columns: SystemColumns,
}

/// Multiple of the exact distance a flushed generation's `IVF_HNSW_SQ` index
/// reports: 2 for cosine (L2 over normalized vectors), otherwise 1.
/// The caller's `ef`, raised to an arm's candidate count when the caller's own
/// query accepts it; otherwise unchanged, so it fails as it does on the table.
fn indexed_arm_ef(
    ef: Option<usize>,
    requested_k: usize,
    arm_k: usize,
    refine_factor: Option<u32>,
) -> Option<usize> {
    let refine = refine_factor.unwrap_or(1) as usize;
    ef.map(|ef| {
        if ef >= requested_k.saturating_mul(refine) {
            ef.max(arm_k.saturating_mul(refine))
        } else {
            ef
        }
    })
}

fn sstable_distance_scale(distance_type: lance_linalg::distance::DistanceType) -> f32 {
    match distance_type {
        lance_linalg::distance::DistanceType::Cosine => 2.0,
        _ => 1.0,
    }
}

/// Name of the index the scanner would answer a `distance_type` search on
/// `column` with. For cosine, resolve missing metric details the same way as
/// the scanner so the scale follows the index the scanner will use. `None` means the
/// scanner has nothing to select and searches flat, which reports exact rather
/// than index-scaled distances.
async fn usable_vector_index(
    dataset: &Dataset,
    column: &str,
    distance_type: lance_linalg::distance::DistanceType,
) -> Result<Option<String>> {
    let column_id = dataset.schema().field_id(column)?;
    let indices = dataset.load_indices().await?;
    for index in indices.iter().filter(|index| {
        index.fields.first() == Some(&column_id)
            && crate::index::segment::index_type_is_known(index)
            && (distance_type != lance_linalg::distance::DistanceType::Cosine
                || crate::index::segment::segment_may_be_vector(index))
    }) {
        let metric = match crate::index::vector::details::metric_type_from_index_metadata(index) {
            None if distance_type == lance_linalg::distance::DistanceType::Cosine => Some(
                dataset
                    .open_vector_index(
                        column,
                        &index.uuid,
                        &lance_index::metrics::NoOpMetricsCollector,
                    )
                    .await?
                    .metric_type(),
            ),
            metric => metric,
        };
        if metric.is_none_or(|metric| metric == distance_type) {
            return Ok(Some(index.name.clone()));
        }
    }
    Ok(None)
}

/// Whether the segments of index `name` cover every fragment of `dataset`.
///
/// Coverage, not the mere existence of an index on the column, is what
/// `fast_search` needs: it searches indexed data only, so a segment that covers
/// no fragment — a `train(false)` build, or a quantizer that could not train
/// yet — makes the scanner reject the index outright, and a fragment appended
/// after the build sits outside every segment. Either way `fast_search` returns
/// nothing for those rows. A pre-0.8 segment carries no coverage bitmap, and the
/// scanner reads unknown coverage as full coverage; this does the same, so those
/// writers keep the index they always got.
async fn index_covers_all_fragments(dataset: &Dataset, name: &str) -> Result<bool> {
    let unknown_coverage = dataset
        .load_indices_by_name(name)
        .await?
        .iter()
        .any(|segment| segment.fragment_bitmap.is_none());
    if unknown_coverage {
        return Ok(true);
    }
    Ok(dataset.unindexed_fragments(name).await?.is_empty())
}

/// Whether the scanner converts this index's approximate cosine scores.
async fn scanner_normalizes_cosine(dataset: &Dataset, column: &str, name: &str) -> Result<bool> {
    let segments = dataset.load_indices_by_name(name).await?;
    let types = dataset
        .vector_index_types_for_segments(column, &segments)
        .await?;
    let (_, output_scale) = vector_index_distance_scales(
        lance_linalg::distance::DistanceType::Cosine,
        types,
        &segments,
    );
    Ok(output_scale != 1.0)
}

impl LsmVectorSearchPlanner {
    /// Create a new planner.
    ///
    /// # Arguments
    ///
    /// * `collector` - Data source collector
    /// * `pk_columns` - Primary key column names
    /// * `base_schema` - Schema of the base table
    /// * `vector_column` - Name of the vector column to search
    /// * `distance_type` - Distance metric (L2, Cosine, etc.)
    pub fn new(
        collector: LsmDataSourceCollector,
        pk_columns: Vec<String>,
        base_schema: SchemaRef,
        vector_column: String,
        distance_type: lance_linalg::distance::DistanceType,
    ) -> Self {
        let base_schema = Arc::new(unload_blob_v2_schema(&base_schema));
        Self {
            collector: Arc::new(collector),
            pk_columns,
            identity_schema: base_schema.clone(),
            base_schema,
            vector_column,
            distance_type,
            dataset: None,
            session: None,
            store_params: None,
            sstable_cache: None,
            warmer: None,
            filter: None,
            distance_range: (None, None),
            ef: None,
            refine_factor: None,
            distance_scale: 1.0,
            system_columns: SystemColumns::default(),
        }
    }

    /// Attach an optional prefilter predicate. Every source arm restricts its
    /// KNN to rows matching the predicate (true prefilter), so results match a
    /// normal filtered vector scan over base ∪ SSTables ∪ in-memory data.
    pub fn with_filter(mut self, filter: Option<Expr>) -> Self {
        self.filter = filter;
        self
    }

    pub(super) fn with_system_columns(mut self, columns: SystemColumns) -> Self {
        self.system_columns = columns;
        self
    }

    /// Attach an optional distance range, `lower <= _distance < upper` — the
    /// same half-open semantics as [`crate::dataset::scanner::Scanner::distance_range`].
    /// Every source arm applies it before its own top-k cut, so an out-of-range
    /// row can't displace an in-range one.
    pub fn with_distance_range(mut self, lower: Option<f32>, upper: Option<f32>) -> Self {
        self.distance_range = (lower, upper);
        self
    }

    /// Set the HNSW search-list size — the fresh tier's recall/latency knob.
    ///
    /// Not `nprobes`: flushed generations are written as single-partition IVF
    /// and the memtable graph has no partitions at all, so a probe count has
    /// nothing to probe on the fresh tier. `ef` is what widens the search.
    pub fn with_ef(mut self, ef: Option<usize>) -> Self {
        self.ef = ef;
        self
    }

    /// Refine the base and SSTable arms by `rf` so every arm reports exact
    /// distances; `None` leaves them unrefined.
    pub fn with_refine_factor(mut self, refine_factor: Option<u32>) -> Self {
        self.refine_factor = refine_factor;
        self
    }

    /// The caller's `ef`, else the default a flushed generation's HNSW index
    /// would use for a refined search (`1.5 * k * refine_factor`); `None` keeps
    /// the memtable graph's own default, which this never lowers.
    fn memtable_arm_ef(&self, k: usize) -> Option<usize> {
        if self.ef.is_some() {
            return self.ef;
        }
        let candidates = k.saturating_mul(self.refine_factor? as usize);
        let ef = candidates.saturating_add(candidates / 2);
        (ef > k.max(crate::dataset::mem_wal::index::HNSW_DEFAULT_SEARCH_EF)).then_some(ef)
    }

    /// Report unrefined distances, and take the distance range, as `scale`
    /// times the exact distance. Ignored when refining; defaults to `1.0`.
    pub fn with_distance_scale(mut self, scale: f32) -> Self {
        self.distance_scale = scale;
        self
    }

    /// Factor from an arm's `native` multiple of the exact distance to the
    /// plan's scale; `1.0` when refining.
    fn arm_scale(&self, refine_factor: Option<u32>, native: f32) -> f32 {
        match refine_factor {
            Some(_) => 1.0,
            None => self.distance_scale / native,
        }
    }

    /// The table's schema carrying each field's id, which is what resolves a
    /// generation's stored columns to the table's.
    ///
    /// Defaults to the base schema, so a caller that has no ids to give is
    /// matched by name as it was.
    pub fn with_identity_schema(mut self, schema: SchemaRef) -> Self {
        self.identity_schema = Arc::new(unload_blob_v2_schema(&schema));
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
    /// searches against the same generation a pure `Arc::clone`.
    pub fn with_sstable_cache(mut self, cache: Arc<dyn DatasetCache>) -> Self {
        self.sstable_cache = Some(cache);
        self
    }

    /// Inject the warmer fired on first open of an SSTable.
    pub fn with_warmer(mut self, warmer: Arc<dyn SsTableWarmer>) -> Self {
        self.warmer = Some(warmer);
        self
    }

    /// Set the base dataset for post-rerank take.
    ///
    /// After global PK dedup and sort, a `TakeExec` against this dataset
    /// materializes any user-projected columns that were not part of the
    /// per-source KNN output. This is necessary because per-source KNN
    /// only returns the columns needed for dedup and ranking; the take
    /// step fetches the full user projection for the final top-k rows.
    pub fn with_dataset(mut self, dataset: Arc<Dataset>) -> Self {
        self.dataset = Some(dataset);
        self
    }

    /// Create a vector search plan.
    ///
    /// # Arguments
    ///
    /// * `query_vector` - Query vector for KNN search
    /// * `k` - Number of nearest neighbors to return
    /// * `nprobes` - Exact number of IVF partitions to search (for IVF-based indexes)
    /// * `projection` - Columns to include in output (None = all columns)
    /// * `refine_base_table` - When true and no refine factor is set, refine
    ///   the base and SSTable arms by 1. Auto-enabled when a newer generation
    ///   blocks the base table.
    /// * `overfetch_factor` - Controls how aggressively sources over-fetch to
    ///   backfill the rows dropped by stale-row filtering. Values below `1.0`
    ///   are rejected; stale filtering is always enabled.
    ///
    ///   - `factor == 1.0`: **stale filtering on, no over-fetch.** Each source
    ///     that has superseded rows fetches exactly `k` candidates, drops the
    ///     stale ones, and may therefore return fewer than `k` live rows.
    ///   - `factor > 1.0`: **stale filtering on, with over-fetch.** Such a source
    ///     fetches `ceil(k * factor)` candidates so that dropping the stale ones
    ///     still leaves `k` live rows for the merge.
    ///
    /// # Returns
    ///
    /// An execution plan that returns the top-K nearest neighbors across all
    /// LSM levels, with stale results filtered out.
    pub async fn plan_search(
        &self,
        query_vector: &FixedSizeListArray,
        k: usize,
        nprobes: usize,
        projection: Option<&[String]>,
        refine_base_table: bool,
        overfetch_factor: f64,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if nprobes == 0 {
            return Err(Error::invalid_input("nprobes must be positive".to_string()));
        }
        self.plan_search_with_probe_bounds(
            query_vector,
            k,
            ProbeBounds::exact(nprobes),
            projection,
            refine_base_table,
            Some(overfetch_factor),
        )
        .await
    }

    #[instrument(name = "lsm_vector_search", level = "info", skip_all, fields(k, minimum_nprobes = ?probe_bounds.minimum_nprobes, maximum_nprobes = ?probe_bounds.maximum_nprobes, vector_column = %self.vector_column, distance_type = ?self.distance_type))]
    pub(super) async fn plan_search_with_probe_bounds(
        &self,
        query_vector: &FixedSizeListArray,
        k: usize,
        probe_bounds: ProbeBounds,
        projection: Option<&[String]>,
        refine_base_table: bool,
        overfetch_factor: Option<f64>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if k == 0 {
            return Err(Error::invalid_input("k must be positive".to_string()));
        }
        if probe_bounds.minimum_nprobes == Some(0) {
            return Err(Error::invalid_input(
                "minimum_nprobes must be positive".to_string(),
            ));
        }
        if probe_bounds.maximum_nprobes == Some(0) {
            return Err(Error::invalid_input(
                "maximum_nprobes must be positive".to_string(),
            ));
        }
        if let (Some(minimum_nprobes), Some(maximum_nprobes)) =
            (probe_bounds.minimum_nprobes, probe_bounds.maximum_nprobes)
            && minimum_nprobes > maximum_nprobes
        {
            return Err(Error::invalid_input(format!(
                "minimum_nprobes ({minimum_nprobes}) must not exceed maximum_nprobes ({maximum_nprobes})"
            )));
        }
        if query_vector.is_empty() {
            return Err(Error::invalid_input(
                "query vector must have non-zero length".to_string(),
            ));
        }
        super::validate_query_non_null(query_vector)?;
        // Resolve top-level or nested vector column shape, coerce Float32
        // queries to Float16/Float64, enforce single- vs multivector query
        // multiplicity, and validate the metric before empty-source or
        // eligibility shortcuts so all tiers agree and invalid metrics fail
        // closed.
        let coerced;
        let query_vector = if resolve_field_in_schema(&self.base_schema, &self.vector_column)
            .is_some()
        {
            let shape = super::resolve_vector_column_shape(&self.base_schema, &self.vector_column)?;
            coerced =
                super::normalize_vector_query_to_fsl(query_vector, &shape, &self.vector_column)?;
            super::validate_vector_distance_type(
                self.distance_type,
                &shape,
                &coerced.value_type(),
            )?;
            &coerced
        } else {
            super::reject_unresolved_multivector_query(query_vector, &self.vector_column)?;
            query_vector
        };

        let sources = self.collector.collect_uncompacted().await?;
        validate_projection_names(projection, &self.base_schema, &[DISTANCE_COLUMN])?;
        // The block-list is the sole cross-generation dedup mechanism, so it
        // runs unconditionally; `overfetch_factor` only tunes the over-fetch
        // multiple for blocked sources.
        let overfetch_factor = overfetch_factor
            .map(super::validate_overfetch_factor)
            .transpose()?;

        if sources.is_empty() || eligible_fsl_mask(query_vector, self.distance_type)?.is_some() {
            return Ok(self
                .system_columns
                .tag_generation(self.empty_plan(projection)?, LsmGeneration::BASE_TABLE));
        }

        // Per-source PK block sets (`NEWER(G)`; base = union of all gens).
        // `Box::pin` keeps the future off `clippy::large_futures`.
        let block_lists = Box::pin(super::block_list::source_block_lists(
            &sources,
            &self.pk_columns,
            self.session.as_ref(),
            self.store_params.as_ref(),
            self.sstable_cache.as_ref(),
        ))
        .await?;

        let canonical_schema = self.canonical_schema(projection)?;

        // The merge needs every arm on one scale. A blocked base over-fetches
        // approximate candidates, so it refines.
        let has_base = sources
            .iter()
            .any(|source| matches!(source, LsmDataSource::BaseTable { .. }));
        // Without a primary key there are no block lists, so look at the rows.
        let has_newer_rows = !block_lists.is_empty()
            || self.pk_columns.is_empty()
                && sources.iter().any(|source| match source {
                    LsmDataSource::BaseTable { .. } => false,
                    LsmDataSource::SsTable { .. } => true,
                    LsmDataSource::ActiveMemTable {
                        batch_store,
                        visible_batch_count,
                        ..
                    } => batch_store.max_visible_row(*visible_batch_count).is_some(),
                });
        let refine_factor = self
            .refine_factor
            .or_else(|| (refine_base_table || (has_base && has_newer_rows)).then_some(1));

        let refill_planner =
            (overfetch_factor.is_none() && !block_lists.is_empty() && !self.pk_columns.is_empty())
                .then(|| Arc::new(self.clone()));
        // Build each independent source concurrently. Type erasure keeps the
        // Send proof from traversing each source's scanner planning future.
        let knn_plans = futures::future::try_join_all(sources.into_iter().map(|source| {
            let canonical_schema = &canonical_schema;
            let refill_planner = refill_planner.as_ref();
            let blocked = block_lists
                .get(&(source.shard_id(), source.generation()))
                .filter(|_| !self.pk_columns.is_empty());
            Box::pin(async move {
                let generation = source.generation();
                let base = match &source {
                    LsmDataSource::BaseTable { dataset } => Some(dataset.clone()),
                    _ => None,
                };
                let fetch_k = match (blocked, overfetch_factor) {
                    (Some(_), Some(factor)) => ((k as f64) * factor).ceil() as usize,
                    _ => k,
                };
                let flat_prefilter = blocked
                    .filter(|_| refill_planner.is_some())
                    .map(Vec::as_slice);
                let (first, candidates) = Box::pin(self.build_knn_plan(
                    &source,
                    query_vector,
                    k,
                    fetch_k,
                    probe_bounds,
                    projection,
                    refine_factor,
                    flat_prefilter,
                ))
                .await?;
                let knn: Arc<dyn ExecutionPlan> = match (blocked, candidates, refill_planner) {
                    (None, _, _) | (_, KnnCandidates::Prefiltered, _) => first,
                    (Some(blocked), KnnCandidates::Bounded, Some(planner)) => {
                        // Keep the collected dataset version or memtable prefix
                        // and the same memberships for every candidate budget.
                        let planner = planner.clone();
                        let source = Arc::new(source);
                        let query = query_vector.clone();
                        let projection = projection.map(Arc::<[String]>::from);
                        Arc::new(SearchRefillExec::new(
                            "VectorRefillExec",
                            first,
                            move |budget| {
                                let (planner, source) = (planner.clone(), source.clone());
                                let (query, projection) = (query.clone(), projection.clone());
                                Box::pin(async move {
                                    let (plan, _) = Box::pin(planner.build_knn_plan(
                                        &source,
                                        &query,
                                        k,
                                        budget,
                                        probe_bounds,
                                        projection.as_deref(),
                                        refine_factor,
                                        None,
                                    ))
                                    .await?;
                                    Ok(plan)
                                })
                            },
                            k,
                            self.pk_columns.clone(),
                            blocked.clone(),
                        ))
                    }
                    (Some(blocked), _, _) => Arc::new(PkBlockFilterExec::new(
                        first,
                        self.pk_columns.clone(),
                        blocked.clone(),
                        overfetch_factor.map_or(0, |_| k),
                    )),
                };
                let knn = match base {
                    // Flat KNN carries the address. ANN exposes a row ID, which
                    // must be resolved in the searched snapshot after refill.
                    Some(dataset)
                        if canonical_schema.column_with_name(ROW_ADDR).is_some()
                            && knn.schema().column_with_name(ROW_ADDR).is_none() =>
                    {
                        Arc::new(AddRowAddrExec::try_new(knn, dataset, 0)?)
                    }
                    Some(_) => knn,
                    None => null_columns(knn, &[ROW_ID, ROW_ADDR])?,
                };
                let plan = project_to_canonical(knn, canonical_schema)?;
                Ok(self.system_columns.tag_generation(plan, generation))
            }) as futures::future::BoxFuture<'_, Result<_>>
        }))
        .await?;

        // No cross-source dedup needed (see struct doc): SortExec(per partition)
        // + SortPreservingMerge does the p-way distance-ordered top-k merge.
        // The downstream `SortPreservingMergeExec` already spawns one driver
        // task per input partition (one per union arm) via `spawn_buffered`, so
        // each arm's per-arm CPU (HNSW search, distance refine) runs on its own
        // task without an extra repartition.
        let merged = UnionExec::try_new(knn_plans)?;

        let distance_idx = merged.schema().index_of(DISTANCE_COLUMN).map_err(|_| {
            lance_core::Error::invalid_input(format!(
                "Column '{}' not found in schema",
                DISTANCE_COLUMN
            ))
        })?;

        let sort_expr = vec![PhysicalSortExpr {
            expr: Arc::new(Column::new(DISTANCE_COLUMN, distance_idx)),
            options: SortOptions {
                descending: false,
                nulls_first: false,
            },
        }];

        let lex_ordering = LexOrdering::new(sort_expr).ok_or_else(|| {
            lance_core::Error::internal("Failed to create LexOrdering".to_string())
        })?;

        // Sort each partition's candidates in parallel, capped at k via `with_fetch`
        // so each partition early-terminates instead of materializing every candidate
        // into a global sort. SortPreservingMergeExec then does a p-way heap merge of
        // the pre-sorted streams (also capped at k), producing the final top-k.
        // This avoids serializing the merge on a single thread and pushes the k-limit
        // into per-partition work, where it actually helps.
        //
        // `with_preserve_partitioning(true)` is load-bearing: without it, SortExec
        // declares it needs a SinglePartition input but doesn't coalesce on its own —
        // execute(0) silently reads only partition 0 of the union and drops the rest.
        let per_partition_sorted: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(lex_ordering.clone(), merged)
                .with_preserve_partitioning(true)
                .with_fetch(Some(k)),
        );
        let merged_sorted: Arc<dyn ExecutionPlan> = Arc::new(
            SortPreservingMergeExec::new(lex_ordering, per_partition_sorted).with_fetch(Some(k)),
        );

        // After global rerank, take any user-projected columns that the
        // per-source KNN didn't return. This fetches from the base dataset
        // using `_rowid`; memtable rows (NULL `_rowid`) already carry all
        // their data so the take is a no-op for them.
        #[allow(deprecated)]
        let result = if let Some(dataset) = &self.dataset {
            let cols = build_scanner_projection(projection, &self.base_schema, &self.pk_columns);
            let output_projection = dataset
                .empty_projection()
                .union_columns(cols, OnMissing::Ignore)?
                // A generated tag can share the name of an unprojected storage
                // field. Only the pre-tag projection describes carried data.
                .subtract_arrow_schema(&canonical_schema, OnMissing::Ignore)?;
            if !output_projection.has_data_fields() {
                return Ok(merged_sorted);
            }
            let coalesced: Arc<dyn ExecutionPlan> =
                Arc::new(CoalesceBatchesExec::new(merged_sorted.clone(), 8192));
            if let Some(take_plan) =
                TakeExec::try_new(dataset.clone(), coalesced, output_projection)?
            {
                Arc::new(take_plan) as Arc<dyn ExecutionPlan>
            } else {
                merged_sorted
            }
        } else {
            merged_sorted
        };

        Ok(result)
    }

    /// Resolve `self.vector_column` against the table schema into its canonical
    /// minimally escaped path (matching `GenerationRead` keys and `Schema::field`,
    /// normalizing over-quoted names like `` `vector` `` -> `vector` while
    /// preserving literal dotted column names like `a.b` -> `` `a.b` ``).
    fn canonical_vector_column(&self) -> String {
        resolve_field_with_canonical_path(&self.identity_schema, &self.vector_column)
            .or_else(|| resolve_field_with_canonical_path(&self.base_schema, &self.vector_column))
            .map(|(_, canonical)| canonical)
            .unwrap_or_else(|| self.vector_column.clone())
    }

    /// Build KNN plan for a single data source.
    ///
    #[allow(clippy::too_many_arguments)]
    async fn build_knn_plan(
        &self,
        source: &LsmDataSource,
        query_vector: &FixedSizeListArray,
        requested_k: usize,
        k: usize,
        probe_bounds: ProbeBounds,
        projection: Option<&[String]>,
        refine_factor: Option<u32>,
        flat_prefilter: Option<&[GenMembership]>,
    ) -> Result<(Arc<dyn ExecutionPlan>, KnnCandidates)> {
        match source {
            LsmDataSource::BaseTable { dataset } => {
                let mut scanner = dataset.scan();
                let cols =
                    build_scanner_projection(projection, &self.base_schema, &self.pk_columns);
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(&dataset.schema().project(&cols)?)?;
                if let Some(ref filter) = self.filter {
                    // Native scanner prefilter: the ANN runs over rows matching
                    // the predicate, so the top-k holds only matching rows.
                    // `prefilter(true)` is required — without it the scanner
                    // post-filters the unfiltered top-k, dropping matching rows
                    // that ranked below non-matching ones.
                    scanner.filter_expr(filter.clone());
                    scanner.prefilter(true);
                }
                let base_vector_column = self.canonical_vector_column();
                let query_arr = single_query_array(query_vector);
                scanner.nearest(&base_vector_column, query_arr.as_ref(), k)?;
                // The base may have no vector index on the column, one whose
                // metric differs from the query's, or one that misses part of the
                // base: `fast_search` returns nothing for the rows it cannot see,
                // so search the base flat instead. Translate normalized cosine
                // and flat scans from their metric's units to the plan scale.
                let index_name =
                    usable_vector_index(dataset, &base_vector_column, self.distance_type).await?;
                let indexed = match index_name.as_deref() {
                    Some(name) => index_covers_all_fragments(dataset, name).await?,
                    None => false,
                };
                let return_address =
                    self.system_columns.row_address || wants_row_address(projection);
                if wants_row_id(projection) || (indexed && return_address) {
                    scanner.with_row_id();
                }
                if !indexed && return_address {
                    scanner.with_row_address();
                }
                let normalized_cosine = if indexed
                    && refine_factor.is_none()
                    && self.distance_type == lance_linalg::distance::DistanceType::Cosine
                    && let Some(name) = index_name.as_deref()
                {
                    scanner_normalizes_cosine(dataset, &base_vector_column, name).await?
                } else {
                    false
                };
                let scale = if !indexed || normalized_cosine {
                    self.arm_scale(refine_factor, 1.0)
                } else {
                    1.0
                };
                scanner.distance_range(
                    self.distance_range.0.map(|lower| lower / scale),
                    self.distance_range.1.map(|upper| upper / scale),
                );
                if let Some(minimum_nprobes) = probe_bounds.minimum_nprobes {
                    scanner.minimum_nprobes(minimum_nprobes);
                }
                if let Some(maximum_nprobes) = probe_bounds.maximum_nprobes {
                    scanner.maximum_nprobes(maximum_nprobes);
                }
                scanner.distance_metric(self.distance_type);
                if let Some(ef) = indexed_arm_ef(self.ef, requested_k, k, refine_factor) {
                    scanner.ef(ef);
                }
                if indexed {
                    // The vector index covers the base, but the scalar index
                    // behind a filter may not: `fast_search` would drop the rows
                    // it misses as if they did not match.
                    if self.filter.is_none() {
                        scanner.fast_search();
                    }
                    if let Some(refine_factor) = refine_factor {
                        scanner.refine(refine_factor);
                    }
                } else {
                    // `nearest` would still pick that index and leave the gap to
                    // the scanner's own flat fallback, so the arm's exact-distance
                    // contract (and the scale it reports on) would depend on what
                    // the scanner happens to reconcile.
                    scanner.use_index(false);
                }
                let candidates = match flat_prefilter {
                    Some(blocked) if !indexed => {
                        prefilter_shadowed_flat_knn(&mut scanner, self.pk_columns.clone(), blocked);
                        KnnCandidates::Prefiltered
                    }
                    _ => KnnCandidates::Bounded,
                };
                let plan = wrap_knn_vector_distance_exec(scanner.create_plan().await?)?;
                Ok((scale_distance(plan, scale)?, candidates))
            }
            LsmDataSource::SsTable { path, .. } => {
                let dataset = open_sstable(
                    path,
                    self.session.as_ref(),
                    self.store_params.as_ref(),
                    self.sstable_cache.as_ref(),
                    self.warmer.as_ref(),
                )
                .await?;
                let mut scanner = dataset.scan();
                // Asked of this generation under its own names: a rename moved
                // the table's name while the file still holds the old one, so
                // projecting the table's names would ask for a column that is
                // not there.
                let asked_for =
                    build_scanner_projection(projection, &self.base_schema, &self.pk_columns);
                let mut generation = GenerationRead::new(
                    dataset.schema(),
                    &self.identity_schema,
                    &self.pk_columns,
                    asked_for,
                );
                // The index is on this generation's own column, under the name
                // it had when the generation was frozen.
                let generation_column = self.canonical_vector_column();
                let Some(vector_column) = generation.stored_name(&generation_column) else {
                    // The table dropped the column the search names, so this
                    // generation has no candidates to offer.
                    return Ok((self.empty_plan(projection)?, KnnCandidates::Prefiltered));
                };
                let vector_column = vector_column.to_string();
                // A predicate this generation cannot answer as written runs
                // above the reconciliation, where the columns it names exist.
                let (stored_filter, above) = generation.split_filter(self.filter.as_ref());
                // Resolve against the *source* schema so a nested path narrows the
                // struct rather than flattening it; expressions cannot express a
                // partial nested projection, only a schema can.
                scanner.project_with_schema(
                    &dataset.schema().project(&generation.stored_projection())?,
                )?;
                if let Some(ref stored) = stored_filter {
                    // See the base arm: `prefilter(true)` makes this a true
                    // prefilter rather than a lossy post-filter on the top-k.
                    scanner.filter_expr(stored.clone());
                    scanner.prefilter(true);
                }
                // No `with_row_id/address`: per-source IDs would collide with base.
                let query_arr = single_query_array(query_vector);
                // A predicate that could not be pushed down runs above the
                // reconciliation, which is after the search has chosen its
                // top-k. Cutting to `k` first would drop rows that pass the
                // predicate behind rows that do not, so this arm does not cut:
                // it ranks everything it holds and lets the filter, and then
                // the union's own top-k, decide. Only a generation the
                // predicate cannot be translated against pays for this.
                let k = match above {
                    None => k,
                    Some(_) => {
                        let all = Box::pin(dataset.count_rows(None)).await?.max(1);
                        // Logged because it is invisible otherwise: the query
                        // is correct and simply slow, and the cause -- one
                        // column this generation cannot be asked about under
                        // its current name -- cannot be read off the query. It
                        // clears when compaction folds the generation into base.
                        log::warn!(
                            "mem_wal vector search: ranking all {all} rows of a generation                              because a predicate could not be translated against it;                              requested k was {k}"
                        );
                        all
                    }
                };
                scanner.nearest(&vector_column, query_arr.as_ref(), k)?;
                // A generation flushed while the column was not maintained has
                // no index on it, so the scanner searches it flat.
                let index_name =
                    usable_vector_index(&dataset, &vector_column, self.distance_type).await?;
                let indexed = index_name.is_some();
                let native_scale = match index_name.as_deref() {
                    None => 1.0,
                    Some(name)
                        if refine_factor.is_none()
                            && self.distance_type
                                == lance_linalg::distance::DistanceType::Cosine
                            && scanner_normalizes_cosine(&dataset, &vector_column, name)
                                .await? =>
                    {
                        1.0
                    }
                    Some(_) => sstable_distance_scale(self.distance_type),
                };
                let scale = self.arm_scale(refine_factor, native_scale);
                scanner.distance_range(
                    self.distance_range.0.map(|lower| lower / scale),
                    self.distance_range.1.map(|upper| upper / scale),
                );
                if let Some(minimum_nprobes) = probe_bounds.minimum_nprobes {
                    scanner.minimum_nprobes(minimum_nprobes);
                }
                if let Some(maximum_nprobes) = probe_bounds.maximum_nprobes {
                    scanner.maximum_nprobes(maximum_nprobes);
                }
                scanner.distance_metric(self.distance_type);
                if let Some(ef) = indexed_arm_ef(self.ef, requested_k, k, refine_factor) {
                    scanner.ef(ef);
                }
                if indexed && let Some(refine_factor) = refine_factor {
                    scanner.refine(refine_factor);
                }
                let candidates = match flat_prefilter {
                    Some(blocked) if !indexed => {
                        prefilter_shadowed_flat_knn(
                            &mut scanner,
                            generation.stored_pk_columns()?,
                            blocked,
                        );
                        KnnCandidates::Prefiltered
                    }
                    _ if above.is_some() => KnnCandidates::FullSourceBudget,
                    _ => KnnCandidates::Bounded,
                };
                // Boxed for the reason the scan planner's arm gives: a
                // generation resolves its own schema before scanning, and
                // the inlined future is too deep for the `Send` proof.
                let raw_plan =
                    wrap_knn_vector_distance_exec(Box::pin(scanner.create_plan()).await?)?;
                let plan = scale_distance(raw_plan, scale)?;
                Ok((generation.reconcile_above(plan, &above)?, candidates))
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
                // PK auto-included so the staleness filter retains its bloom hash key.
                let cols =
                    build_scanner_projection(projection, &self.base_schema, &self.pk_columns);

                // A memtable created before a schema change uses old column names.
                let mut generation =
                    (!memtable_matches_table(schema, &self.identity_schema)).then(|| {
                        GenerationRead::for_memtable(
                            schema,
                            &self.identity_schema,
                            &self.pk_columns,
                            cols.clone(),
                        )
                    });
                let generation_column = self.canonical_vector_column();
                let vector_column = match &generation {
                    Some(generation) => match generation.stored_name(&generation_column) {
                        Some(stored) => stored.to_string(),
                        // Created before the searched column existed: no candidates.
                        None => {
                            return Ok((self.empty_plan(projection)?, KnnCandidates::Prefiltered));
                        }
                    },
                    None => {
                        if schema.field_with_name(&self.vector_column).is_ok() {
                            self.vector_column.clone()
                        } else {
                            generation_column
                        }
                    }
                };
                let (stored_filter, above) = match &mut generation {
                    Some(generation) => generation.split_filter(self.filter.as_ref()),
                    None => (self.filter.clone(), None),
                };

                // Supply PKs so the memtable scanner can choose HNSW for
                // append-only data and exact newest-before-top-k search when
                // PK rewrites or filters make stale suppression necessary.
                match &generation {
                    Some(generation) => {
                        scanner.with_pk_columns(generation.stored_pk_columns()?);
                        scanner.project(&generation.stored_projection())?;
                    }
                    None => {
                        scanner.with_pk_columns(self.pk_columns.clone());
                        scanner.project(&cols.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
                    }
                }
                if let Some(stored) = stored_filter {
                    // Routed to filtered brute-force (see `plan_vector_search`):
                    // the predicate masks rows before the memtable top-k cut.
                    scanner.filter_expr(stored);
                }
                // A filter applied after the scan would run after the top-k cut,
                // so search every row exactly and let the filter cut instead.
                let k = match above {
                    None => k,
                    Some(_) => {
                        scanner.use_index(false);
                        batch_store.total_rows().max(1)
                    }
                };
                scanner.nearest(&vector_column, query_vector, k)?;
                // This arm's distances are exact.
                let scale = self.arm_scale(refine_factor, 1.0);
                scanner.distance_range(
                    self.distance_range.0.map(|lower| lower / scale),
                    self.distance_range.1.map(|upper| upper / scale),
                );
                if let Some(minimum_nprobes) = probe_bounds.minimum_nprobes {
                    scanner.minimum_nprobes(minimum_nprobes);
                }
                if let Some(maximum_nprobes) = probe_bounds.maximum_nprobes {
                    scanner.maximum_nprobes(maximum_nprobes);
                }
                scanner.distance_metric(self.distance_type);
                if let Some(ef) = self.memtable_arm_ef(k) {
                    scanner.ef(ef);
                }
                let plan = scale_distance(Box::pin(scanner.create_plan()).await?, scale)?;
                let plan = match generation {
                    Some(generation) => generation.reconcile_above(plan, &above),
                    None => Ok(plan),
                }?;
                let candidates = if above.is_some() {
                    KnnCandidates::FullSourceBudget
                } else {
                    KnnCandidates::Bounded
                };
                Ok((plan, candidates))
            }
        }
    }

    fn canonical_schema(&self, projection: Option<&[String]>) -> Result<SchemaRef> {
        self.system_columns
            .append_row_address(canonical_output_schema(
                projection,
                &self.base_schema,
                &self.pk_columns,
                true,
            )?)
    }

    /// Empty source before tagging with its generation.
    fn empty_plan(&self, projection: Option<&[String]>) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::physical_plan::empty::EmptyExec;

        let schema = self.canonical_schema(projection)?;
        Ok(Arc::new(EmptyExec::new(schema)))
    }
}

/// Convert a (typically single-row) FixedSizeList query into the array shape
/// `Scanner::nearest` expects:
///
/// - 1 row → the inner Float32Array (single-vector query). Passing the FSL
///   directly would make the scanner treat it as a multivector query and
///   reject it on a non-multivector column.
/// - >1 row → the FSL itself (multivector query path).
fn single_query_array(query_vector: &FixedSizeListArray) -> arrow_array::ArrayRef {
    use arrow_array::Array;
    if query_vector.len() == 1 {
        query_vector.value(0)
    } else {
        std::sync::Arc::new(query_vector.clone()) as arrow_array::ArrayRef
    }
}

mod eligibility;
pub use eligibility::{
    MemWalEligibleVectorsExec, MultivectorColumnKind, MultivectorQueryValidation,
    allocate_scoring_column_name, classify_multivector_column, eligible_fsl_mask,
    extract_multivector_list_column, filter_multivector_batch, filter_multivector_list,
    gather_fsl_tokens, validate_multivector_query,
};
pub(in crate::dataset::mem_wal) use eligibility::{
    collect_eligible_multivector_indices, resolve_field_in_schema,
    resolve_vector_with_parent_nulls, validate_multivector_distance_type,
};
use eligibility::{resolve_field_with_canonical_path, wrap_knn_vector_distance_exec};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Dataset, WriteParams};
    use arrow_array::{
        BooleanArray, Int32Array, RecordBatch, RecordBatchIterator, builder::FixedSizeListBuilder,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use datafusion::{physical_plan::collect, prelude::SessionContext};
    use lance_arrow::{RecordBatchExt, SchemaExt};
    use lance_core::datatypes::FieldId;
    use lance_datafusion::exec::collect_execution_metrics;
    use lance_datafusion::utils::{PARTITIONS_SEARCHED_METRIC, ROWS_SCANNED_METRIC};
    use std::collections::HashMap;

    fn create_vector_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);

        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new(
                "vector",
                // Use nullable=true to match what FixedSizeListBuilder produces
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                false,
            ),
        ]))
    }

    fn create_vector_tombstone_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);

        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
            Field::new(crate::dataset::mem_wal::TOMBSTONE, DataType::Boolean, false),
        ]))
    }

    fn create_query_vector() -> FixedSizeListArray {
        use arrow_array::builder::Float32Builder;

        let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        builder.values().append_value(0.1);
        builder.values().append_value(0.2);
        builder.values().append_value(0.3);
        builder.values().append_value(0.4);
        builder.append(true);

        builder.finish()
    }

    fn create_test_batch(schema: &ArrowSchema, ids: &[i32]) -> RecordBatch {
        use arrow_array::builder::Float32Builder;

        let mut vector_builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for id in ids {
            let base = *id as f32 * 0.1;
            vector_builder.values().append_value(base);
            vector_builder.values().append_value(base + 0.1);
            vector_builder.values().append_value(base + 0.2);
            vector_builder.values().append_value(base + 0.3);
            vector_builder.append(true);
        }

        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(vector_builder.finish()),
            ],
        )
        .unwrap()
    }

    /// One row with an explicit `(id, vector)` — unlike [`create_test_batch`],
    /// the vector is not derived from `id`, so the same PK can carry different
    /// vectors across generations (an update / move-out-of-neighborhood).
    fn create_id_vector_batch(schema: &ArrowSchema, id: i32, vector: [f32; 4]) -> RecordBatch {
        use arrow_array::builder::Float32Builder;
        let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for v in vector {
            builder.values().append_value(v);
        }
        builder.append(true);
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(vec![id])),
                Arc::new(builder.finish()),
            ],
        )
        .unwrap()
    }

    fn tombstone_vector_batch(
        schema: &ArrowSchema,
        rows: &[(i32, Option<[f32; 4]>, bool)],
    ) -> RecordBatch {
        use arrow_array::builder::Float32Builder;

        let mut vector_builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for (_, vector, _) in rows {
            if let Some(vector) = vector {
                for value in vector {
                    vector_builder.values().append_value(*value);
                }
                vector_builder.append(true);
            } else {
                for _ in 0..4 {
                    vector_builder.values().append_null();
                }
                vector_builder.append(false);
            }
        }
        let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
        let tombstones: Vec<bool> = rows.iter().map(|(_, _, tombstone)| *tombstone).collect();

        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(vector_builder.finish()),
                Arc::new(BooleanArray::from(tombstones)),
            ],
        )
        .unwrap()
    }

    async fn create_dataset(uri: &str, batches: Vec<RecordBatch>) -> Dataset {
        let schema = batches[0].schema();
        let has_id = schema.column_with_name("id").is_some();
        let reader = RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema);
        let dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap();
        // Also write the standalone PK sidecar (on `id`) so an SSTable
        // source can be probed by the block-list (harmless for a base table).
        if has_id {
            crate::dataset::mem_wal::scanner::block_list::write_pk_sidecar(uri, &batches, &["id"])
                .await
                .unwrap();
        }
        dataset
    }

    #[tokio::test]
    async fn test_vector_search_plan_structure() {
        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[1, 2, 3]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema.clone(),
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner.plan_search(&query, 10, 8, None, false, 1.0).await;

        // Plan construction must succeed. Execution against empty data is a
        // separate concern handled by integration tests.
        plan.expect("planner should produce a plan even when memtables are empty");
    }

    #[tokio::test]
    async fn test_vector_search_validates_k_and_nprobes() {
        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[1, 2, 3]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let err = planner
            .plan_search(&query, 0, 1, None, false, 1.0)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("k must be positive"),
            "expected k validation error, got {err}"
        );

        let err = planner
            .plan_search(&query, 1, 0, None, false, 1.0)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("nprobes must be positive"),
            "expected nprobes validation error, got {err}"
        );

        let err = planner
            .plan_search_with_probe_bounds(
                &query,
                1,
                ProbeBounds {
                    minimum_nprobes: None,
                    maximum_nprobes: Some(0),
                },
                None,
                false,
                Some(1.0),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("maximum_nprobes must be positive"),
            "expected maximum_nprobes validation error, got {err}"
        );

        let err = planner
            .plan_search_with_probe_bounds(
                &query,
                1,
                ProbeBounds {
                    minimum_nprobes: Some(2),
                    maximum_nprobes: Some(1),
                },
                None,
                false,
                Some(1.0),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("minimum_nprobes (2) must not exceed maximum_nprobes (1)"),
            "expected probe-bound ordering error, got {err}"
        );
    }

    #[tokio::test]
    async fn test_projection_includes_pk() {
        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[1]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]);

        let _planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema.clone(),
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        // Project only "vector" - should also include "id" for staleness detection
        let cols =
            build_scanner_projection(Some(&["vector".to_string()]), &schema, &["id".to_string()]);

        assert!(cols.contains(&"vector".to_string()));
        assert!(cols.contains(&"id".to_string()));
    }

    /// `ef` is the fresh tier's only meaningful recall knob — its arms are
    /// HNSW-backed, and probe counts have nothing to probe here. A refined
    /// search defaults it to what a flushed generation's index would use. Before
    /// `with_ef` the planner had no way to express it at all, so every
    /// fresh-tier search ran at the graph default while the base arm honored
    /// whatever the caller asked for.
    #[tokio::test]
    async fn with_ef_reaches_the_memtable_arm() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_dataset =
            Arc::new(create_dataset(&base_uri, vec![create_test_batch(&schema, &[10, 20])]).await);

        let build_planner = || {
            let batch_store = Arc::new(BatchStore::with_capacity(16));
            let mut index_store = IndexStore::new();
            index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
            index_store.add_hnsw(
                "vector_hnsw".to_string(),
                1,
                "vector".to_string(),
                lance_linalg::distance::DistanceType::L2,
                64,
                8,
            );
            let batch = create_test_batch(&schema, &[1, 2, 3, 4]);
            batch_store.append(batch.clone()).unwrap();
            index_store
                .insert_with_batch_position(&batch, 0, Some(0))
                .unwrap();
            let collector = LsmDataSourceCollector::new(base_dataset.clone(), vec![])
                .with_in_memory_memtables(
                    uuid::Uuid::new_v4(),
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
            LsmVectorSearchPlanner::new(
                collector,
                vec!["id".to_string()],
                schema.clone(),
                "vector".to_string(),
                lance_linalg::distance::DistanceType::L2,
            )
        };

        let query = create_query_vector();
        let render = |plan: Arc<dyn ExecutionPlan>| {
            format!(
                "{}",
                datafusion::physical_plan::displayable(plan.as_ref()).indent(false)
            )
        };

        let defaulted = render(
            build_planner()
                .plan_search(&query, 3, 1, None, false, 1.0)
                .await
                .unwrap(),
        );
        assert!(
            !defaulted.contains("ef="),
            "unset ef must leave each arm at its own default: {defaulted}"
        );

        let widened = render(
            build_planner()
                .with_ef(Some(97))
                .plan_search(&query, 3, 1, None, false, 1.0)
                .await
                .unwrap(),
        );
        assert!(
            widened.contains("ef=97"),
            "with_ef must reach the memtable HNSW arm: {widened}"
        );

        let refined = |refine_factor, ef| {
            let planner = build_planner()
                .with_refine_factor(Some(refine_factor))
                .with_ef(ef);
            let query = query.clone();
            async move { planner.plan_search(&query, 10, 1, None, false, 1.0).await }
        };
        let plan = render(refined(10, None).await.unwrap());
        assert!(plan.contains("ef=150"), "1.5 * k * refine_factor: {plan}");
        let plan = render(refined(10, Some(97)).await.unwrap());
        assert!(plan.contains("ef=97"), "the caller's ef wins: {plan}");
        let plan = render(refined(1, None).await.unwrap());
        assert!(
            !plan.contains("ef="),
            "never below the graph default: {plan}"
        );
    }

    #[tokio::test]
    async fn test_vector_search_base_plus_active_returns_distance() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[10, 20, 30]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        // Active memtable with HNSW index over the "vector" column.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let batch = create_test_batch(&schema, &[1, 2, 3, 4]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 1.0)
            .await
            .expect("planner should produce a plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(total > 0, "expected at least one result row");

        let out_schema = batches[0].schema();
        let out_cols: Vec<String> = out_schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert!(
            out_schema.field_with_name(DISTANCE_COLUMN).is_ok(),
            "output schema is missing `_distance` column. Got: {:?}",
            out_cols
        );
        // Ranking should not add unrequested metadata to the output.
        assert!(out_schema.column_with_name(ROW_ADDR).is_none());
        assert!(
            out_schema.field_with_name("_rowid").is_err(),
            "`_rowid` leaked into output: {:?}",
            out_cols
        );
        assert!(
            out_schema
                .field_with_name(super::super::exec::MEMTABLE_GEN_COLUMN)
                .is_err(),
            "`_memtable_gen` leaked into output: {:?}",
            out_cols
        );

        // The nearest neighbor to the query vector should be id=1 (exact match),
        // and its `_distance` must be ~0 — verifying both the column is present
        // and the values are correct.
        let id_col = batches[0]
            .column_by_name("id")
            .expect("id column missing")
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("id column should be Int32");
        let dist_col = batches[0]
            .column_by_name(DISTANCE_COLUMN)
            .expect("_distance column missing")
            .as_any()
            .downcast_ref::<arrow_array::Float32Array>()
            .expect("_distance column should be Float32");
        assert_eq!(id_col.value(0), 1, "expected id=1 as nearest neighbor");
        assert!(
            dist_col.value(0).abs() < 1e-3,
            "expected near-zero distance for self-match, got {}",
            dist_col.value(0)
        );
    }

    #[rstest::rstest]
    #[case::flat_update(false, Some([10.0; 4]), false)]
    #[case::indexed_delete(true, None, true)]
    #[tokio::test]
    async fn test_vector_search_refills_shadowed_base_hit(
        #[case] indexed: bool,
        #[case] new_vector: Option<[f32; 4]>,
        #[case] tombstone: bool,
    ) {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::LsmScanner;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::IndexType;

        let base_schema = create_vector_schema();
        let mem_schema = create_vector_tombstone_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let q = [0.1, 0.2, 0.3, 0.4];
        let near = [0.12, 0.22, 0.32, 0.42];

        let mut base_dataset = create_dataset(
            &base_uri,
            vec![batch_rows(&base_schema, &[(1, q), (2, near)])],
        )
        .await;
        if indexed {
            let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
            base_dataset
                .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
                .await
                .unwrap();
        }

        let update = tombstone_vector_batch(&mem_schema, &[(1, new_vector, tombstone)]);
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        let (_, row_offset, batch_position) = batch_store.append(update.clone()).unwrap();
        index_store
            .insert_with_batch_position(&update, row_offset, Some(batch_position))
            .unwrap();

        let query = create_query_vector();
        let plan = LsmScanner::new(Arc::new(base_dataset), vec![], vec!["id".to_string()])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(index_store),
                        schema: mem_schema,
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
            .nearest("vector", &query, 1)
            .unwrap()
            .with_row_address()
            .create_plan()
            .await
            .unwrap();

        let hits = collect(plan.clone(), SessionContext::new().task_ctx())
            .await
            .unwrap();
        let rows = collect_id_dist(&hits);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 2);
        assert_eq!(
            hits[0][ROW_ADDR].as_ref(),
            &arrow_array::UInt64Array::from(vec![1])
        );
        if !indexed {
            let mut metrics = Default::default();
            collect_execution_metrics(plan.as_ref(), &mut metrics);
            assert_eq!(metrics.all_counts.get(ROWS_SCANNED_METRIC), Some(&2));
        }
    }

    /// A prefilter on a vector search must restrict the KNN to rows matching the
    /// predicate, even though the nearest (and second-nearest) rows fail it. The
    /// active memtable has an HNSW index, but a filtered search routes to the
    /// brute-force arm, which masks rows before the top-k cut.
    #[tokio::test]
    async fn test_vector_search_prefilter_restricts_to_matching_rows() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        // Base rows are far from the query and unindexed, so they are
        // searched flat; they pass `id >= 2` and rank behind every memtable
        // row, which still isolates the memtable prefilter for the top slots.
        let base_dataset = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[100, 200])]).await,
        );

        // Active memtable with ids 0..=3 (id=1 is the exact match, id=0 ties id=2).
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let batch = create_test_batch(&schema, &[0, 1, 2, 3]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        // `id >= 2` excludes the two nearest rows (id=1 exact, id=0 tie).
        .with_filter(Some(col("id").gt_eq(lit(2i32))));

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 10, 1, None, false, 1.0)
            .await
            .expect("planner should produce a filtered plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }

        // Only id=2 and id=3 satisfy `id >= 2`; the nearer id=0/id=1 are excluded.
        assert_eq!(
            ids.first().copied(),
            Some(2),
            "nearest matching row is id=2"
        );
        let mut sorted = ids.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            vec![2, 3, 100, 200],
            "prefilter must drop id=0 and id=1 (nearer but failing `id >= 2`); \
             the unindexed base rows pass the filter and are searched flat"
        );
    }

    /// `distance_range` must bound the search itself, not its result.
    ///
    /// Vectors are `id -> [id*0.1, ..]` and the query is id=1's vector, so L2^2
    /// distances are id=1: 0.0, id=0 and id=2: 0.04, id=3: 0.16, id=4: 0.36.
    ///
    /// The lower-bound probe is the sharp one. It excludes the *nearest* rows,
    /// which `VectorIndexExec` cannot honor: its HNSW search cuts to k first, so
    /// a `k = 2` search returns id=1 and id=0/id=2 and the bound then drops both,
    /// yielding nothing. Only the brute-force arm — which filters the complete
    /// candidate set before its cut — gets this right, so a lower bound must
    /// route there (see `MemTableScanner::plan_vector_search`). Regression for
    /// that routing guard.
    #[tokio::test]
    async fn test_vector_search_distance_range_bounds_the_search() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        // Base rows are unindexed, so they are searched flat. They are far from
        // the query, so they rank behind the memtable rows at k=2 and fail the
        // upper bound, which isolates the memtable arms.
        let base_dataset = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[100, 200])]).await,
        );

        let build_collector = || {
            let batch_store = Arc::new(BatchStore::with_capacity(16));
            let mut index_store = IndexStore::new();
            index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
            // An HNSW index must exist, or the arm falls back to brute force for
            // an unrelated reason and the routing guard goes untested.
            index_store.add_hnsw(
                "vector_hnsw".to_string(),
                1,
                "vector".to_string(),
                lance_linalg::distance::DistanceType::L2,
                64,
                8,
            );
            let batch = create_test_batch(&schema, &[0, 1, 2, 3, 4]);
            batch_store.append(batch.clone()).unwrap();
            index_store
                .insert_with_batch_position(&batch, 0, Some(0))
                .unwrap();
            LsmDataSourceCollector::new(base_dataset.clone(), vec![]).with_in_memory_memtables(
                uuid::Uuid::new_v4(),
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store: Arc::new(index_store),
                        schema: schema.clone(),
                        generation: 1,
                    },
                    frozen: vec![],
                },
            )
        };

        let run = async |lower: Option<f32>, upper: Option<f32>, k: usize| -> Vec<i32> {
            let planner = LsmVectorSearchPlanner::new(
                build_collector(),
                vec!["id".to_string()],
                schema.clone(),
                "vector".to_string(),
                lance_linalg::distance::DistanceType::L2,
            )
            .with_distance_range(lower, upper);
            let plan = planner
                .plan_search(&create_query_vector(), k, 1, None, false, 1.0)
                .await
                .expect("planner should produce a bounded plan");
            let stream = plan.execute(0, SessionContext::new().task_ctx()).unwrap();
            let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
            let mut ids: Vec<i32> = Vec::new();
            for b in &batches {
                let col = b
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                for i in 0..b.num_rows() {
                    ids.push(col.value(i));
                }
            }
            ids.sort();
            ids
        };

        // `_distance >= 0.1` keeps only id=3 (0.16) and id=4 (0.36). A top-k cut
        // taken before the bound would have returned id=1/id=0/id=2 and then
        // filtered them all away, leaving nothing.
        assert_eq!(
            run(Some(0.1), None, 2).await,
            vec![3, 4],
            "a lower bound must restrict the search: the two nearest in-range \
             rows are id=3 and id=4, not an empty result"
        );

        // `_distance < 0.1` keeps id=0, id=1, id=2. Safe on the HNSW arm — it
        // trims the far tail the top-k would have dropped anyway.
        assert_eq!(
            run(None, Some(0.1), 10).await,
            vec![0, 1, 2],
            "an upper bound must drop id=3 (0.16) and id=4 (0.36)"
        );
    }

    #[tokio::test]
    async fn test_vector_search_filtered_active_without_pk_keeps_all_matching_rows() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_dataset = Arc::new(
            create_dataset(&base_uri, vec![create_test_batch(&schema, &[100, 200])]).await,
        );

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let index_store = IndexStore::new();
        let batch = create_test_batch(&schema, &[1, 2, 3]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec![],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_filter(Some(col("id").gt_eq(lit(1i32))));

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 1.0)
            .await
            .expect("planner should produce a filtered active plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "no-PK filtered active vector search must not collapse all rows into one key"
        );
    }

    /// The *base* arm must apply the filter as a true prefilter, not a
    /// post-filter on the unfiltered top-k. The base is vector-indexed (so
    /// `fast_search` uses the index); the two rows nearest the query (id=1, id=2)
    /// fail the predicate while matching rows (id>=3) are farther. Without
    /// `scanner.prefilter(true)` the base arm runs the ANN unfiltered, takes the
    /// top-`k`, then post-filters — dropping every row. A true prefilter restricts
    /// the ANN to matching rows. Regression for a missing base-arm `prefilter(true)`.
    #[tokio::test]
    async fn test_vector_search_base_prefilter_is_not_a_lossy_postfilter() {
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        // L2 distance to the query grows monotonically with id (id=1 is the exact
        // match), so the two nearest rows are id=1, id=2 — both excluded by `id>=3`.
        let base_batch = create_test_batch(&schema, &[1, 2, 3, 4, 5, 6]);
        let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let base_dataset = Arc::new(base_dataset);

        let collector = LsmDataSourceCollector::new(base_dataset.clone(), vec![]);
        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_dataset(base_dataset)
        // Keeps only id>=3, the *farther* matches. A post-filter on the
        // unfiltered top-2 (id=1, id=2) would drop everything.
        .with_filter(Some(col("id").gt_eq(lit(3i32))));

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 2, 1, None, false, 1.0)
            .await
            .expect("planner should produce a filtered base plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids: Vec<i32> = Vec::new();
        for b in &batches {
            let col = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                ids.push(col.value(i));
            }
        }
        assert_eq!(
            ids.first().copied(),
            Some(3),
            "nearest matching base row is id=3; got {ids:?}"
        );
        let mut sorted = ids.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            vec![3, 4],
            "base prefilter must return the two nearest matches (id=3, id=4), not \
             post-filter the unfiltered top-2 (id=1, id=2) down to nothing; got {ids:?}"
        );
    }

    /// The vector index covers the whole base, but the index on the filter column
    /// was built before the nearest rows were appended. The filter must be
    /// evaluated on those rows, not treated as if they did not match.
    #[rstest::rstest]
    #[case::index_answers_the_filter(false)]
    #[case::index_answers_part_of_the_filter(true)]
    #[tokio::test]
    async fn test_vector_search_filters_rows_the_scalar_index_misses(#[case] residual: bool) {
        use crate::index::DatasetIndexExt;
        use crate::index::loading::DatasetIndexInternalExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::{col, lit};
        use lance_index::IndexType;
        use lance_index::scalar::ScalarIndexParams;
        use lance_linalg::distance::DistanceType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let far = create_test_batch(&schema, &(10..20).collect::<Vec<_>>());
        let mut base = create_dataset(&base_uri, vec![far]).await;
        base.create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        let near = create_test_batch(&schema, &[1, 2]);
        base.append(
            RecordBatchIterator::new(vec![Ok(near)], schema.clone()),
            None,
        )
        .await
        .unwrap();
        base.create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".to_string()),
            &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            true,
        )
        .await
        .unwrap();
        assert_eq!(base.unindexed_fragments("id_idx").await.unwrap().len(), 1);
        assert!(
            base.unindexed_fragments("vector_idx")
                .await
                .unwrap()
                .is_empty()
        );

        let mut filter = col("id").gt_eq(lit(0i32));
        if residual {
            filter = filter.and((col("id") % lit(10i32)).not_eq(lit(5i32)));
        }
        let plan = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(Arc::new(base), vec![]),
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            DistanceType::L2,
        )
        .with_filter(Some(filter))
        .plan_search(&create_query_vector(), 3, 1, None, false, 1.0)
        .await
        .unwrap();
        let batches = collect(plan, SessionContext::new().task_ctx())
            .await
            .unwrap();
        let ids: Vec<i32> = collect_id_dist(&batches)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec![1, 2, 10]);
    }

    /// The SSTable arm must also apply the filter as a true prefilter, and that
    /// prefiltered candidate set must compose with cross-generation block-list
    /// filtering plus over-fetch. Gen 1's closest predicate-matching row (id=3)
    /// is superseded by gen 2; a refill lets gen 1 still contribute
    /// the next live predicate match (id=4).
    #[rstest::rstest]
    #[case::stored_filter(false)]
    #[case::deferred_filter(true)]
    #[tokio::test]
    async fn test_vector_search_sstable_prefilter_composes_with_block_list(#[case] deferred: bool) {
        use crate::dataset::mem_wal::scanner::LsmScanner;
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);

        let q = [0.1, 0.2, 0.3, 0.4];
        let near = [0.12, 0.22, 0.32, 0.42];
        let far = [9.0, 9.0, 9.0, 9.0];

        // Gen 1: id=1 is nearest but fails the predicate. id=3 passes but is
        // stale (blocked by gen 2). id=4 is the next live predicate match.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let mut gen1 = create_dataset(
            &gen1_uri,
            vec![batch_rows(&schema, &[(1, q), (3, q), (4, near)])],
        )
        .await;
        gen1.create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();

        let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
        let (schema, filter, expected) = if deferred {
            // Gen 1 lacks the new column, so its search exhausts the source
            // before the SQL filter. Gen 2 shadows every row in gen 1.
            let new_field = Field::new("epoch", DataType::Int32, true);
            let gen2 = batch_rows(&schema, &[(1, far), (3, far), (4, far)])
                .try_with_column(new_field, Arc::new(Int32Array::from(vec![1; 3])))
                .unwrap();
            let schema = gen2.schema();
            create_dataset(&gen2_uri, vec![gen2]).await;
            (schema, "epoch IS NULL", Vec::new())
        } else {
            // Gen 2 shadows gen 1's close id=3 copy.
            let mut gen2 = create_dataset(&gen2_uri, vec![batch_rows(&schema, &[(3, far)])]).await;
            gen2.create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
                .await
                .unwrap();
            (schema, "id >= 3", vec![4])
        };

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());

        let query = create_query_vector();
        let plan =
            LsmScanner::without_base_table(schema, base_uri, vec![snapshot], vec!["id".into()])
                .filter(filter)
                .unwrap()
                .nearest("vector", &query, 1)
                .unwrap()
                .nprobes(1)
                .create_plan()
                .await
                .unwrap();
        let hits = collect(plan.clone(), SessionContext::new().task_ctx())
            .await
            .unwrap();
        let ids: Vec<i32> = collect_id_dist(&hits)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, expected);
        if deferred {
            let mut metrics = Default::default();
            collect_execution_metrics(plan.as_ref(), &mut metrics);
            assert_eq!(metrics.all_counts.get(PARTITIONS_SEARCHED_METRIC), Some(&1));
        }
    }

    /// An in-memtable update whose *newest* version fails the prefilter must
    /// exclude the PK entirely, not leak the stale older version that still
    /// passes. Regression for filter-before-dedup on the active arm: the filter
    /// is evaluated against the newest version of each PK.
    #[tokio::test]
    async fn test_vector_search_prefilter_excludes_pk_whose_newest_version_fails() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use arrow_array::StringArray;
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_schema::{DataType, Field};
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::TryStreamExt;

        let mut id_meta = std::collections::HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                false,
            ),
            Field::new("status", DataType::Utf8, false),
        ]));
        // Same PK id=5 appended twice (an in-memtable update): row0 "active"
        // (passes), row1 "archived" (the current version, fails the filter). Both
        // vectors are near the query.
        let make_batch = |statuses: &[&str]| -> RecordBatch {
            let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            for _ in statuses {
                for d in 0..4 {
                    vb.values().append_value(0.1 + d as f32 * 0.1);
                }
                vb.append(true);
            }
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![5; statuses.len()])),
                    Arc::new(vb.finish()),
                    Arc::new(StringArray::from(statuses.to_vec())),
                ],
            )
            .unwrap()
        };

        // The base holds a single far 'active' row: the unindexed base is
        // searched flat, making it the filter's only legitimate match, so a
        // leaked pk=5 would show up as a second row. (Use a non-conflicting
        // id to avoid any PK confusion.)
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let mut fb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for d in 0..4 {
            fb.values().append_value(100.0 + d as f32);
        }
        fb.append(true);
        let far = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![999])),
                Arc::new(fb.finish()),
                Arc::new(StringArray::from(vec!["active"])),
            ],
        )
        .unwrap();
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![far]).await);

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let batch = make_batch(&["active", "archived"]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
            uuid::Uuid::new_v4(),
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_filter(Some(col("status").eq(lit("active"))));

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 10, 1, None, false, 1.0)
            .await
            .expect("planner should produce a filtered plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let rows = collect_id_dist(&batches);
        let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![999],
            "pk=5's current version is 'archived' and must be excluded; a stale \
             'active' older version must not leak (filter evaluated on newest). \
             Only the base's own far 'active' row may match."
        );
    }

    /// Cross-arm stale rows must be blocked even if the newer active row fails
    /// the prefilter. The base copy of pk=5 matches `status = 'active'`, but the
    /// newer active copy is `archived`; pk=5 must be absent from the result.
    #[tokio::test]
    async fn test_vector_search_prefilter_blocks_base_when_active_newest_fails() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use arrow_array::StringArray;
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
        use arrow_schema::{DataType, Field};
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let mut id_meta = std::collections::HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                false,
            ),
            Field::new("status", DataType::Utf8, false),
        ]));
        let make_batch = |rows: &[(i32, [f32; 4], &str)]| -> RecordBatch {
            let mut vectors = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            for (_, vector, _) in rows {
                for value in vector {
                    vectors.values().append_value(*value);
                }
                vectors.append(true);
            }
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(
                        rows.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
                    )),
                    Arc::new(vectors.finish()),
                    Arc::new(StringArray::from(
                        rows.iter()
                            .map(|(_, _, status)| *status)
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        };

        let query = [0.1, 0.2, 0.3, 0.4];
        let fallback = [0.2, 0.3, 0.4, 0.5];

        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = make_batch(&[(5, query, "active"), (6, fallback, "active")]);
        let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let base_dataset = Arc::new(base_dataset);

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            16,
            4,
        );
        let active_batch = make_batch(&[(5, query, "archived")]);
        batch_store.append(active_batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let collector = LsmDataSourceCollector::new(base_dataset.clone(), vec![])
            .with_in_memory_memtables(
                uuid::Uuid::new_v4(),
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_dataset(base_dataset)
        .with_filter(Some(col("status").eq(lit("active"))));

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 10, 1, None, false, 1.0)
            .await
            .expect("planner should produce a filtered base+active plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let mut ids: Vec<i32> = collect_id_dist(&batches)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![6],
            "base pk=5 passes the filter but is superseded by active archived pk=5; got {ids:?}"
        );
    }

    #[tokio::test]
    async fn cross_gen_stale_version_blocked_by_newer_memtable() {
        // A PK updated ACROSS a freeze boundary: its old (near) version lives in
        // a frozen memtable, its new (far) version in the active one. Both are
        // in-memory `ActiveMemTable` sources, so each gets only a per-generation
        // recency filter (`NewestPkFilterExec`) — which can't see the newer gen.
        // The cross-generation block-list is the only thing that can drop the
        // stale near copy; if the active arm discards it, the frozen near version
        // leaks as a phantom near-neighbor. This is the residual wallop fuzz
        // delete/update phantom: the cluster constantly freezes memtables
        // (flush_interval ~250ms), so an insert and its later delete/update split
        // across in-memory generations.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        // Base seed far from the query; id=1 is not in the base.
        let base_dataset =
            Arc::new(create_dataset(&base_uri, vec![create_test_batch(&schema, &[99])]).await);

        // One in-memory memtable holding `id` at `vector`, with a PK + HNSW index.
        let make_gen = |id: i32, vector: [f32; 4], generation: u64| {
            let batch_store = Arc::new(BatchStore::with_capacity(16));
            let mut index_store = IndexStore::new();
            index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
            index_store.add_hnsw(
                "vector_hnsw".to_string(),
                1,
                "vector".to_string(),
                lance_linalg::distance::DistanceType::L2,
                64,
                8,
            );
            let batch = create_id_vector_batch(&schema, id, vector);
            batch_store.append(batch.clone()).unwrap();
            index_store
                .insert_with_batch_position(&batch, 0, Some(0))
                .unwrap();
            InMemoryMemTableRef {
                batch_store,
                index_store: Arc::new(index_store),
                schema: schema.clone(),
                generation,
            }
        };

        // Frozen gen=1: id=1 @ the query vector (distance ~0).
        let frozen = make_gen(1, [0.1, 0.2, 0.3, 0.4], 1);
        // Active gen=2: id=1 moved FAR — the newest version of the PK.
        let active = make_gen(1, [9.0, 9.0, 9.0, 9.0], 2);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active,
                frozen: vec![frozen],
            },
        );

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 1.0)
            .await
            .expect("planner should produce a plan");
        let ctx = SessionContext::new();
        let batches: Vec<RecordBatch> = plan
            .execute(0, ctx.task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut id1_distances = Vec::new();
        for b in &batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let dist = b
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                if ids.value(i) == 1 {
                    id1_distances.push(dist.value(i));
                }
            }
        }

        // id=1 must surface at most once, and only at its NEWEST (far) distance —
        // never the stale near ~0 copy the frozen generation still indexes.
        assert!(
            id1_distances.len() <= 1,
            "id=1 leaked its stale frozen copy (appears {} times): {id1_distances:?}",
            id1_distances.len()
        );
        if let Some(d) = id1_distances.first() {
            assert!(
                *d > 1.0,
                "id=1 surfaced at the stale near distance {d}; its newest version is far"
            );
        }
    }

    #[tokio::test]
    async fn test_vector_search_with_projection_returns_distance_and_pk() {
        // Regression for: active arm previously did NOT call `build_projection_for_knn`,
        // so when the caller passed `projection=Some([...])`, the active arm's output
        // dropped the PK column (and the staleness/dedup pipeline lost its hash input).
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[10]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let batch = create_test_batch(&schema, &[1, 2, 3, 4]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        // Caller asks for ONLY "vector"; PK "id" must still be in output because
        // canonical_output_schema auto-includes it.
        let query = create_query_vector();
        let projection = vec!["vector".to_string()];
        let plan = planner
            .plan_search(&query, 3, 1, Some(&projection), false, 1.0)
            .await
            .expect("planner should produce a plan");

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(total > 0, "expected at least one result row");

        let out_schema = batches[0].schema();
        assert!(
            out_schema.field_with_name("id").is_ok(),
            "PK column `id` should be auto-included even when user projects only `vector`"
        );
        assert!(out_schema.field_with_name("vector").is_ok());
        assert!(out_schema.field_with_name(DISTANCE_COLUMN).is_ok());
    }

    #[tokio::test]
    async fn test_vector_search_projection_with_explicit_distance_and_rowid() {
        // Regression: `_distance` / `_rowid` in projection must not break
        // the plan. `_distance` honored at requested position (no
        // duplication); `_rowid` honored as nullable.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[10]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let batch = create_test_batch(&schema, &[1, 2, 3, 4]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        // Caller explicitly puts `_distance` and `_rowid` in projection.
        let projection = vec![
            "_distance".to_string(),
            "vector".to_string(),
            "_rowid".to_string(),
        ];
        let plan = planner
            .plan_search(&query, 3, 1, Some(&projection), false, 1.0)
            .await
            .expect(
                "planner must accept `_distance`/`_rowid` in projection without breaking the plan",
            );

        let ctx = SessionContext::new();
        let stream = plan
            .execute(0, ctx.task_ctx())
            .expect("plan must execute when `_distance`/`_rowid` are in projection");
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(total > 0, "expected at least one result row");

        let out_schema = batches[0].schema();
        // `_distance` must appear exactly once — auto-managed, never duplicated.
        let distance_count = out_schema
            .fields()
            .iter()
            .filter(|f| f.name() == DISTANCE_COLUMN)
            .count();
        assert_eq!(
            distance_count,
            1,
            "`_distance` must appear exactly once in output, got schema: {:?}",
            out_schema
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>()
        );
        // User columns are still present.
        assert!(out_schema.field_with_name("vector").is_ok());
        // PK auto-included for staleness detection.
        assert!(out_schema.field_with_name("id").is_ok());
        // Top hit comes from the active memtable. Active-arm `_rowid` is
        // NULL by design (BatchStore position, not a Lance row id). Real
        // `_rowid` is only produced for base-table rows.
        assert!(out_schema.field_with_name("_rowid").is_ok());
        let rowid = batches[0].column_by_name("_rowid").unwrap();
        assert!(
            rowid.is_null(0),
            "active-memtable `_rowid` must be NULL (not a real Lance row id), got: {:?}",
            rowid
        );
    }

    #[tokio::test]
    async fn test_vector_search_strips_internal_columns_and_preserves_active_rows() {
        // Two regressions in one test:
        // (1) The plan must not leak internal columns (`_memtable_gen`,
        //     `_freshness`) into the user-visible output.
        // (2) Active-memtable rows must reach the output — the UnionExec puts
        //     them in non-zero partitions, and any downstream node that only
        //     reads partition 0 would silently drop them.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let base_batch = create_test_batch(&schema, &[10]);
        let base_dataset = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let batch = create_test_batch(&schema, &[1, 2, 3, 4]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 1.0)
            .await
            .expect("planner should produce a plan");

        // Each arm is independently newest-per-PK (active append-only data can
        // use HNSW directly; rewritten active data falls back to exact search)
        // and the block-list handles cross-gen, merged by a distance SPM. No
        // global PK dedup or source tag node is involved.
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_str.contains("LsmGlobalPkDedupExec") && !plan_str.contains("LsmSourceTagExec"),
            "vector plan must not contain a global PK dedup or source tag node, got:\n{}",
            plan_str
        );
        assert!(
            plan_str.contains("VectorIndexExec") && plan_str.contains("SortPreservingMergeExec"),
            "expected append-only active HNSW + distance merge, got:\n{}",
            plan_str
        );

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert!(total > 0, "expected at least one result row");

        let out_schema = batches[0].schema();
        assert!(out_schema.field_with_name(DISTANCE_COLUMN).is_ok());
        for internal in [super::super::exec::MEMTABLE_GEN_COLUMN, "_freshness"] {
            assert!(
                out_schema.field_with_name(internal).is_err(),
                "`{}` leaked into output: {:?}",
                internal,
                out_schema
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>(),
            );
        }

        // (2) Active-memtable rows must survive: the union emits base as
        // partition 0 and the active memtable as partition 1+. The active
        // memtable holds ids 1..=4; the base holds id 10. At least one id in
        // 1..=4 must appear, otherwise the SortPreservingMerge dropped the
        // non-zero partitions.
        let mut all_ids: Vec<i32> = Vec::new();
        for batch in &batches {
            let id_col = batch
                .column_by_name("id")
                .expect("id column missing")
                .as_any()
                .downcast_ref::<Int32Array>()
                .expect("id column should be Int32");
            for i in 0..batch.num_rows() {
                all_ids.push(id_col.value(i));
            }
        }
        assert!(
            all_ids.iter().any(|&id| (1..=4).contains(&id)),
            "expected at least one active-memtable row (id in 1..=4) — none found, so \
             active partitions were silently dropped. Got ids: {:?}",
            all_ids
        );
    }

    #[tokio::test]
    async fn test_vector_search_dedup_across_generations() {
        // Regression: same primary key inserted into two sources (older
        // SSTable gen and newer active memtable) with different vectors.
        // Without the cross-source PK dedup the older SSTable row would
        // still appear in top-k. The newer-generation row must win.
        //
        // We simulate a "SSTable gen 1" by writing a tiny Lance dataset
        // under {base_uri}/_mem_wal/{shard}/gen_1 and pointing the
        // collector at it. Real flush would reverse-write, but for this
        // test we only have one row in the SSTable gen so order is moot.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_path = temp_dir.path().to_str().unwrap();
        let base_uri = format!("{}/base", base_path);

        // SSTable gen 1 holds an older version of pk=1 with a "wrong" vector.
        let shard_id = uuid::Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let old_pk1 = create_test_batch_with_vector(&schema, 1, [9.0, 9.0, 9.0, 9.0]);
        create_dataset(&gen1_uri, vec![old_pk1]).await;

        // Active memtable holds the newer version of pk=1 with the
        // "right" vector close to the query, plus an unrelated pk=2.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let new_pk1 = create_test_batch_with_vector(&schema, 1, [0.1, 0.2, 0.3, 0.4]);
        let other = create_test_batch_with_vector(&schema, 2, [5.0, 5.0, 5.0, 5.0]);
        let (_, _, bp1) = batch_store.append(new_pk1.clone()).unwrap();
        index_store
            .insert_with_batch_position(&new_pk1, 0, Some(bp1))
            .unwrap();
        let (_, _, bp2) = batch_store.append(other.clone()).unwrap();
        index_store
            .insert_with_batch_position(&other, 1, Some(bp2))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![shard_snapshot])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store,
                        index_store,
                        schema: schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![],
                },
            );

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 5, 1, None, false, 1.0)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        let pk1_count = ids.iter().filter(|i| **i == 1).count();
        assert_eq!(
            pk1_count, 1,
            "pk=1 must appear exactly once in the merged top-k; got ids={:?}",
            ids,
        );
    }

    #[rstest::rstest]
    #[case::indexed(true)]
    #[case::flat(false)]
    #[tokio::test]
    async fn test_vector_search_system_columns_real_only_for_base(#[case] indexed: bool) {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::LsmScanner;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use arrow_array::UInt64Array;
        use lance_core::utils::address::RowAddress;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        // The nearest base row is in fragment 1, so its stable row ID (1)
        // cannot accidentally satisfy the physical address assertion.
        let base_batch = create_test_batch(&schema, &[99, 1]);
        let reader = RecordBatchIterator::new([Ok(base_batch)], schema.clone());
        let mut base_dataset = Dataset::write(
            reader,
            &base_uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        if indexed {
            base_dataset
                .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
                .await
                .unwrap();
        }

        // SSTable: id=2 (a separate Lance dataset under
        // {base_uri}/_mem_wal/{shard}/gen_1) with its own vector index.
        let shard_id = uuid::Uuid::new_v4();
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let gen1_batch = create_test_batch(&schema, &[2]);
        let mut gen1_dataset = create_dataset(&gen1_uri, vec![gen1_batch]).await;
        gen1_dataset
            .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();

        // Active memtable: id=3 with HNSW index.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let active_batch = create_test_batch(&schema, &[3]);
        batch_store.append(active_batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&active_batch, 0, Some(0))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let scanner = LsmScanner::new(
            Arc::new(base_dataset),
            vec![shard_snapshot],
            vec!["id".into()],
        )
        .with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store,
                    index_store,
                    schema: schema.clone(),
                    generation: 2,
                },
                frozen: vec![],
            },
        );

        let batch = scanner
            .project(&["id", "_rowid"])
            .unwrap()
            .with_row_address()
            .with_memtable_gen()
            .nearest("vector", create_query_vector().value(0).as_ref(), 3)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch.schema().field_names(),
            ["id", "_rowid", "_distance", "_rowaddr", "_memtable_gen"]
        );
        assert_eq!(batch["id"].as_ref(), &Int32Array::from(vec![1, 2, 3]));
        assert_eq!(
            batch["_rowid"].as_ref(),
            &UInt64Array::from(vec![Some(1), None, None])
        );
        let address = u64::from(RowAddress::new_from_parts(1, 0));
        assert_eq!(
            batch["_rowaddr"].as_ref(),
            &UInt64Array::from(vec![Some(address), None, None])
        );
        assert_eq!(
            batch["_memtable_gen"].as_ref(),
            &UInt64Array::from(vec![0, 1, 2])
        );
    }

    #[tokio::test]
    async fn test_vector_search_stored_generation_column() {
        use crate::dataset::mem_wal::scanner::LsmScanner;
        use arrow_array::UInt64Array;

        let data = create_test_batch(&create_vector_schema(), &[1, 2])
            .try_with_column(
                Field::new("_memtable_gen", DataType::Int32, false),
                Arc::new(Int32Array::from(vec![42, 43])),
            )
            .unwrap();
        let base = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(data.clone())], data.schema()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let scan = || {
            LsmScanner::new(base.clone(), vec![], vec!["id".into()])
                .nearest("vector", create_query_vector().value(0).as_ref(), 1)
                .unwrap()
                .filter("_memtable_gen = 43")
                .unwrap()
                .with_memtable_gen()
        };
        let stored = scan().try_into_batch().await.unwrap();
        assert_eq!(
            stored.schema().field_names(),
            ["id", "vector", "_memtable_gen", "_distance"]
        );
        assert_eq!(
            stored["_memtable_gen"].as_ref(),
            &Int32Array::from(vec![43])
        );

        let tagged = scan()
            .project(&["_rowaddr"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            tagged.schema().field_names(),
            ["_rowaddr", "id", "_distance", "_memtable_gen"]
        );
        assert_eq!(
            tagged["_memtable_gen"].as_ref(),
            &UInt64Array::from(vec![0])
        );
        assert_eq!(tagged["_rowaddr"].as_ref(), &UInt64Array::from(vec![1]));
        assert_eq!(tagged["id"].as_ref(), &Int32Array::from(vec![2]));
    }

    #[tokio::test]
    async fn test_vector_search_empty_plan_with_system_columns() {
        // Test 5 (vector_search slice): with no sources, the empty plan
        // must still expose user-requested system columns at the requested
        // position, plus `_distance` (always-on for KNN).
        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_system_columns(SystemColumns {
            row_address: true,
            memtable_gen: true,
        });

        let projection = vec![
            "_rowid".to_string(),
            "vector".to_string(),
            "_rowaddr".to_string(),
        ];
        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 5, 1, Some(&projection), false, 1.0)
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
                "_rowid".to_string(),
                "vector".to_string(),
                "_rowaddr".to_string(),
                "id".to_string(),        // PK auto-appended
                "_distance".to_string(), // always-on for KNN
                "_memtable_gen".to_string(),
            ],
            "empty KNN plan must honor user position for system cols and append PK + _distance"
        );
    }

    #[tokio::test]
    async fn test_vector_search_rejects_missing_projection_column() {
        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);
        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let projection = vec!["missing".to_string()];
        let query = create_query_vector();
        let err = planner
            .plan_search(&query, 5, 1, Some(&projection), false, 1.0)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("missing"),
            "unexpected missing-column projection error: {err}"
        );
    }

    #[tokio::test]
    async fn test_vector_search_without_base_table() {
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        // No base dataset written. Plan construction must still succeed and
        // exclude any base-table scan node.
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![]);

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 10, 8, None, false, 1.0)
            .await
            .expect("planner should produce a plan without a base table");

        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            !plan_str.contains("base/data"),
            "Plan must not scan base table, got: {}",
            plan_str
        );

        // Execute the plan so runtime issues (schema mismatches, missing
        // sources, etc.) surface here rather than at the call site.
        let ctx = datafusion::prelude::SessionContext::new();
        let stream = plan
            .execute(0, ctx.task_ctx())
            .expect("plan should execute without a base table");
        let batches: Vec<RecordBatch> = stream
            .try_collect()
            .await
            .expect("collecting batches should succeed");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0, "fresh tier with no sources should yield no rows");
    }

    /// Build a single-row batch with an explicit (id, vector) so tests can
    /// pin the within-source dedup against same-PK / different-vector
    /// inputs.
    fn create_test_batch_with_vector(
        schema: &ArrowSchema,
        id: i32,
        vector: [f32; 4],
    ) -> RecordBatch {
        use arrow_array::builder::Float32Builder;

        let mut vector_builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for v in &vector {
            vector_builder.values().append_value(*v);
        }
        vector_builder.append(true);
        let vector_array = vector_builder.finish();

        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(Int32Array::from(vec![id])), Arc::new(vector_array)],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_vector_search_dedup_within_active_memtable() {
        // Regression: same PK inserted twice into one active memtable with
        // *different* vectors. The exact active search must consider only the
        // newest version of each PK before top-k. The newer insert must win.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );

        // Two rows with pk=1, different vectors. b_new (last insert) is the
        // newer version that the LSM contract says should win.
        let b_old = create_test_batch_with_vector(&schema, 1, [9.0, 9.0, 9.0, 9.0]);
        let b_new = create_test_batch_with_vector(&schema, 1, [0.1, 0.2, 0.3, 0.4]);
        // An unrelated row so top-k has more than one PK to choose from.
        let b_other = create_test_batch_with_vector(&schema, 2, [5.0, 5.0, 5.0, 5.0]);

        let (_, _, bp_old) = batch_store.append(b_old.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_old, 0, Some(bp_old))
            .unwrap();
        let (_, _, bp_new) = batch_store.append(b_new.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_new, 1, Some(bp_new))
            .unwrap();
        let (_, _, bp_other) = batch_store.append(b_other.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b_other, 2, Some(bp_other))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        // Query is exactly the *newer* vector for pk=1. The exact active
        // memtable arm should dedup before top-k so pk=1 appears exactly once.
        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 5, 1, None, false, 1.0)
            .await
            .unwrap();

        // The active arm uses exact brute force when PK recency is configured;
        // there is no cross-source dedup fallback.
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_str.contains("MemTableBruteForceVectorExec"),
            "active vector arm must use exact brute-force PK recency, got:\n{}",
            plan_str
        );

        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        let pk1_count = ids.iter().filter(|i| **i == 1).count();
        assert_eq!(
            pk1_count, 1,
            "pk=1 must appear exactly once after within-source dedup; got ids={:?}",
            ids,
        );
    }

    #[tokio::test]
    async fn test_vector_search_active_stale_update_out_of_neighborhood() {
        // BUG REPRODUCTION (vector case: a PK update that moves out of the neighborhood).
        //
        // Within a *single* active memtable, pk=1 is first inserted ON the query
        // (distance ~0), then updated to a FAR vector. Exact brute force must
        // compute newest-per-PK over the whole memtable before top-k, so the
        // stale near row is dropped even though the fresh row is far away.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );

        // First append: stale pk=1 ON the query, plus five filler rows strictly
        // farther than pk=1 but far nearer than the eventual fresh pk=1.
        let q = [0.1, 0.2, 0.3, 0.4];
        let stale_then_fillers = batch_rows(
            &schema,
            &[
                (1, q),
                (10, [0.11, 0.21, 0.31, 0.41]),
                (11, [0.13, 0.23, 0.33, 0.43]),
                (12, [0.15, 0.25, 0.35, 0.45]),
                (13, [0.17, 0.27, 0.37, 0.47]),
                (14, [0.19, 0.29, 0.39, 0.49]),
            ],
        );
        let (bp0, off0, _) = batch_store.append(stale_then_fillers.clone()).unwrap();
        index_store
            .insert_with_batch_position(&stale_then_fillers, off0, Some(bp0))
            .unwrap();

        // Second append: the UPDATE — pk=1 moved far from the query. This is the
        // newest version (largest row position) but it sits well outside top-k.
        let fresh_pk1 = batch_rows(&schema, &[(1, [9.0, 9.0, 9.0, 9.0])]);
        let (bp1, off1, _) = batch_store.append(fresh_pk1.clone()).unwrap();
        index_store
            .insert_with_batch_position(&fresh_pk1, off1, Some(bp1))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        // k=3, no over-fetch: exact active search still computes
        // newest-per-PK across the whole memtable before top-k, so stale
        // pk1@near cannot leak even though fresh pk1@far ranks 7th by distance.
        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 1.0)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let rows = collect_id_dist(&batches);

        assert_eq!(
            rows.len(),
            3,
            "active PK recency filtering must not underfill k after dropping stale candidates; \
             results={:?}",
            rows
        );
        assert!(
            !rows.iter().any(|&(id, d)| id == 1 && d.abs() < 1e-3),
            "stale near pk=1 leaked: its live vector is far from the query, so it \
             must not appear at distance ~0. results={:?}",
            rows
        );
    }

    #[tokio::test]
    async fn test_vector_search_stale_read_when_fresh_falls_out_of_top_k() {
        // Regression for the cross-generation stale-read gap that the
        // PkBlockFilterExec block-list closes.
        //
        // Scenario:
        //   * Base (gen 0): stale pk=1 sitting on the query (distance ~0).
        //   * Active (gen 1): pk=1 updated to a far vector, plus pk=2 closer
        //     to the query than fresh pk=1. With k=1 the active arm surfaces
        //     pk=2 and drops fresh pk=1, so without the block-list the stale
        //     base copy of pk=1 wins top-1.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        // Base table (gen 0): the stale copy of pk=1 sits exactly on the query.
        let base_batch = create_test_batch_with_vector(&schema, 1, [0.1, 0.2, 0.3, 0.4]);
        let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let base_dataset = Arc::new(base_dataset);

        // Active memtable (gen 1): pk=1 updated to a far vector, plus a pk=2
        // that is closer to the query than fresh pk=1 — so with k=1 the
        // active arm surfaces pk=2 and drops fresh pk=1.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let fresh_pk1 = create_test_batch_with_vector(&schema, 1, [9.0, 9.0, 9.0, 9.0]);
        let pk2 = create_test_batch_with_vector(&schema, 2, [1.0, 1.0, 1.0, 1.0]);
        let (_, _, bp1) = batch_store.append(fresh_pk1.clone()).unwrap();
        index_store
            .insert_with_batch_position(&fresh_pk1, 0, Some(bp1))
            .unwrap();
        let (_, _, bp2) = batch_store.append(pk2.clone()).unwrap();
        index_store
            .insert_with_batch_position(&pk2, 1, Some(bp2))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 1, 1, None, false, 1.0)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut rows: Vec<(i32, f32)> = Vec::new();
        for b in &batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let dist = b
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.push((ids.value(i), dist.value(i)));
            }
        }

        // pk=1 was updated to a far vector; it must never be served at the
        // stale ~0 distance of the superseded base-table copy.
        assert!(
            rows.iter().all(|&(id, d)| !(id == 1 && d.abs() < 1e-3)),
            "stale read: pk=1 was updated to a far vector in gen 1, but the \
             stale base-table copy (distance ~0) was served because fresh \
             pk=1 fell out of the active arm's top-k and never deduped it; \
             got {:?}",
            rows
        );
        // Positive check: with the stale copy suppressed, the nearest *live*
        // neighbor is pk=2 — the top-1 result, not an empty or dropped-everything
        // result.
        assert_eq!(
            rows.len(),
            1,
            "k=1 must return exactly one row, got {:?}",
            rows
        );
        assert_eq!(
            rows[0].0, 2,
            "expected nearest live neighbor pk=2, got {:?}",
            rows
        );

        // The block-list is unconditional and cannot be disabled via
        // overfetch_factor; invalid sub-1.0 values are rejected instead.
        let err = planner
            .plan_search(&query, 1, 1, None, false, 0.0)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("overfetch_factor"),
            "unexpected error for invalid overfetch factor: {err}"
        );
    }

    /// Build a multi-row (id, vector) batch with explicit vectors, so a test can
    /// place some rows on the query and others nearby.
    /// Write `rows` as a dataset at `uri` with an IVF_HNSW_SQ index on `vector`.
    async fn hnsw_sq_generation(
        uri: &str,
        rows: &[(i32, [f32; 4])],
        distance: lance_linalg::distance::DistanceType,
    ) {
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use lance_index::IndexType;
        use lance_index::vector::hnsw::builder::HnswBuildParams;
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_index::vector::sq::builder::SQBuildParams;

        let mut dataset =
            create_dataset(uri, vec![batch_rows(&create_vector_schema(), rows)]).await;
        let params = VectorIndexParams::with_ivf_hnsw_sq_params(
            distance,
            IvfBuildParams::new(1),
            HnswBuildParams::default(),
            SQBuildParams::default(),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
    }

    fn batch_rows(schema: &ArrowSchema, rows: &[(i32, [f32; 4])]) -> RecordBatch {
        use arrow_array::builder::Float32Builder;
        let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for (_, v) in rows {
            for x in v {
                vb.values().append_value(*x);
            }
            vb.append(true);
        }
        let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(Int32Array::from(ids)), Arc::new(vb.finish())],
        )
        .unwrap()
    }

    #[rstest::rstest]
    #[case::zone_map_only(false)]
    #[case::zone_map_and_ivf_flat(true)]
    #[tokio::test]
    async fn test_cosine_mem_wal_skips_zone_map_on_vector_column(#[case] with_ivf: bool) {
        use crate::index::vector::VectorIndexParams;
        use arrow_array::Float32Array;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::{
            IndexType,
            scalar::{BuiltinIndexType, ScalarIndexParams},
        };
        use lance_linalg::distance::DistanceType;

        let schema = create_vector_schema();
        let rows = batch_rows(&schema, &[(1, [0.0, 1.0, 0.0, 0.0])]);
        let mut base = Dataset::write(
            RecordBatchIterator::new([Ok(rows)], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        base.create_index(
            &["vector"],
            IndexType::ZoneMap,
            Some("vector_zones".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
        let appended = batch_rows(&schema, &[(2, [0.8, 0.6, 0.0, 0.0])]);
        base.append(
            RecordBatchIterator::new([Ok(appended)], schema.clone()),
            None,
        )
        .await
        .unwrap();
        if with_ivf {
            base.create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ann".into()),
                &VectorIndexParams::ivf_flat(1, DistanceType::Cosine),
                false,
            )
            .await
            .unwrap();
        }

        let query = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 0.0, 0.0]),
            4,
        )
        .unwrap();
        let flat = base
            .scan()
            .nearest("vector", single_query_array(&query).as_ref(), 1)
            .unwrap()
            .distance_metric(DistanceType::Cosine)
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let expected = collect_id_dist(&[flat]);
        assert_eq!(expected.len(), 1);
        assert_eq!(expected[0].0, 2);
        assert!((expected[0].1 - 0.2).abs() < 1e-6);

        let plan = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(Arc::new(base), vec![]),
            vec!["id".into()],
            schema,
            "vector".into(),
            DistanceType::Cosine,
        )
        .plan_search(&query, 1, 1, None, false, 1.0)
        .await
        .unwrap();
        let plan_text = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(false)
            .to_string();
        assert_eq!(plan_text.contains("ANNSubIndex:"), with_ivf, "{plan_text}");
        let batches = plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual = collect_id_dist(&batches);
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].0, expected[0].0);
        assert!((actual[0].1 - expected[0].1).abs() < 1e-6);
    }

    #[rstest::rstest]
    #[case::rq(false)]
    #[case::sq(true)]
    #[tokio::test]
    async fn test_cosine_scanner_mem_wal_indexed_base_matches_active_arm(#[case] use_sq: bool) {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::{DatasetIndexExt, vector::VectorIndexParams};
        use arrow_array::{ArrayRef, Float32Array};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::{
            IndexType,
            vector::{
                bq::{RQBuildParams, RQRotationType},
                ivf::IvfBuildParams,
                sq::builder::SQBuildParams,
            },
        };
        use lance_linalg::distance::DistanceType;

        const DIM: usize = 32;
        let vectors = |coordinates: &[f32]| {
            FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values(coordinates.iter().flat_map(|&x| {
                    let mut vector = [0.0; DIM];
                    vector[0] = x;
                    vector[1] = (1.0 - x * x).sqrt();
                    vector
                })),
                DIM as i32,
            )
            .unwrap()
        };
        let batch = |ids: [i32; 2], coordinates: &[f32]| {
            RecordBatch::try_from_iter([
                ("id", Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef),
                ("vector", Arc::new(vectors(coordinates))),
            ])
            .unwrap()
        };
        let base_rows = batch([1, 3], &[1.0, 0.59]);
        let schema = base_rows.schema();
        let mut base = Dataset::write(
            RecordBatchIterator::new([Ok(base_rows)], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(vectors(&[0.0]))).unwrap();
        let params = if use_sq {
            VectorIndexParams::with_ivf_sq_params(
                DistanceType::Cosine,
                ivf,
                SQBuildParams::default(),
            )
        } else {
            VectorIndexParams::with_ivf_rq_params(
                DistanceType::Cosine,
                ivf,
                RQBuildParams::with_rotation_type(8, RQRotationType::Fast),
            )
        };
        base.create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let batch_store = Arc::new(BatchStore::with_capacity(2));
        let active_rows = batch([2, 4], &[0.65, 0.35]);
        batch_store.append(active_rows.clone()).unwrap();
        let index_store = IndexStore::new();
        index_store
            .insert_with_batch_position(&active_rows, 0, Some(0))
            .unwrap();
        // An active arm with no PK lookup keeps the base in approximate
        // mode. A nonempty PK lookup would cause the planner to refine it.
        let active = InMemoryMemTableRef {
            batch_store,
            index_store: Arc::new(index_store),
            schema: schema.clone(),
            generation: 1,
        };
        let base = Arc::new(base);
        let query = vectors(&[1.0]);
        for scale in [1.0, 2.0] {
            for range in [(None, None), (Some(0.30 * scale), Some(0.50 * scale))] {
                let collector = LsmDataSourceCollector::new(base.clone(), vec![])
                    .with_in_memory_memtables(
                        uuid::Uuid::new_v4(),
                        InMemoryMemTables {
                            active: active.clone(),
                            frozen: vec![],
                        },
                    );
                let plan = LsmVectorSearchPlanner::new(
                    collector,
                    vec!["id".to_string()],
                    schema.clone(),
                    "vector".to_string(),
                    DistanceType::Cosine,
                )
                .with_distance_scale(scale)
                .with_distance_range(range.0, range.1)
                .plan_search(&query, 4, 1, None, false, 1.0)
                .await
                .unwrap();
                let batches: Vec<RecordBatch> = plan
                    .execute(0, SessionContext::new().task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                let rows = collect_id_dist(&batches);
                let all = [(1, 0.0), (2, 0.35), (3, 0.41), (4, 0.65)];
                let expected = if range.0.is_some() {
                    &all[1..3]
                } else {
                    &all[..]
                };
                assert_eq!(
                    rows.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
                    expected.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
                    "scale={scale}, range={range:?}, rows={rows:?}",
                );
                for ((id, distance), (_, exact)) in rows.into_iter().zip(expected) {
                    assert!(
                        (distance - exact * scale).abs() < 0.01 * scale,
                        "scale={scale}, id={id}, distance={distance}"
                    );
                }
            }
        }
    }

    #[rstest::rstest]
    #[case::xtr_hnsw_sq(false)]
    #[case::warp_rq(true)]
    #[tokio::test]
    async fn test_mem_wal_multivector_cosine_preserves_arm_scale(#[case] use_rq: bool) {
        use arrow_array::{Array, ArrayRef, Float32Array, ListArray};
        use arrow_buffer::OffsetBuffer;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_index::IndexType;
        use lance_index::vector::{
            bq::{RQBuildParams, RQRotationType},
            hnsw::builder::HnswBuildParams,
            ivf::IvfBuildParams,
            sq::builder::SQBuildParams,
        };
        use lance_linalg::distance::DistanceType;

        use crate::index::vector::VectorIndexParams;

        const DIM: usize = 32;
        let vectors = |cosines: &[f32]| {
            FixedSizeListArray::try_new_from_values(
                Float32Array::from_iter_values(cosines.iter().flat_map(|&x| {
                    let mut vector = [0.0; DIM];
                    vector[0] = x;
                    vector[1] = (1.0 - x * x).sqrt();
                    vector
                })),
                DIM as i32,
            )
            .unwrap()
        };
        let tokens = Arc::new(vectors(&[1.0, 0.9, 0.6]));
        let docs = ListArray::new(
            Arc::new(Field::new("item", tokens.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 1, 2, 3].into()),
            tokens,
            None,
        );
        let rows = RecordBatch::try_from_iter([
            ("id", Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef),
            ("vector", Arc::new(docs) as ArrayRef),
        ])
        .unwrap();
        let schema = rows.schema();
        let mut base = Dataset::write(
            RecordBatchIterator::new([Ok(rows)], schema.clone()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let metric = DistanceType::Cosine;
        let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(vectors(&[0.0]))).unwrap();
        let params = if use_rq {
            VectorIndexParams::with_ivf_rq_params(
                metric,
                ivf,
                RQBuildParams::with_rotation_type(8, RQRotationType::Fast),
            )
        } else {
            VectorIndexParams::with_ivf_hnsw_sq_params(
                metric,
                ivf,
                HnswBuildParams::default(),
                SQBuildParams::default(),
            )
        };
        base.create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let query = vectors(&[1.0]);
        let planner = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(Arc::new(base), vec![]),
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            metric,
        )
        .with_distance_scale(2.0);
        let (planner, expected): (_, &[(i32, f32)]) = if use_rq {
            (
                planner.with_distance_range(Some(0.7), Some(0.9)),
                &[(2, 0.8)],
            )
        } else {
            (planner, &[(0, 0.0), (1, 0.2), (2, 0.8)])
        };
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 1.0)
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let scores = collect_id_dist(&batches);
        assert_eq!(scores.len(), expected.len(), "{scores:?}");
        for ((id, distance), &(expected_id, expected_distance)) in scores.into_iter().zip(expected)
        {
            assert_eq!(id, expected_id);
            assert!((distance - expected_distance).abs() < 0.02);
        }
    }

    /// Collect (id, distance) pairs from a KNN result stream.
    fn collect_id_dist(batches: &[RecordBatch]) -> Vec<(i32, f32)> {
        let mut rows = Vec::new();
        for b in batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let dist = b
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.push((ids.value(i), dist.value(i)));
            }
        }
        rows
    }

    #[tokio::test]
    async fn test_vector_search_overfetch_backfills_when_top_k_all_stale() {
        // A source whose entire top-k is stale must still yield k live results
        // from its next-nearest rows: the over-fetch backfills the dropped rows.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        // Base (gen 0): pk 1,2,3 sit ON the query (stale); pk 4,5,6 are nearby
        // and live. The nearest 3 base rows are all about to be superseded.
        let q = [0.1, 0.2, 0.3, 0.4];
        let near = [0.12, 0.22, 0.32, 0.42];
        let base_batch = batch_rows(
            &schema,
            &[(1, q), (2, q), (3, q), (4, near), (5, near), (6, near)],
        );
        let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let base_dataset = Arc::new(base_dataset);

        // Active (gen 1): pk 1,2,3 re-inserted with a far vector (the fresh value).
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let far = [9.0, 9.0, 9.0, 9.0];
        let active_batch = batch_rows(&schema, &[(1, far), (2, far), (3, far)]);
        let (_, _, bp) = batch_store.append(active_batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&active_batch, 0, Some(bp))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        // Over-fetch (2.5x) so the post-filter can backfill the all-stale top-k.
        let plan = planner
            .plan_search(&query, 3, 1, None, false, 2.5)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let rows = collect_id_dist(&batches);

        // No under-fill: still exactly k=3 rows, the next-nearest live ones.
        assert_eq!(rows.len(), 3, "expected k=3 live results, got {:?}", rows);
        let ids: std::collections::HashSet<i32> = rows.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            std::collections::HashSet::from([4, 5, 6]),
            "expected the next-nearest live rows {{4,5,6}}, got {:?}",
            rows
        );
        // No stale read: no pk in 1..=3 served at the superseded ~0 distance.
        assert!(
            rows.iter()
                .all(|&(id, d)| !((1..=3).contains(&id) && d.abs() < 1e-3)),
            "stale read: a superseded base row was served; got {:?}",
            rows
        );
    }

    /// The SSTable and active memtable must share the requested cosine scale.
    #[tokio::test]
    async fn test_vector_search_cosine_arms_share_one_scale() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_linalg::distance::DistanceType;

        // A vector of norm `norm` whose cosine distance to the query is `cos_distance`.
        let at = |cos_distance: f32, norm: f32| {
            let cos = 1.0 - cos_distance;
            [norm * cos, norm * (1.0 - cos * cos).sqrt(), 0.0, 0.0]
        };
        let query = {
            use arrow_array::builder::Float32Builder;
            let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            builder.values().append_slice(&[1.0, 0.0, 0.0, 0.0]);
            builder.append(true);
            builder.finish()
        };
        // Exact cosine distance by id; the arms alternate so a scale mismatch
        // between them reorders the result.
        let expected = [(1, 0.05), (3, 0.2), (2, 0.4), (4, 0.6)];

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();

        // SSTable: ids 1 and 2, plus far rows so SQ has a spread to train on.
        let mut sstable_rows = vec![(1, at(0.05, 3.0)), (2, at(0.4, 2.0))];
        sstable_rows.extend((10..20).map(|id| (id, at(1.9, 1.0 + id as f32 * 0.1))));
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        hnsw_sq_generation(&gen1_uri, &sstable_rows, DistanceType::Cosine).await;

        // Active memtable: ids 3 and 4.
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            DistanceType::Cosine,
            64,
            8,
        );
        let batch = batch_rows(&schema, &[(3, at(0.2, 0.5)), (4, at(0.6, 1.0))]);
        batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, 0, Some(0))
            .unwrap();
        let active = InMemoryMemTableRef {
            batch_store,
            index_store: Arc::new(index_store),
            schema: schema.clone(),
            generation: 2,
        };

        let search = |scale: f32, refine: Option<u32>, range: (Option<f32>, Option<f32>)| {
            let snapshot = ShardSnapshot::new(shard_id)
                .with_current_generation(2)
                .with_sstable(1, "gen_1".to_string());
            let collector =
                LsmDataSourceCollector::without_base_table(base_uri.clone(), vec![snapshot])
                    .with_in_memory_memtables(
                        shard_id,
                        InMemoryMemTables {
                            active: active.clone(),
                            frozen: vec![],
                        },
                    );
            let planner = LsmVectorSearchPlanner::new(
                collector,
                vec!["id".to_string()],
                schema.clone(),
                "vector".to_string(),
                DistanceType::Cosine,
            )
            .with_distance_scale(scale)
            .with_refine_factor(refine)
            .with_distance_range(range.0, range.1);
            let query = query.clone();
            async move {
                let plan = planner
                    .plan_search(&query, 4, 1, None, false, 1.0)
                    .await
                    .unwrap();
                let batches: Vec<RecordBatch> = plan
                    .execute(0, SessionContext::new().task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                collect_id_dist(&batches)
            }
        };
        let assert_on_scale = |rows: &[(i32, f32)], scale: f32, what: &str| {
            let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
            assert_eq!(ids, vec![1, 3, 2, 4], "{what}: wrong order, got {rows:?}");
            for ((id, distance), (_, exact)) in rows.iter().zip(expected) {
                assert!(
                    (distance - exact * scale).abs() < 0.02 * scale,
                    "{what}: id={id} reported {distance}, expected {}",
                    exact * scale
                );
            }
        };

        assert_on_scale(&search(1.0, None, (None, None)).await, 1.0, "exact scale");
        assert_on_scale(
            &search(2.0, None, (None, None)).await,
            2.0,
            "caller-declared scale",
        );
        // Refining reports exact distances whatever the scale.
        assert_on_scale(&search(2.0, Some(1), (None, None)).await, 1.0, "refined");

        // On the 2x scale, [0.3, 1.0) is cosine distance [0.15, 0.5): one row
        // from each arm.
        let ids: Vec<i32> = search(2.0, None, (Some(0.3), Some(1.0)))
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            ids,
            vec![3, 2],
            "distance_range must apply on the scale it is given in"
        );
    }

    #[tokio::test]
    async fn test_vector_search_sstable_without_vector_index_is_searched_flat() {
        // A generation flushed while the column was not maintained carries no
        // vector index; `fast_search` over it returned nothing and its rows
        // vanished from every vector search.
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_linalg::distance::DistanceType;

        let at = |cos_distance: f32, norm: f32| {
            let cos = 1.0 - cos_distance;
            [norm * cos, norm * (1.0 - cos * cos).sqrt(), 0.0, 0.0]
        };
        let query = {
            use arrow_array::builder::Float32Builder;
            let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            builder.values().append_slice(&[1.0, 0.0, 0.0, 0.0]);
            builder.append(true);
            builder.finish()
        };
        let expected = [(1, 0.05), (2, 0.4)];

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let mut rows = vec![(1, at(0.05, 3.0)), (2, at(0.4, 2.0))];
        rows.extend((10..20).map(|id| (id, at(1.9, 1.0))));
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        create_dataset(&gen1_uri, vec![batch_rows(&schema, &rows)]).await;

        let search = |scale: f32, refine: Option<u32>| {
            let snapshot = ShardSnapshot::new(shard_id)
                .with_current_generation(2)
                .with_sstable(1, "gen_1".to_string());
            let collector =
                LsmDataSourceCollector::without_base_table(base_uri.clone(), vec![snapshot]);
            let planner = LsmVectorSearchPlanner::new(
                collector,
                vec!["id".to_string()],
                schema.clone(),
                "vector".to_string(),
                DistanceType::Cosine,
            )
            .with_distance_scale(scale)
            .with_refine_factor(refine);
            let query = query.clone();
            async move {
                let plan = planner
                    .plan_search(&query, 2, 1, None, false, 1.0)
                    .await
                    .unwrap();
                let batches: Vec<RecordBatch> = plan
                    .execute(0, SessionContext::new().task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                collect_id_dist(&batches)
            }
        };
        for (scale, refine, reported) in [(1.0, None, 1.0), (2.0, None, 2.0), (2.0, Some(1), 1.0)] {
            let rows = search(scale, refine).await;
            let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
            assert_eq!(
                ids,
                vec![1, 2],
                "scale={scale} refine={refine:?}: got {rows:?}"
            );
            for ((id, distance), (_, exact)) in rows.iter().zip(expected) {
                assert!(
                    (distance - exact * reported).abs() < 1e-4,
                    "scale={scale} refine={refine:?}: id={id} reported {distance}, expected {}",
                    exact * reported
                );
            }
        }
    }

    #[tokio::test]
    async fn test_vector_search_base_without_vector_index_is_searched_flat() {
        // A base with no vector index usable for the query (none on the
        // column, or one with another metric): `fast_search` over it returned
        // an EmptyExec and its rows silently vanished from every vector search.
        use crate::index::DatasetIndexExt;
        use crate::index::loading::DatasetIndexInternalExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_index::IndexType;
        use lance_linalg::distance::DistanceType;

        let at = |cos_distance: f32, norm: f32| {
            let cos = 1.0 - cos_distance;
            [norm * cos, norm * (1.0 - cos * cos).sqrt(), 0.0, 0.0]
        };
        let query = {
            use arrow_array::builder::Float32Builder;
            let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            builder.values().append_slice(&[1.0, 0.0, 0.0, 0.0]);
            builder.append(true);
            builder.finish()
        };
        let expected = [(1, 0.05), (2, 0.4)];
        let cosine_index = VectorIndexParams::ivf_flat(1, DistanceType::Cosine);

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let mut rows = vec![(1, at(0.05, 3.0)), (2, at(0.4, 2.0))];
        rows.extend((10..=20).map(|id| (id, at(1.9, 1.0))));
        let mut base_dataset = create_dataset(&base_uri, vec![batch_rows(&schema, &rows)]).await;

        let search =
            |base_dataset: &Dataset, scale: f32, refine: Option<u32>, upper: Option<f32>| {
                let planner = LsmVectorSearchPlanner::new(
                    LsmDataSourceCollector::new(Arc::new(base_dataset.clone()), vec![]),
                    vec!["id".to_string()],
                    schema.clone(),
                    "vector".to_string(),
                    DistanceType::Cosine,
                )
                .with_distance_scale(scale)
                .with_refine_factor(refine)
                .with_distance_range(None, upper);
                let query = query.clone();
                async move {
                    let plan = planner
                        .plan_search(&query, 2, 1, None, false, 1.0)
                        .await
                        .unwrap();
                    let batches: Vec<RecordBatch> = plan
                        .execute(0, SessionContext::new().task_ctx())
                        .unwrap()
                        .try_collect()
                        .await
                        .unwrap();
                    collect_id_dist(&batches)
                }
            };
        // Exact top-k the searched base must return, and the ids an upper bound
        // of 0.5 on the 2x scale (exact distance 0.25) leaves at k=2.
        let check = async |what: &str,
                           base_dataset: &Dataset,
                           expected: [(i32, f32); 2],
                           bound_ids: Vec<i32>| {
            // Flat distances are exact, rescaled to the plan's scale; a refined
            // plan reports exact distances.
            for (scale, refine, reported) in
                [(1.0, None, 1.0), (2.0, None, 2.0), (2.0, Some(1), 1.0)]
            {
                let rows = search(base_dataset, scale, refine, None).await;
                let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
                let want: Vec<i32> = expected.iter().map(|(id, _)| *id).collect();
                assert_eq!(
                    ids, want,
                    "{what}, scale={scale} refine={refine:?}: got {rows:?}"
                );
                for ((id, distance), (_, exact)) in rows.iter().zip(expected) {
                    assert!(
                        (distance - exact * reported).abs() < 1e-4,
                        "{what}, scale={scale} refine={refine:?}: id={id} reported \
                             {distance}, expected {}",
                        exact * reported
                    );
                }
            }
            // The range is given on the plan's scale, so an upper bound is
            // divided by the same factor as the distances are multiplied by.
            let rows = search(base_dataset, 2.0, None, Some(0.5)).await;
            let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
            assert_eq!(
                ids, bound_ids,
                "{what}, bounded on the 2x scale: got {rows:?}"
            );
        };

        check("unindexed base", &base_dataset, expected, vec![1]).await;

        // An index whose metric differs from the query's is not usable either;
        // the arm must fall back to flat instead of returning nothing.
        let l2_index = VectorIndexParams::ivf_flat(1, DistanceType::L2);
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &l2_index, true)
            .await
            .unwrap();
        check(
            "metric-mismatched base index",
            &base_dataset,
            expected,
            vec![1],
        )
        .await;

        // A built index that covered no rows — a `train(false)` build, or a
        // quantizer that could not train yet — declares the column, a known type
        // and a matching metric, so metadata alone calls it usable. `fast_search`
        // over it still returns nothing: the scanner rejects a segment covering no
        // fragment, and the base's rows vanished.
        let definition_only_uri = format!("{}/definition_only", temp_dir.path().to_str().unwrap());
        let mut definition_only =
            create_dataset(&definition_only_uri, vec![batch_rows(&schema, &rows)]).await;
        definition_only
            .create_index_builder(&["vector"], IndexType::Vector, &cosine_index)
            .name("vector_idx".to_string())
            .train(false)
            .await
            .unwrap();
        assert!(
            definition_only
                .load_indices_by_name("vector_idx")
                .await
                .unwrap()[0]
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .is_empty(),
            "a `train(false)` build must cover no rows"
        );
        check(
            "definition-only matching index",
            &definition_only,
            expected,
            vec![1],
        )
        .await;

        // An index that covers only the fragments it was built over. The row
        // appended afterwards is nearer than every indexed row, so a search that
        // skips it lands on the wrong top-k.
        let appended_uri = format!("{}/appended", temp_dir.path().to_str().unwrap());
        let mut appended = create_dataset(&appended_uri, vec![batch_rows(&schema, &rows)]).await;
        appended
            .create_index(&["vector"], IndexType::Vector, None, &cosine_index, true)
            .await
            .unwrap();
        let appended_batch = batch_rows(&schema, &[(3, at(0.01, 1.0))]);
        let appended_schema = appended_batch.schema();
        appended
            .append(
                RecordBatchIterator::new(vec![Ok(appended_batch)], appended_schema),
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            appended
                .unindexed_fragments("vector_idx")
                .await
                .unwrap()
                .len(),
            1,
            "the appended fragment must be outside the index's coverage"
        );
        check(
            "base with an uncovered appended fragment",
            &appended,
            [(3, 0.01), (1, 0.05)],
            vec![3, 1],
        )
        .await;

        // A usable index already reports on the plan's scale, so an indexed
        // base is never rescaled.
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &cosine_index, true)
            .await
            .unwrap();
        let native = search(&base_dataset, 1.0, None, None).await;
        let on_2x_scale = search(&base_dataset, 2.0, None, None).await;
        assert_eq!(native.len(), 2, "indexed base: got {native:?}");
        assert_eq!(
            on_2x_scale, native,
            "an indexed base must report the index's distances unchanged"
        );
    }

    #[tokio::test]
    async fn test_vector_search_sstable_superseded_by_newer_sstable() {
        // An older SSTable's stale row must be suppressed by a newer
        // SSTable (cross-SSTable blocking, no base/active involved).
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);

        let q = [0.1, 0.2, 0.3, 0.4];
        let far = [9.0, 9.0, 9.0, 9.0];
        let near = [0.12, 0.22, 0.32, 0.42];

        // gen 1 (older): stale pk=1 sitting on the query.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let mut gen1 = create_dataset(&gen1_uri, vec![batch_rows(&schema, &[(1, q)])]).await;
        gen1.create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();

        // gen 2 (newer): fresh pk=1 (far) + an unrelated nearby pk=2.
        let gen2_uri = format!("{}/_mem_wal/{}/gen_2", base_uri, shard_id);
        let mut gen2 =
            create_dataset(&gen2_uri, vec![batch_rows(&schema, &[(1, far), (2, near)])]).await;
        gen2.create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(3)
            .with_sstable(1, "gen_1".to_string())
            .with_sstable(2, "gen_2".to_string());
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![snapshot]);

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 1, 1, None, false, 1.0)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let rows = collect_id_dist(&batches);

        // gen1's stale pk=1 (distance ~0) is blocked by gen2; the nearest live
        // neighbor is the unrelated pk=2.
        assert_eq!(rows.len(), 1, "expected one result, got {:?}", rows);
        assert_eq!(
            rows[0].0, 2,
            "expected nearest live row pk=2, got {:?}",
            rows
        );
    }

    #[test]
    fn indexed_arm_ef_is_the_smallest_valid_beam() {
        // (ef, requested_k, arm_k, refine_factor) -> arm ef
        for (ef, requested_k, arm_k, refine, expected) in [
            (Some(10), 10, 14, None, Some(14)),
            (Some(100), 10, 14, None, Some(100)),
            // Every row of a large generation: its candidate count, not `ef * rows / k`.
            (Some(1_000), 10, 1_000_000, None, Some(1_000_000)),
            (Some(1_000), 10, 1_000_000, Some(2), Some(2_000_000)),
            // A generation with fewer rows than `k` keeps the caller's `ef`.
            (Some(200), 100, 1, Some(2), Some(200)),
            // Below the caller's own candidate count: unchanged, so it fails.
            (Some(5), 10, 14, None, Some(5)),
            (Some(199), 100, 1, Some(2), Some(199)),
            (None, 10, 14, Some(2), None),
        ] {
            assert_eq!(
                indexed_arm_ef(ef, requested_k, arm_k, refine),
                expected,
                "ef={ef:?} k={requested_k} arm_k={arm_k} refine={refine:?}"
            );
        }
    }

    /// An over-fetched arm accepts the caller's `ef`; an `ef` below `k * refine_factor` still fails.
    #[tokio::test]
    async fn test_vector_search_ef_covers_an_arms_overfetch() {
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_linalg::distance::DistanceType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let gen_uri = |g: u64| format!("{}/_mem_wal/{}/gen_{}", base_uri, shard_id, g);
        // Gen 2 rewrites id 1, so gen 1 is block-listed and over-fetched.
        let rows: Vec<_> = (1..=20).map(|id| (id, [id as f32 * 0.05; 4])).collect();
        hnsw_sq_generation(&gen_uri(1), &rows, DistanceType::L2).await;
        create_dataset(&gen_uri(2), vec![batch_rows(&schema, &[(1, [9.0; 4])])]).await;

        let k = 4;
        let query = create_query_vector();
        let search = |ef: Option<usize>, refine: Option<u32>, overfetch: f64| {
            let snapshot = ShardSnapshot::new(shard_id)
                .with_current_generation(3)
                .with_sstable(1, "gen_1".to_string())
                .with_sstable(2, "gen_2".to_string());
            let planner = LsmVectorSearchPlanner::new(
                LsmDataSourceCollector::without_base_table(base_uri.clone(), vec![snapshot]),
                vec!["id".to_string()],
                schema.clone(),
                "vector".to_string(),
                DistanceType::L2,
            )
            .with_ef(ef)
            .with_refine_factor(refine);
            let query = query.clone();
            async move {
                let plan = planner
                    .plan_search(&query, k, 1, None, false, overfetch)
                    .await
                    .unwrap();
                let batches: Vec<RecordBatch> = plan
                    .execute(0, SessionContext::new().task_ctx())
                    .unwrap()
                    .try_collect()
                    .await
                    .map_err(|e| e.to_string())?;
                Ok::<_, String>(collect_id_dist(&batches))
            }
        };

        assert_eq!(
            search(Some(k), None, 2.0).await.unwrap(),
            search(None, None, 2.0).await.unwrap()
        );
        assert_eq!(
            search(Some(2 * k), Some(2), 2.0).await.unwrap(),
            search(None, Some(2), 2.0).await.unwrap()
        );
        let err = search(Some(k), Some(2), 1.0).await.unwrap_err();
        assert!(
            err.contains("ef must be greater than or equal to k"),
            "{err}"
        );
    }

    fn create_multicol_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            Field::new("id1", DataType::Int32, false),
            Field::new("id2", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                false,
            ),
        ]))
    }

    fn multicol_batch(schema: &ArrowSchema, rows: &[((i32, i32), [f32; 4])]) -> RecordBatch {
        use arrow_array::builder::Float32Builder;
        let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
        for (_, v) in rows {
            for x in v {
                vb.values().append_value(*x);
            }
            vb.append(true);
        }
        let id1: Vec<i32> = rows.iter().map(|((a, _), _)| *a).collect();
        let id2: Vec<i32> = rows.iter().map(|((_, b), _)| *b).collect();
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from(id1)),
                Arc::new(Int32Array::from(id2)),
                Arc::new(vb.finish()),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_vector_search_stale_read_with_composite_pk() {
        // The block-list must key on the full composite PK: a base row updated in
        // the active memtable (matched on (id1,id2)) must be suppressed.
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let schema = create_multicol_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let q = [0.1, 0.2, 0.3, 0.4];
        let far = [9.0, 9.0, 9.0, 9.0];
        let near = [0.12, 0.22, 0.32, 0.42];

        // Base: composite pk (1,1) on the query (stale).
        let base_batch = multicol_batch(&schema, &[((1, 1), q)]);
        let mut base_dataset = create_dataset(&base_uri, vec![base_batch]).await;
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        base_dataset
            .create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let base_dataset = Arc::new(base_dataset);

        // Active: (1,1) re-inserted far (fresh) + an unrelated nearby (2,2).
        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[
            ("id1".to_string(), FieldId::from(0)),
            ("id2".to_string(), FieldId::from(1)),
        ]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let active_batch = multicol_batch(&schema, &[((1, 1), far), ((2, 2), near)]);
        let (_, _, bp) = batch_store.append(active_batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&active_batch, 0, Some(bp))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
        let collector = LsmDataSourceCollector::new(base_dataset, vec![]).with_in_memory_memtables(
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id1".to_string(), "id2".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 1, 1, None, false, 1.0)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        // The stale composite-key (1,1) at distance ~0 must not be served; the
        // nearest live neighbor is (2,2).
        let mut rows: Vec<(i32, i32, f32)> = Vec::new();
        for b in &batches {
            let id1 = b
                .column_by_name("id1")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let id2 = b
                .column_by_name("id2")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let dist = b
                .column_by_name(DISTANCE_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.push((id1.value(i), id2.value(i), dist.value(i)));
            }
        }
        assert_eq!(rows.len(), 1, "expected one result, got {:?}", rows);
        assert_eq!(
            (rows[0].0, rows[0].1),
            (2, 2),
            "expected nearest live composite key (2,2), got {:?}",
            rows
        );
    }

    #[tokio::test]
    async fn test_vector_search_prefilter_excludes_composite_pk_newest_version() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use arrow_array::StringArray;
        use arrow_array::builder::Float32Builder;
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::TryStreamExt;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id1", DataType::Int32, false),
            Field::new("id2", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                false,
            ),
            Field::new("status", DataType::Utf8, false),
        ]));

        fn batch(schema: &ArrowSchema, rows: &[((i32, i32), [f32; 4], &str)]) -> RecordBatch {
            let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), 4);
            for (_, vector, _) in rows {
                for value in vector {
                    vb.values().append_value(*value);
                }
                vb.append(true);
            }
            let id1: Vec<i32> = rows.iter().map(|((id1, _), _, _)| *id1).collect();
            let id2: Vec<i32> = rows.iter().map(|((_, id2), _, _)| *id2).collect();
            let status: Vec<&str> = rows.iter().map(|(_, _, status)| *status).collect();
            RecordBatch::try_new(
                Arc::new(schema.clone()),
                vec![
                    Arc::new(Int32Array::from(id1)),
                    Arc::new(Int32Array::from(id2)),
                    Arc::new(vb.finish()),
                    Arc::new(StringArray::from(status)),
                ],
            )
            .unwrap()
        }

        let q = [0.1, 0.2, 0.3, 0.4];
        let near = [0.12, 0.22, 0.32, 0.42];
        let far = [9.0, 9.0, 9.0, 9.0];
        let batch = batch(
            &schema,
            &[
                ((1, 1), q, "active"),
                ((1, 1), far, "archived"),
                ((2, 2), near, "active"),
            ],
        );

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[
            ("id1".to_string(), FieldId::from(0)),
            ("id2".to_string(), FieldId::from(1)),
        ]);
        let (_, row_offset, batch_position) = batch_store.append(batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&batch, row_offset, Some(batch_position))
            .unwrap();
        let index_store = Arc::new(index_store);

        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id1".to_string(), "id2".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_filter(Some(col("status").eq(lit("active"))));

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 10, 1, None, false, 1.0)
            .await
            .unwrap();
        let stream = plan.execute(0, SessionContext::new().task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();

        let mut ids = Vec::new();
        for batch in &batches {
            let id1 = batch
                .column_by_name("id1")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let id2 = batch
                .column_by_name("id2")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                ids.push((id1.value(row), id2.value(row)));
            }
        }

        assert_eq!(
            ids,
            vec![(2, 2)],
            "composite PK (1,1)'s newest version is archived and must exclude \
             the older active version; got {ids:?}"
        );
    }

    #[tokio::test]
    async fn test_vector_search_same_l0_override_newest_wins() {
        // Ported from the #6844 spec. The DANGEROUS within-memtable direction:
        // a PK is re-inserted in the SAME active memtable with a *farther* vector,
        // while the stale earlier copy sits ON the query. Newest-wins must keep
        // the newer far copy and exclude the stale near one — unlike
        // `test_vector_search_dedup_within_active_memtable`, which keeps the newer
        // copy only because it is also the closer one (a weaker check).
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());

        let on_query = [0.1, 0.2, 0.3, 0.4]; // == query: the STALE copy of id=1
        let far = [9.0, 9.0, 9.0, 9.0]; // the FRESH (newer) copy of id=1
        let other = [1.0, 1.0, 1.0, 1.0]; // unrelated id=2, not on the query

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        // Batch 0 @ positions 0,1: stale id=1 on the query, plus id=2.
        let b0 = batch_rows(&schema, &[(1, on_query), (2, other)]);
        let (_, _, bp0) = batch_store.append(b0.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b0, 0, Some(bp0))
            .unwrap();
        // Batch 1 @ position 2: id=1 re-inserted with the newer far vector.
        let b1 = batch_rows(&schema, &[(1, far)]);
        let (_, _, bp1) = batch_store.append(b1.clone()).unwrap();
        index_store
            .insert_with_batch_position(&b1, 2, Some(bp1))
            .unwrap();
        let index_store = Arc::new(index_store);

        let shard_id = uuid::Uuid::new_v4();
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

        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        );

        let query = create_query_vector();
        let plan = planner
            .plan_search(&query, 5, 1, None, false, 1.0)
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let stream = plan.execute(0, ctx.task_ctx()).unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let rows = collect_id_dist(&batches);

        let id1: Vec<f32> = rows
            .iter()
            .filter(|&&(id, _)| id == 1)
            .map(|&(_, d)| d)
            .collect();
        assert_eq!(
            id1.len(),
            1,
            "newest-wins: id=1 must appear exactly once after a same-generation override, got {:?}",
            rows
        );
        assert!(
            id1[0] > 1.0,
            "newest-wins: surviving id=1 must be the newer far vector, not the stale near one — got distance {}",
            id1[0]
        );
        assert!(
            rows.iter().all(|&(_, d)| d.abs() >= 1e-3),
            "newest-wins: the stale on-query copy (distance ~0) must be excluded, got {:?}",
            rows
        );
    }

    /// A row that becomes visible in the active memtable while a search is
    /// being planned must not be returned alongside the older copy it replaces.
    #[tokio::test]
    async fn test_vector_search_write_during_planning_returns_key_once() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use crate::dataset::mem_wal::scanner::sstable_cache::RunOnOpen;
        use crate::index::DatasetIndexExt;
        use crate::index::vector::VectorIndexParams;
        use datafusion::prelude::SessionContext;
        use futures::TryStreamExt;
        use lance_index::IndexType;

        let schema = create_vector_schema();
        let temp_dir = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", temp_dir.path().to_str().unwrap());
        let shard_id = uuid::Uuid::new_v4();
        let q = [0.1, 0.2, 0.3, 0.4];
        let near = [0.12, 0.22, 0.32, 0.42];
        let far = [9.0, 9.0, 9.0, 9.0];

        // Gen 1 (SSTable) holds id=1 at the query; the active gen 2 holds only
        // id=2, far away.
        let gen1_uri = format!("{}/_mem_wal/{}/gen_1", base_uri, shard_id);
        let mut gen1 = create_dataset(&gen1_uri, vec![batch_rows(&schema, &[(1, q)])]).await;
        let ivf_flat = VectorIndexParams::ivf_flat(1, lance_linalg::distance::DistanceType::L2);
        gen1.create_index(&["vector"], IndexType::Vector, None, &ivf_flat, true)
            .await
            .unwrap();
        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, "gen_1".to_string());

        let batch_store = Arc::new(BatchStore::with_capacity(16));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        index_store.add_hnsw(
            "vector_hnsw".to_string(),
            1,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
            64,
            8,
        );
        let initial = batch_rows(&schema, &[(2, far)]);
        let (position, offset, _) = batch_store.append(initial.clone()).unwrap();
        index_store
            .insert_with_batch_position(&initial, offset, Some(position))
            .unwrap();
        let index_store = Arc::new(index_store);

        // The concurrent write: a new version of id=1, appended and indexed so
        // the active memtable's visible count grows mid-plan.
        let cache = Arc::new(RunOnOpen::new(1, {
            let batch_store = batch_store.clone();
            let index_store = index_store.clone();
            let update = batch_rows(&schema, &[(1, near)]);
            move || {
                let (position, offset, _) = batch_store.append(update.clone()).unwrap();
                index_store
                    .insert_with_batch_position(&update, offset, Some(position))
                    .unwrap();
            }
        }));
        let collector = LsmDataSourceCollector::without_base_table(base_uri, vec![snapshot])
            .with_in_memory_memtables(
                shard_id,
                InMemoryMemTables {
                    active: InMemoryMemTableRef {
                        batch_store: batch_store.clone(),
                        index_store: index_store.clone(),
                        schema: schema.clone(),
                        generation: 2,
                    },
                    frozen: vec![],
                },
            );
        let planner = LsmVectorSearchPlanner::new(
            collector,
            vec!["id".to_string()],
            schema,
            "vector".to_string(),
            lance_linalg::distance::DistanceType::L2,
        )
        .with_sstable_cache(cache.clone());

        let plan = planner
            .plan_search(&create_query_vector(), 3, 1, None, false, 1.0)
            .await
            .unwrap();
        assert!(cache.has_run(), "the write must land during planning");
        let batches: Vec<RecordBatch> = plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ids: Vec<i32> = collect_id_dist(&batches)
            .iter()
            .map(|(id, _)| *id)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2], "each key must be returned once");
    }

    #[tokio::test]
    async fn test_lsm_scanner_multivector_base_sstable_and_active_memtable() {
        use crate::dataset::mem_wal::index::IndexStore;
        use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
        use crate::dataset::mem_wal::scanner::LsmScanner;
        use crate::dataset::mem_wal::scanner::collector::{InMemoryMemTableRef, InMemoryMemTables};
        use crate::dataset::mem_wal::scanner::data_source::ShardSnapshot;
        use arrow_array::{ArrayRef, Float16Array, Float32Array, ListArray, UInt8Array};
        use arrow_buffer::OffsetBuffer;
        use futures::TryStreamExt;
        use half::f16;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_linalg::distance::DistanceType;

        let dir = tempfile::tempdir().unwrap();
        let base_uri = dir.path().join("base").to_string_lossy().to_string();
        let shard_id = uuid::Uuid::new_v4();
        let gen1_uri = format!("{base_uri}/_mem_wal/{shard_id}/gen_1");

        let mut id_meta = HashMap::new();
        id_meta.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta.clone()),
            Field::new(
                "vector",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        2,
                    ),
                    true,
                ))),
                true,
            ),
            Field::new("active", DataType::Boolean, true),
        ]));

        let make_mv_batch = |rows: &[(i32, &[[f32; 2]], bool)]| {
            let mut flat = Vec::new();
            let mut offsets = vec![0i32];
            for (_, tokens, _) in rows {
                for tok in *tokens {
                    flat.extend_from_slice(tok);
                }
                offsets.push((flat.len() / 2) as i32);
            }
            let fsl = Arc::new(
                FixedSizeListArray::try_new_from_values(Float32Array::from(flat), 2).unwrap(),
            );
            let list = ListArray::new(
                Arc::new(Field::new("item", fsl.data_type().clone(), true)),
                OffsetBuffer::new(offsets.into()),
                fsl,
                None,
            );
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
                    Arc::new(list) as ArrayRef,
                    Arc::new(BooleanArray::from_iter(rows.iter().map(|r| Some(r.2)))) as ArrayRef,
                ],
            )
            .unwrap()
        };

        // Base (gen 0): id=1 exact match [1,0],[0,1]; id=2 at [0,1] (cos d=1.0); id=3 inactive.
        let base_batch = make_mv_batch(&[
            (1, &[[1.0, 0.0], [0.0, 1.0]], true),
            (2, &[[0.0, 1.0], [0.0, 1.0]], true),
            (3, &[[1.0, 0.0], [0.0, 1.0]], false),
        ]);
        let base = Arc::new(create_dataset(&base_uri, vec![base_batch]).await);

        // SSTable (gen 1): id=4 has NaN + valid [1,0],[0,1] -> eligible MaxSim Cosine d=0.0;
        // id=5 at [-1,0].
        let gen1_batch = make_mv_batch(&[
            (4, &[[f32::NAN, 1.0], [1.0, 0.0], [0.0, 1.0]], true),
            (5, &[[-1.0, 0.0]], true),
        ]);
        let _ = create_dataset(&gen1_uri, vec![gen1_batch]).await;

        // ActiveMemTable (gen 2): overwrites id=1 to far [-1,0] (shadowing base's exact match!),
        // and adds id=6 with zero-norm + valid [0.6, 0.8] (Cosine to [1,0]=0.4, to [0,1]=0.2 -> sum 0.6).
        let batch_store = Arc::new(BatchStore::with_capacity(8));
        let mut index_store = IndexStore::new();
        index_store.enable_pk_index(&[("id".to_string(), FieldId::from(0))]);
        let mem_batch = make_mv_batch(&[
            (1, &[[-1.0, 0.0]], true),
            (6, &[[0.0, 0.0], [0.6, 0.8]], true),
        ]);
        let (pos, off, _) = batch_store.append(mem_batch.clone()).unwrap();
        index_store
            .insert_with_batch_position(&mem_batch, off, Some(pos))
            .unwrap();

        let index_store = Arc::new(index_store);
        let query = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0_f32, 0.0, 0.0, 1.0]),
            2,
        )
        .unwrap();

        // Exercise both bare `vector` and backtick-quoted `` `vector` `` so
        // `GenerationRead::stored_name` resolves minimally escaped paths and
        // SSTable id=4 ranks first for both spellings.
        for column in ["vector", "`vector`"] {
            let snapshot = ShardSnapshot::new(shard_id)
                .with_current_generation(2)
                .with_sstable(1, "gen_1".to_string());
            let scanner = LsmScanner::new(base.clone(), vec![snapshot], vec!["id".to_string()])
                .with_in_memory_memtables(
                    shard_id,
                    InMemoryMemTables {
                        active: InMemoryMemTableRef {
                            batch_store: batch_store.clone(),
                            index_store: index_store.clone(),
                            schema: schema.clone(),
                            generation: 2,
                        },
                        frozen: vec![],
                    },
                )
                .filter("active = true")
                .unwrap()
                .nearest(column, &query, 3)
                .unwrap()
                .distance_metric(DistanceType::Cosine);

            let plan = scanner.create_plan().await.unwrap();
            let batches: Vec<RecordBatch> = plan
                .execute(0, SessionContext::new().task_ctx())
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let scores = collect_id_dist(&batches);
            // Expected order across SSTable + ActiveMemTable + BaseTable:
            // id=4 (SSTable, NaN stripped -> 0.0), id=6 (ActiveMemTable, zero-norm stripped -> 0.6), id=2 (Base -> 1.0).
            // id=1's Base row was shadowed by ActiveMemTable's [-1,0] (d=3.0); id=3 filtered out.
            assert_eq!(scores.len(), 3, "column={column} scores={scores:?}");
            assert_eq!(scores[0].0, 4, "SSTable id=4 must rank first for {column}");
            assert!(scores[0].1.abs() < 1e-5);
            assert_eq!(scores[1].0, 6);
            assert!((scores[1].1 - 0.6).abs() < 1e-5);
            assert_eq!(scores[2].0, 2);
            assert!((scores[2].1 - 1.0).abs() < 1e-5);
        }

        // Projected search (`project(&["id"])`) with an empty ActiveMemTable must still
        // succeed and return valid BaseTable + SSTable results.
        let empty_mem_scanner = LsmScanner::new(
            base,
            vec![
                ShardSnapshot::new(shard_id)
                    .with_current_generation(2)
                    .with_sstable(1, "gen_1".to_string()),
            ],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store: Arc::new(BatchStore::with_capacity(4)),
                    index_store: Arc::new(IndexStore::new()),
                    schema,
                    generation: 2,
                },
                frozen: vec![],
            },
        )
        .project(&["id"])
        .unwrap()
        .filter("active = true")
        .unwrap()
        .nearest("vector", &query, 3)
        .unwrap()
        .distance_metric(DistanceType::Cosine);
        let empty_mem_plan = empty_mem_scanner.create_plan().await.unwrap();
        let empty_mem_batches: Vec<RecordBatch> = empty_mem_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let empty_mem_scores = collect_id_dist(&empty_mem_batches);
        // Base id=1 (0.0) and SSTable id=4 (0.0) tie at 0.0; Base id=2 follows at 1.0.
        assert_eq!(empty_mem_scores.len(), 3, "{empty_mem_scores:?}");
        let mut top2 = [empty_mem_scores[0].0, empty_mem_scores[1].0];
        top2.sort_unstable();
        assert_eq!(top2, [1, 4]);
        assert!(empty_mem_scores[0].1.abs() < 1e-5);
        assert!(empty_mem_scores[1].1.abs() < 1e-5);
        assert_eq!(empty_mem_scores[2].0, 2);
        assert!((empty_mem_scores[2].1 - 1.0).abs() < 1e-5);

        // Float16 multivector via LsmScanner with Float32 multi-token List query.
        let f16_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta.clone()),
            Field::new(
                "vector",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float16, true)),
                        2,
                    ),
                    true,
                ))),
                true,
            ),
        ]));
        let f16_fsl = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float16Array::from_iter_values(
                    [1.0_f32, 0.0, 0.0, 1.0, 2.0, 0.0]
                        .into_iter()
                        .map(f16::from_f32),
                ),
                2,
            )
            .unwrap(),
        );
        let f16_list = ListArray::new(
            Arc::new(Field::new("item", f16_fsl.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2, 3].into()),
            f16_fsl,
            None,
        );
        let f16_batch = RecordBatch::try_new(
            f16_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![11, 12])) as ArrayRef,
                Arc::new(f16_list) as ArrayRef,
            ],
        )
        .unwrap();
        let f16_store = Arc::new(BatchStore::with_capacity(4));
        let f16_indexes = IndexStore::new();
        let (f16_pos, f16_off, _) = f16_store.append(f16_batch.clone()).unwrap();
        f16_indexes
            .insert_with_batch_position(&f16_batch, f16_off, Some(f16_pos))
            .unwrap();
        let list_q = ListArray::from_iter_primitive::<arrow_array::types::Float32Type, _, _>([
            Some(vec![Some(1.0_f32), Some(0.0)]),
            Some(vec![Some(0.0_f32), Some(1.0)]),
        ]);
        let f16_base_uri = dir.path().join("f16_base").to_string_lossy().to_string();
        let f16_scanner = LsmScanner::without_base_table(
            f16_schema.clone(),
            f16_base_uri,
            vec![ShardSnapshot::new(shard_id).with_current_generation(1)],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store: f16_store,
                    index_store: Arc::new(f16_indexes),
                    schema: f16_schema,
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .nearest("vector", &list_q, 2)
        .unwrap()
        .distance_metric(DistanceType::L2);
        let f16_plan = f16_scanner.create_plan().await.unwrap();
        let f16_batches: Vec<RecordBatch> = f16_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let f16_scores = collect_id_dist(&f16_batches);
        assert_eq!(f16_scores[0].0, 11);
        assert!(f16_scores[0].1.abs() < 1e-3);

        // UInt8 multivector + Hamming via LsmScanner.
        let u8_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(id_meta),
            Field::new(
                "vector",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 2),
                    true,
                ))),
                true,
            ),
        ]));
        let u8_fsl = Arc::new(
            FixedSizeListArray::try_new_from_values(
                UInt8Array::from(vec![0xFFu8, 0x00, 0x00, 0x00]),
                2,
            )
            .unwrap(),
        );
        let u8_list = ListArray::new(
            Arc::new(Field::new("item", u8_fsl.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 1, 2].into()),
            u8_fsl,
            None,
        );
        let u8_batch = RecordBatch::try_new(
            u8_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![21, 22])) as ArrayRef,
                Arc::new(u8_list) as ArrayRef,
            ],
        )
        .unwrap();
        let u8_store = Arc::new(BatchStore::with_capacity(4));
        let u8_indexes = IndexStore::new();
        let (u8_pos, u8_off, _) = u8_store.append(u8_batch.clone()).unwrap();
        u8_indexes
            .insert_with_batch_position(&u8_batch, u8_off, Some(u8_pos))
            .unwrap();
        let u8_q = FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0xFFu8, 0x00]), 2)
            .unwrap();
        let u8_base_uri = dir.path().join("u8_base").to_string_lossy().to_string();
        let u8_scanner = LsmScanner::without_base_table(
            u8_schema.clone(),
            u8_base_uri,
            vec![ShardSnapshot::new(shard_id).with_current_generation(1)],
            vec!["id".to_string()],
        )
        .with_in_memory_memtables(
            shard_id,
            InMemoryMemTables {
                active: InMemoryMemTableRef {
                    batch_store: u8_store,
                    index_store: Arc::new(u8_indexes),
                    schema: u8_schema,
                    generation: 1,
                },
                frozen: vec![],
            },
        )
        .nearest("vector", &u8_q, 2)
        .unwrap()
        .distance_metric(DistanceType::Hamming);
        let u8_plan = u8_scanner.create_plan().await.unwrap();
        let u8_batches: Vec<RecordBatch> = u8_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(collect_id_dist(&u8_batches), vec![(21, 0.0), (22, 8.0)]);
    }

    #[tokio::test]
    async fn test_direct_planner_nested_vector_guard_f16_coercion_and_metric_check() {
        use arrow_array::{ArrayRef, Float16Array, Float32Array, StructArray, UInt8Array};
        use arrow_schema::Fields;
        use futures::TryStreamExt;
        use half::f16;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_linalg::distance::DistanceType;

        let inner_fields: Fields = vec![Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float16, true)), 2),
            true,
        )]
        .into();
        let payload_fields: Fields = vec![Field::new(
            "inner",
            DataType::Struct(inner_fields.clone()),
            true,
        )]
        .into();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("payload", DataType::Struct(payload_fields.clone()), true),
        ]));
        let f16_fsl = Arc::new(
            FixedSizeListArray::try_new_from_values(
                Float16Array::from_iter_values(
                    [1.0_f32, 0.0, 0.0, 1.0].into_iter().map(f16::from_f32),
                ),
                2,
            )
            .unwrap(),
        );
        let inner = Arc::new(StructArray::new(inner_fields, vec![f16_fsl], None));
        let payload = Arc::new(StructArray::new(payload_fields, vec![inner], None));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
                payload as ArrayRef,
            ],
        )
        .unwrap();
        let base = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(batch)], schema.clone()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );

        let planner = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(base.clone(), vec![]),
            vec!["id".to_string()],
            schema.clone(),
            "payload.inner.vec".to_string(),
            DistanceType::Cosine,
        );

        // 1. Nested single-vector column rejects multi-row FSL fail-closed.
        let two_row = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0_f32, 0.0, 0.0, 1.0]),
            2,
        )
        .unwrap();
        assert!(
            planner
                .plan_search(&two_row, 2, 1, None, false, 1.0)
                .await
                .is_err()
        );

        // 2. Nested Float16 column coerces Float32 query cleanly (including underflow -> empty).
        let valid_f32 =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0_f32, 0.0]), 2)
                .unwrap();
        let plan = planner
            .plan_search(&valid_f32, 2, 1, None, false, 1.0)
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let scores = collect_id_dist(&batches);
        assert_eq!(scores[0].0, 1);
        assert!(scores[0].1.abs() < 1e-3);

        let underflow_f32 =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1e-10_f32, 0.0]), 2)
                .unwrap();
        let empty_plan = planner
            .plan_search(&underflow_f32, 2, 1, None, false, 1.0)
            .await
            .unwrap();
        let empty_batches: Vec<RecordBatch> = empty_plan
            .execute(0, SessionContext::new().task_ctx())
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(collect_id_dist(&empty_batches).is_empty());

        // 3. Unresolved column rejects multi-row FSL fail-closed.
        let missing_planner = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::new(base, vec![]),
            vec!["id".to_string()],
            schema,
            "payload.missing.vec".to_string(),
            DistanceType::L2,
        );
        assert!(
            missing_planner
                .plan_search(&two_row, 2, 1, None, false, 1.0)
                .await
                .is_err()
        );

        // 4. UInt8 multivector + Cosine with zero-norm [0, 0] query fails closed before shortcuts.
        let u8_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::FixedSizeList(Arc::new(Field::new("item", DataType::UInt8, true)), 2),
                    true,
                ))),
                true,
            ),
        ]));
        let u8_planner = LsmVectorSearchPlanner::new(
            LsmDataSourceCollector::without_base_table("memory://empty".to_string(), vec![]),
            vec!["id".to_string()],
            u8_schema,
            "vector".to_string(),
            DistanceType::Cosine,
        );
        let zero_u8 =
            FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![0u8, 0]), 2).unwrap();
        assert!(
            u8_planner
                .plan_search(&zero_u8, 2, 1, None, false, 1.0)
                .await
                .is_err(),
            "UInt8 + Cosine must fail closed even on empty sources and zero-norm query"
        );

        // 5. Canonical path resolution preserves literal dotted top-level names
        //    and normalizes over-quoted names to minimally escaped GenerationRead keys.
        let dotted_schema = ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "a.b",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 2),
                true,
            ),
        ]);
        assert_eq!(
            resolve_field_with_canonical_path(&dotted_schema, "a.b")
                .map(|(_, path)| path)
                .as_deref(),
            Some("`a.b`")
        );
        assert_eq!(
            resolve_field_with_canonical_path(&dotted_schema, "`a.b`")
                .map(|(_, path)| path)
                .as_deref(),
            Some("`a.b`")
        );
        assert_eq!(
            resolve_field_with_canonical_path(&dotted_schema, "`vector`")
                .map(|(_, path)| path)
                .as_deref(),
            Some("vector")
        );
    }
}
