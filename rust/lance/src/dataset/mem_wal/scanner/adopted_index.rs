// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector search over adopted base fragments through their SSTables' indexes.
//!
//! Compaction by reference adopts an SSTable's data file as a base fragment
//! without rewriting it, and never adopts its vector index segment: an SSTable
//! holds a one-partition IVF model, not the base index's. Until index
//! maintenance appends the fragment to the base index, the base arm would
//! search it flat. The SSTable still holds an index over the same rows at the
//! same offsets, so the vector search uses that index, while the base snapshot
//! decides which rows are visible and what they hold:
//!
//! ```text
//! base fragment F ── data file through base "__mem_wal_*/{shard}/{folder}" ──► SSTable, fragment s
//!   mask (s space) = F's deletions ∪ overlay-stale rows,  or  rows of F the filter keeps − stale
//!   SSTable index search: fast_search, refine, prefilter = mask
//!     ─► _rowid (s, offset) → (F, offset) ─► take the projected columns from the base
//! ```
//!
//! Rows an overlay changed on the vector field, and the few rows a filter
//! leaves of a fragment too small to be worth an index search, are scored
//! exactly on their current values instead. Every other fragment stays with
//! the base arm. This only changes the LSM vector search; a plain
//! `Dataset::scan().nearest(..)` still searches such a fragment flat.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, SchemaRef, SortOptions};
use datafusion::common::ScalarValue;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{BinaryExpr, Column, IsNotNullExpr, Literal};
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
    execute_stream,
};
use datafusion::prelude::Expr;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::datatypes::OnMissing;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_index::vector::DIST_COL;
use lance_io::object_store::ObjectStoreParams;
use lance_linalg::distance::DistanceType;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::overlay::staleness::overlay_exclusion_offsets;
use lance_table::format::{DataFile, Fragment};
use lance_table::system_index::mem_wal::is_mem_wal_base;
use roaring::RoaringBitmap;

use super::projection::project_to_canonical;
use super::sstable_cache::{DatasetCache, SsTableWarmer, open_sstable};
use super::vector_search::{IndexCoverage, ProbeBounds, index_coverage, usable_vector_index};
use crate::dataset::Dataset;
use crate::dataset::fragment::FileFragment;
use crate::index::DatasetIndexExt;
use crate::io::exec::TakeExec;
use crate::io::exec::knn::{KNNVectorDistanceExec, scale_distance};
use crate::session::Session;

/// Most served fragments opened, or searched, at once.
pub(super) const ADOPTED_FRAGMENT_CONCURRENCY: usize = 16;

/// Served fragments read flat because their SSTable's files were gone.
const FLAT_FALLBACKS_METRIC: &str = "flat_fallbacks";

/// When an adopted fragment's rows are worth an index search rather than a
/// read: the search has a fixed cost, opening the SSTable's graph and codes,
/// that only pays off once enough rows are skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ServeRule {
    /// Rows searched per refined candidate the search returns.
    pub min_rows_per_candidate: u64,
    /// Vector elements the searched rows hold.
    pub min_elements: u64,
}

impl Default for ServeRule {
    /// Measured on S3 at 384 dimensions with 64 adopted fragments: with the
    /// SSTables' indexes cached, the search beat the read from about 5k rows a
    /// fragment (2^21 elements); opened cold, only from about 20k. A reader
    /// keeps the indexes cached after its first search, so the default follows
    /// the cached case.
    fn default() -> Self {
        Self {
            min_rows_per_candidate: 4,
            min_elements: 1 << 21,
        }
    }
}

impl ServeRule {
    fn serves(&self, rows: u64, dimension: u64, candidates: u64) -> bool {
        rows >= candidates.saturating_mul(self.min_rows_per_candidate)
            && rows.saturating_mul(dimension) >= self.min_elements
    }
}

/// What the base arm's vector search shares with the arms that take over its
/// adopted fragments.
pub(super) struct AdoptedSearch<'a> {
    pub base: &'a Arc<Dataset>,
    pub vector_column: &'a str,
    pub distance_type: DistanceType,
    /// The base index the base arm searches, and how much of the base it covers.
    pub base_index: Option<&'a str>,
    pub coverage: IndexCoverage,
    pub query: ArrayRef,
    pub fetch_k: usize,
    pub refine_factor: u32,
    pub ef: Option<usize>,
    pub probe_bounds: ProbeBounds,
    pub filter: Option<&'a Expr>,
    /// Bounds on the exact distance, the plan's divided by `scale`.
    pub distance_range: (Option<f32>, Option<f32>),
    /// Factor from the exact distance to the plan's scale.
    pub scale: f32,
    /// Columns each arm reads from the base: the projection and the primary key.
    pub columns: Vec<String>,
    /// What every arm emits: the base arm's canonical schema.
    pub output_schema: SchemaRef,
    pub session: Option<&'a Arc<Session>>,
    pub store_params: Option<&'a ObjectStoreParams>,
    pub sstable_cache: Option<&'a Arc<dyn DatasetCache>>,
    pub warmer: Option<&'a Arc<dyn SsTableWarmer>>,
    pub serve_rule: ServeRule,
}

/// The arms that take over adopted fragments from the base arm.
#[derive(Default)]
pub(super) struct AdoptedArms {
    /// Fragments the base arm must no longer read.
    pub excluded: RoaringBitmap,
    /// Plans emitting [`AdoptedSearch::output_schema`].
    pub plans: Vec<Arc<dyn ExecutionPlan>>,
}

/// An adopted fragment the base index does not cover.
struct Candidate {
    fragment: Fragment,
    /// The SSTable's root, from the fragment's generation base.
    root: String,
    data_file: String,
    /// Rows an overlay changed on the vector field since the SSTable indexed them.
    stale: RoaringBitmap,
}

/// Plan the arms that search the base's adopted, unindexed fragments.
pub(super) async fn plan_adopted_arms(search: &AdoptedSearch<'_>) -> Result<AdoptedArms> {
    let base = search.base;
    // Compaction by reference refuses stable row ids, so an adopted fragment's
    // `_rowid` is its address.
    if base.manifest().uses_stable_row_ids() || search.coverage == IndexCoverage::Full {
        return Ok(AdoptedArms::default());
    }
    let field_id = base.schema().field_id(search.vector_column)?;
    let Some(dimension) = vector_dimension(base, field_id) else {
        return Ok(AdoptedArms::default());
    };
    let covered = match (search.base_index, search.coverage) {
        (Some(name), IndexCoverage::Partial) => {
            let mut covered = RoaringBitmap::new();
            for segment in base.load_indices_by_name(name).await?.iter() {
                if let Some(bitmap) = &segment.fragment_bitmap {
                    covered |= bitmap;
                }
            }
            covered
        }
        _ => RoaringBitmap::new(),
    };
    let candidates = base
        .fragments()
        .iter()
        .filter(|fragment| !covered.contains(fragment.id as u32))
        .map(|fragment| adopted_candidate(base, fragment, field_id))
        .filter_map(Result::transpose)
        .collect::<Result<Vec<_>>>()?;
    if candidates.is_empty() {
        return Ok(AdoptedArms::default());
    }

    let allowed = match search.filter {
        Some(filter) => Some(rows_kept_by(base, &candidates, filter).await?),
        None => None,
    };
    let candidates_per_search = (search.fetch_k as u64).saturating_mul(search.refine_factor as u64);
    let mut arms = AdoptedArms::default();
    let mut exact = BTreeMap::new();
    let mut to_serve = Vec::new();
    for candidate in candidates {
        let id = candidate.fragment.id as u32;
        let kept = allowed
            .as_ref()
            .map(|allowed| allowed.get_fragment_bitmap(id).cloned().unwrap_or_default());
        let searched = match &kept {
            Some(kept) => kept
                .len()
                .saturating_sub(kept.intersection_len(&candidate.stale)),
            None => live_rows(&candidate.fragment).saturating_sub(candidate.stale.len()),
        };
        if search
            .serve_rule
            .serves(searched, dimension, candidates_per_search)
        {
            to_serve.push((candidate, kept));
        } else if let Some(kept) = kept {
            // The filter already read which rows it keeps: score just those.
            arms.excluded.insert(id);
            if !kept.is_empty() {
                exact.insert(id, kept);
            }
        }
    }

    let mut served = futures::stream::iter(to_serve)
        .map(|(candidate, kept)| async move {
            match served_arm(search, field_id, &candidate, kept).await {
                Ok(arm) => Ok(arm.map(|arm| (candidate, arm))),
                // A generation cleanup already removed: the base arm reads it flat.
                Err(error) if is_missing(&error) => Ok(None),
                Err(error) => Err(error),
            }
        })
        .buffer_unordered(ADOPTED_FRAGMENT_CONCURRENCY)
        .try_filter_map(|arm| futures::future::ready(Ok(arm)))
        .try_collect::<Vec<_>>()
        .await?;
    served.sort_by_key(|(candidate, _)| candidate.fragment.id);

    let mut primaries = Vec::with_capacity(served.len());
    let mut fallbacks = Vec::with_capacity(served.len());
    for (candidate, primary) in served {
        let id = candidate.fragment.id as u32;
        arms.excluded.insert(id);
        if !candidate.stale.is_empty() {
            let rows = match &allowed {
                Some(allowed) => allowed
                    .get_fragment_bitmap(id)
                    .map(|kept| kept & &candidate.stale)
                    .unwrap_or_default(),
                None => candidate.stale.clone(),
            };
            if !rows.is_empty() {
                exact.insert(id, rows);
            }
        }
        primaries.push(primary);
        fallbacks.push(FlatFragment::new(search, candidate));
    }
    if !primaries.is_empty() {
        arms.plans.push(Arc::new(AdoptedFragmentKnnExec::new(
            primaries,
            fallbacks,
            search.output_schema.clone(),
            ADOPTED_FRAGMENT_CONCURRENCY,
        )?));
    }
    if !exact.is_empty() {
        arms.plans.push(exact_rows_plan(search, exact).await?);
    }
    Ok(arms)
}

fn vector_dimension(base: &Dataset, field_id: i32) -> Option<u64> {
    match base.schema().field_by_id(field_id)?.data_type() {
        DataType::FixedSizeList(_, dimension) => Some(dimension as u64),
        _ => None,
    }
}

/// `fragment`, when it is an adopted SSTable fragment whose vector field
/// is still read from the adopted file.
fn adopted_candidate(
    base: &Dataset,
    fragment: &Fragment,
    field_id: i32,
) -> Result<Option<Candidate>> {
    let holding: Vec<&DataFile> = fragment
        .files
        .iter()
        .filter(|file| file.fields.contains(&field_id))
        .collect();
    let [file] = holding.as_slice() else {
        return Ok(None);
    };
    let Some(base_path) = file
        .base_id
        .and_then(|id| base.manifest().base_paths.get(&id))
        .filter(|base_path| is_mem_wal_base(base_path))
    else {
        return Ok(None);
    };
    let path = base_path.path.trim_end_matches('/');
    let root = if base_path.is_dataset_root {
        path
    } else {
        let Some(root) = path.strip_suffix("/data") else {
            return Ok(None);
        };
        root
    };
    let stale = overlay_exclusion_offsets(&fragment.overlays, &[field_id], 0, base.schema())?;
    Ok(Some(Candidate {
        fragment: fragment.clone(),
        root: root.to_string(),
        data_file: file.path.clone(),
        stale,
    }))
}

fn live_rows(fragment: &Fragment) -> u64 {
    let physical = fragment.physical_rows.unwrap_or(0) as u64;
    let deleted = fragment
        .deletion_file
        .as_ref()
        .and_then(|file| file.num_deleted_rows)
        .unwrap_or(0) as u64;
    physical.saturating_sub(deleted)
}

/// The rows of the candidates `filter` keeps, as the base reads them.
async fn rows_kept_by(
    base: &Arc<Dataset>,
    candidates: &[Candidate],
    filter: &Expr,
) -> Result<RowAddrTreeMap> {
    let mut scanner = base.scan();
    scanner.with_fragments(
        candidates
            .iter()
            .map(|candidate| candidate.fragment.clone())
            .collect(),
    );
    scanner.project::<&str>(&[])?;
    scanner.with_row_address();
    scanner.filter_expr(filter.clone());
    let mut kept = RowAddrTreeMap::new();
    let mut batches = scanner.try_into_stream().await?;
    while let Some(batch) = batches.try_next().await? {
        let addresses = batch
            .column_by_name(ROW_ADDR)
            .ok_or_else(|| Error::internal("filter scan returned no row addresses"))?;
        let addresses = addresses
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| Error::internal("row addresses are not UInt64"))?;
        kept.extend(addresses.values().iter().copied());
    }
    Ok(kept)
}

/// The search of `candidate` through its SSTable's index, or `None` when that
/// SSTable cannot serve it.
async fn served_arm(
    search: &AdoptedSearch<'_>,
    field_id: i32,
    candidate: &Candidate,
    kept: Option<RoaringBitmap>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let sstable = open_sstable(
        &candidate.root,
        search.session,
        search.store_params,
        search.sstable_cache,
        search.warmer,
    )
    .await?;
    let [stored] = sstable.manifest().fragments.as_slice() else {
        return Ok(None);
    };
    let [file] = stored.files.as_slice() else {
        return Ok(None);
    };
    if file.path != candidate.data_file || stored.physical_rows != candidate.fragment.physical_rows
    {
        return Ok(None);
    }
    let Ok(column) = sstable.schema().field_path(field_id) else {
        return Ok(None);
    };
    let Some(index) = usable_vector_index(&sstable, &column, search.distance_type).await? else {
        return Ok(None);
    };
    if index_coverage(&sstable, &index).await? != IndexCoverage::Full {
        return Ok(None);
    }

    let stored_id = stored.id as u32;
    let mask = match kept {
        Some(kept) => {
            let mut allowed = RowAddrTreeMap::new();
            allowed.insert_bitmap(stored_id, kept - &candidate.stale);
            RowAddrMask::from_allowed(allowed)
        }
        None => {
            let mut hidden = candidate.stale.clone();
            let fragment = FileFragment::new(search.base.clone(), candidate.fragment.clone());
            if let Some(deletions) = fragment.get_deletion_vector().await? {
                hidden |= RoaringBitmap::from(deletions.as_ref());
            }
            let mut blocked = RowAddrTreeMap::new();
            blocked.insert_bitmap(stored_id, hidden);
            RowAddrMask::from_block(blocked)
        }
    };

    let mut scanner = sstable.scan();
    scanner.project::<&str>(&[])?;
    scanner.with_row_id();
    scanner.nearest(&column, search.query.as_ref(), search.fetch_k)?;
    scanner.distance_metric(search.distance_type);
    scanner.fast_search();
    scanner.refine(search.refine_factor);
    scanner.with_row_id_prefilter(mask);
    scanner.distance_range(search.distance_range.0, search.distance_range.1);
    if let Some(minimum_nprobes) = search.probe_bounds.minimum_nprobes {
        scanner.minimum_nprobes(minimum_nprobes);
    }
    if let Some(maximum_nprobes) = search.probe_bounds.maximum_nprobes {
        scanner.maximum_nprobes(maximum_nprobes);
    }
    if let Some(ef) = search.ef {
        scanner.ef(ef);
    }
    let plan = Box::pin(scanner.create_plan()).await?;
    let plan = base_row_ids(plan, candidate.fragment.id as u32)?;
    let projection = search
        .base
        .empty_projection()
        .union_columns(&search.columns, OnMissing::Ignore)?;
    let plan = match TakeExec::try_new(search.base.clone(), plan.clone(), projection)? {
        Some(take) => Arc::new(take) as Arc<dyn ExecutionPlan>,
        None => plan,
    };
    let plan = scale_distance(plan, search.scale)?;
    Ok(Some(project_to_canonical(plan, &search.output_schema)?))
}

/// Keep `_distance`, and move each `_rowid` from the SSTable's fragment to
/// base fragment `fragment_id`: the adopted file keeps every row's offset.
fn base_row_ids(plan: Arc<dyn ExecutionPlan>, fragment_id: u32) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = plan.schema();
    let column = |name: &str| -> Result<Arc<dyn PhysicalExpr>> {
        let (index, _) = schema
            .column_with_name(name)
            .ok_or_else(|| Error::internal(format!("SSTable search returned no {name}")))?;
        Ok(Arc::new(Column::new(name, index)))
    };
    let offset = BinaryExpr::new(
        column(ROW_ID)?,
        Operator::BitwiseAnd,
        Arc::new(Literal::new(ScalarValue::UInt64(Some(u32::MAX as u64)))),
    );
    let first_row = u64::from(RowAddress::new_from_parts(fragment_id, 0));
    let address = BinaryExpr::new(
        Arc::new(offset),
        Operator::BitwiseOr,
        Arc::new(Literal::new(ScalarValue::UInt64(Some(first_row)))),
    );
    let exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = vec![
        (Arc::new(address), ROW_ID.to_string()),
        (column(DIST_COL)?, DIST_COL.to_string()),
    ];
    Ok(Arc::new(ProjectionExec::try_new(exprs, plan)?))
}

/// Exact distances of the rows `rows` lists per base fragment, on their
/// current values.
async fn exact_rows_plan(
    search: &AdoptedSearch<'_>,
    rows: BTreeMap<u32, RoaringBitmap>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let base = search.base;
    let fragments = base
        .fragments()
        .iter()
        .filter(|fragment| rows.contains_key(&(fragment.id as u32)))
        .cloned()
        .collect();
    let mut selection = RowAddrTreeMap::new();
    for (fragment, offsets) in rows {
        selection.insert_bitmap(fragment, offsets);
    }
    let mut columns = search.columns.clone();
    if !columns.iter().any(|column| column == search.vector_column) {
        columns.push(search.vector_column.to_string());
    }
    let mut scanner = base.scan();
    scanner.project_with_schema(&base.schema().project(&columns)?)?;
    scanner.with_fragments(fragments);
    scanner.with_row_id();
    scanner.with_physical_row_addr_prefilter(selection);
    if let Some(filter) = search.filter {
        scanner.filter_expr(filter.clone());
    }
    let scan = Box::pin(scanner.create_plan()).await?;
    let distances: Arc<dyn ExecutionPlan> = Arc::new(KNNVectorDistanceExec::try_new(
        scan,
        search.vector_column,
        search.query.clone(),
        search.distance_type,
    )?);
    let schema = distances.schema();
    let distance = |schema: &SchemaRef| -> Result<Arc<dyn PhysicalExpr>> {
        let (index, _) = schema
            .column_with_name(DIST_COL)
            .ok_or_else(|| Error::internal("distance column missing"))?;
        Ok(Arc::new(Column::new(DIST_COL, index)))
    };
    let mut predicate: Arc<dyn PhysicalExpr> = Arc::new(IsNotNullExpr::new(distance(&schema)?));
    let bounds = [
        (search.distance_range.0, Operator::GtEq),
        (search.distance_range.1, Operator::Lt),
    ];
    for (bound, op) in bounds {
        if let Some(bound) = bound {
            let compare = BinaryExpr::new(
                distance(&schema)?,
                op,
                Arc::new(Literal::new(ScalarValue::Float32(Some(bound)))),
            );
            predicate = Arc::new(BinaryExpr::new(predicate, Operator::And, Arc::new(compare)));
        }
    }
    let filtered: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(predicate, distances)?);
    let schema = filtered.schema();
    let (row_id, _) = schema
        .column_with_name(ROW_ID)
        .ok_or_else(|| Error::internal("exact read returned no _rowid"))?;
    let options = SortOptions {
        descending: false,
        nulls_first: false,
    };
    let ordering = LexOrdering::new([
        PhysicalSortExpr {
            expr: distance(&schema)?,
            options,
        },
        PhysicalSortExpr {
            expr: Arc::new(Column::new(ROW_ID, row_id)),
            options,
        },
    ])
    .ok_or_else(|| Error::internal("empty ordering"))?;
    let sorted: Arc<dyn ExecutionPlan> =
        Arc::new(SortExec::new(ordering, filtered).with_fetch(Some(search.fetch_k)));
    let plan = scale_distance(sorted, search.scale)?;
    project_to_canonical(plan, &search.output_schema)
}

/// The flat search of one served fragment, planned only when its SSTable turns
/// out to be gone after planning.
#[derive(Clone)]
struct FlatFragment {
    base: Arc<Dataset>,
    fragment: Fragment,
    /// Rows the exact-rows arm scores instead.
    stale: RoaringBitmap,
    vector_column: String,
    query: ArrayRef,
    fetch_k: usize,
    distance_type: DistanceType,
    filter: Option<Expr>,
    distance_range: (Option<f32>, Option<f32>),
    scale: f32,
    columns: Vec<String>,
    output_schema: SchemaRef,
}

impl FlatFragment {
    fn new(search: &AdoptedSearch<'_>, candidate: Candidate) -> Self {
        Self {
            base: search.base.clone(),
            fragment: candidate.fragment,
            stale: candidate.stale,
            vector_column: search.vector_column.to_string(),
            query: search.query.clone(),
            fetch_k: search.fetch_k,
            distance_type: search.distance_type,
            filter: search.filter.cloned(),
            distance_range: search.distance_range,
            scale: search.scale,
            columns: search.columns.clone(),
            output_schema: search.output_schema.clone(),
        }
    }

    async fn plan(self) -> Result<Arc<dyn ExecutionPlan>> {
        let mut scanner = self.base.scan();
        scanner.with_fragments(vec![self.fragment.clone()]);
        scanner.project_with_schema(&self.base.schema().project(&self.columns)?)?;
        if let Some(filter) = &self.filter {
            scanner.filter_expr(filter.clone());
            scanner.prefilter(true);
        }
        if !self.stale.is_empty() {
            let mut stale = RowAddrTreeMap::new();
            stale.insert_bitmap(self.fragment.id as u32, self.stale.clone());
            scanner.with_row_id_prefilter(RowAddrMask::from_block(stale));
        }
        scanner.with_row_id();
        scanner.nearest(&self.vector_column, self.query.as_ref(), self.fetch_k)?;
        scanner.distance_metric(self.distance_type);
        scanner.distance_range(self.distance_range.0, self.distance_range.1);
        scanner.use_index(false);
        let plan = scale_distance(Box::pin(scanner.create_plan()).await?, self.scale)?;
        project_to_canonical(plan, &self.output_schema)
    }
}

/// Runs the index searches of the served fragments, at most `concurrency` at
/// once, and emits every candidate they return.
///
/// A search that fails because a file is missing, before returning anything,
/// is replaced by the flat search of its fragment: a reader on an old snapshot
/// can find a generation's index already removed. Any other error, or one
/// after the search returned rows, fails the plan, and a failed search is never
/// polled again.
pub(super) struct AdoptedFragmentKnnExec {
    primaries: Vec<Arc<dyn ExecutionPlan>>,
    fallbacks: Vec<FlatFragment>,
    schema: SchemaRef,
    concurrency: usize,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl AdoptedFragmentKnnExec {
    fn new(
        primaries: Vec<Arc<dyn ExecutionPlan>>,
        fallbacks: Vec<FlatFragment>,
        schema: SchemaRef,
        concurrency: usize,
    ) -> Result<Self> {
        if primaries.len() != fallbacks.len() {
            return Err(Error::internal(format!(
                "{} adopted fragment searches with {} fallbacks",
                primaries.len(),
                fallbacks.len()
            )));
        }
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            primaries,
            fallbacks,
            schema,
            concurrency: concurrency.max(1),
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// The base fragments the searches serve.
    pub(super) fn fragment_ids(&self) -> Vec<u64> {
        self.fallbacks
            .iter()
            .map(|fallback| fallback.fragment.id)
            .collect()
    }
}

impl fmt::Debug for AdoptedFragmentKnnExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdoptedFragmentKnnExec")
            .field("fragments", &self.fragment_ids())
            .field("concurrency", &self.concurrency)
            .finish()
    }
}

impl DisplayAs for AdoptedFragmentKnnExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "AdoptedFragmentKnn: fragments={:?}, concurrency={}",
            self.fragment_ids(),
            self.concurrency
        )
    }
}

/// Whether `error` means a file of the SSTable is gone.
fn is_missing(error: &Error) -> bool {
    error.is_not_found() || matches!(error, Error::DatasetNotFound { .. })
}

/// Collect `primary`'s output, or `fallback`'s when `primary` finds a file
/// missing before it returns anything.
async fn search_or_fall_back(
    primary: DFResult<SendableRecordBatchStream>,
    fallback: impl FnOnce() -> BoxFuture<'static, DFResult<SendableRecordBatchStream>>,
) -> DFResult<Vec<RecordBatch>> {
    let failure = match primary {
        Ok(mut stream) => {
            let mut batches = Vec::new();
            loop {
                match stream.next().await {
                    Some(Ok(batch)) => batches.push(batch),
                    Some(Err(error)) => break (error, batches.is_empty()),
                    None => return Ok(batches),
                }
            }
        }
        Err(error) => (error, true),
    };
    let (error, nothing_returned) = failure;
    let error = Error::from(error);
    if !(nothing_returned && is_missing(&error)) {
        return Err(error.into());
    }
    fallback().await?.try_collect().await
}

impl ExecutionPlan for AdoptedFragmentKnnExec {
    fn name(&self) -> &str {
        "AdoptedFragmentKnnExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.primaries.iter().collect()
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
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
        Ok(Arc::new(Self::new(
            children,
            self.fallbacks.clone(),
            self.schema.clone(),
            self.concurrency,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "AdoptedFragmentKnnExec has one partition, asked for {partition}"
            )));
        }
        let fallbacks = MetricBuilder::new(&self.metrics).counter(FLAT_FALLBACKS_METRIC, partition);
        let searches = self
            .primaries
            .iter()
            .cloned()
            .zip(self.fallbacks.iter().cloned())
            .collect::<Vec<_>>();
        let batches = futures::stream::iter(searches)
            .map(move |(primary, fallback)| {
                let context = context.clone();
                let primary = execute_stream(primary, context.clone());
                let fallbacks = fallbacks.clone();
                let fallback = move || {
                    fallbacks.add(1);
                    async move {
                        let plan = fallback.plan().await?;
                        execute_stream(plan, context)
                    }
                    .boxed()
                };
                SpawnedTask::spawn(search_or_fall_back(primary, fallback))
                    .join_unwind()
                    .map(|joined| match joined {
                        Ok(batches) => batches,
                        Err(error) => Err(DataFusionError::External(Box::new(error))),
                    })
            })
            .buffer_unordered(self.concurrency)
            .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
            .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            batches,
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{FixedSizeListArray, Float32Array, Int32Array, RecordBatchIterator};
    use arrow_schema::{Field, Schema as ArrowSchema};
    use datafusion::common::tree_node::TreeNode;
    use datafusion::physical_plan::displayable;
    use datafusion::prelude::SessionContext;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::IndexType;
    use lance_index::mem_wal::SsTable;
    use lance_index::optimize::OptimizeOptions;
    use rstest::rstest;
    use uuid::Uuid;

    use super::*;
    use crate::dataset::mem_wal::scanner::{
        LsmDataSourceCollector, LsmVectorSearchPlanner, parse_filter_expr,
    };
    use crate::dataset::mem_wal::{
        CompactByReferenceOutcome, CompactSsTablesByReference, DatasetMemWalExt, ShardWriterConfig,
    };
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::Operation;
    use crate::dataset::{NewColumnTransform, WriteDestination};
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::VectorIndexParams;
    use crate::io::exec::LanceScanExec;
    use crate::io::exec::filtered_read::FilteredReadExec;

    const DIM: i32 = 8;
    const SERVE_ALL: ServeRule = ServeRule {
        min_rows_per_candidate: 0,
        min_elements: 0,
    };

    fn schema() -> Arc<ArrowSchema> {
        let id = Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        )]));
        Arc::new(ArrowSchema::new(vec![
            id,
            Field::new("cat", DataType::Int32, true),
            Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
                true,
            ),
        ]))
    }

    fn vector_of(id: i32, round: i32) -> Vec<f32> {
        (0..DIM)
            .map(|d| ((id * 37 + d * 11 + round * 101) % 211) as f32 / 211.0 + id as f32 * 1e-5)
            .collect()
    }

    #[derive(Clone, Debug)]
    struct Row {
        cat: i32,
        vector: Option<Vec<f32>>,
    }

    fn row(id: i32, round: i32) -> (i32, Row) {
        let vector = Some(vector_of(id, round));
        (
            id,
            Row {
                cat: id % 10,
                vector,
            },
        )
    }

    fn batch(rows: &[(i32, Row)]) -> RecordBatch {
        let mut vectors = FixedSizeListBuilder::new(Float32Builder::new(), DIM)
            .with_field(Arc::new(Field::new("item", DataType::Float32, true)));
        for (_, row) in rows {
            match &row.vector {
                Some(vector) => vectors.values().append_slice(vector),
                None => vectors.values().append_slice(&[0.0; DIM as usize]),
            }
            vectors.append(row.vector.is_some());
        }
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|(id, _)| *id))),
                Arc::new(Int32Array::from_iter_values(
                    rows.iter().map(|(_, r)| r.cat),
                )),
                Arc::new(vectors.finish()),
            ],
        )
        .unwrap()
    }

    struct Searched {
        plan: Arc<dyn ExecutionPlan>,
        rows: Vec<(i32, f32)>,
    }

    impl Searched {
        /// Base fragments the plan searches through their SSTables' indexes.
        fn served(&self) -> Vec<u64> {
            let mut served = Vec::new();
            self.plan
                .apply(|node| {
                    if let Some(exec) = node.downcast_ref::<AdoptedFragmentKnnExec>() {
                        served.extend(exec.fragment_ids());
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
                .unwrap();
            served.sort_unstable();
            served
        }

        /// Base fragments the plan reads rows of, other than by taking
        /// candidates or through an SSTable.
        fn read(&self) -> Vec<u64> {
            let mut read = BTreeSet::new();
            self.plan
                .apply(|node| {
                    if node.downcast_ref::<AdoptedFragmentKnnExec>().is_some() {
                        return Ok(TreeNodeRecursion::Jump);
                    }
                    if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
                        read.extend(scan.fragments().iter().map(|fragment| fragment.id));
                    }
                    if let Some(scan) = node.downcast_ref::<FilteredReadExec>()
                        && scan.row_stream_input().is_none()
                    {
                        match &scan.options().fragments {
                            Some(fragments) => read.extend(fragments.iter().map(|f| f.id)),
                            None => read.extend(scan.dataset().fragments().iter().map(|f| f.id)),
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
                .unwrap();
            read.into_iter().collect()
        }

        /// Served fragments the last execution read flat.
        fn fallbacks(plan: &Arc<dyn ExecutionPlan>) -> usize {
            let mut fallbacks = 0;
            plan.apply(|node| {
                if node.downcast_ref::<AdoptedFragmentKnnExec>().is_some() {
                    fallbacks += node
                        .metrics()
                        .and_then(|metrics| metrics.sum_by_name(FLAT_FALLBACKS_METRIC))
                        .map_or(0, |count| count.as_usize());
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
            fallbacks
        }

        fn text(&self) -> String {
            displayable(self.plan.as_ref()).indent(true).to_string()
        }

        async fn execute(plan: &Arc<dyn ExecutionPlan>) -> Vec<(i32, f32)> {
            let batches: Vec<RecordBatch> = plan
                .execute(0, SessionContext::new().task_ctx())
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            batches
                .iter()
                .flat_map(|batch| {
                    let ids = batch["id"].as_primitive::<Int32Type>().clone();
                    let distances = batch[DIST_COL].as_primitive::<Float32Type>().clone();
                    (0..batch.num_rows()).map(move |i| (ids.value(i), distances.value(i)))
                })
                .collect()
        }
    }

    /// A base table with an IVF index `vec_idx` over its one fragment, and a
    /// MemWAL shard whose generations are adopted by reference.
    struct Fixture {
        _dir: tempfile::TempDir,
        uri: String,
        dir_id: String,
        shard_id: Uuid,
        metric: DistanceType,
        live: BTreeMap<i32, Row>,
    }

    impl Fixture {
        /// `maintained`: every generation carries its own index on `vec`.
        async fn new(base_rows: i32, metric: DistanceType, maintained: bool) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let uri = format!("{}/base", dir.path().to_str().unwrap());
            let rows: Vec<_> = (0..base_rows).map(|id| row(id, 0)).collect();
            let mut base = Dataset::write(
                RecordBatchIterator::new([Ok(batch(&rows))], schema()),
                &uri,
                None,
            )
            .await
            .unwrap();
            base.create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_idx".into()),
                &VectorIndexParams::ivf_flat(1, metric),
                true,
            )
            .await
            .unwrap();
            let maintained: &[&str] = if maintained { &["vec_idx"] } else { &[] };
            base.initialize_mem_wal()
                .maintained_indexes(maintained.iter().copied())
                .execute()
                .await
                .unwrap();
            let dir_id = base.mem_wal_index_details().await.unwrap().unwrap().dir_id;
            Self {
                _dir: dir,
                uri,
                dir_id,
                shard_id: Uuid::new_v4(),
                metric,
                live: rows.into_iter().collect(),
            }
        }

        async fn base(&self) -> Arc<Dataset> {
            Arc::new(Dataset::open(&self.uri).await.unwrap())
        }

        /// Write `puts`, then delete `deletes`, as the shard's next generation.
        async fn flush(&mut self, puts: Vec<(i32, Row)>, deletes: &[i32]) -> SsTable {
            let base = self.base().await;
            let config = ShardWriterConfig::new(self.shard_id)
                .with_max_wal_flush_interval(Duration::from_millis(5));
            let writer = base.mem_wal_writer(self.shard_id, config).await.unwrap();
            if !puts.is_empty() {
                writer.put(vec![batch(&puts)]).await.unwrap();
            }
            if !deletes.is_empty() {
                let keys = Arc::new(ArrowSchema::new(vec![schema().field(0).clone()]));
                let keys =
                    RecordBatch::try_new(keys, vec![Arc::new(Int32Array::from(deletes.to_vec()))])
                        .unwrap();
                writer.delete(vec![keys]).await.unwrap();
            }
            let fence = writer.force_freeze_active().await.unwrap();
            let generation = fence.frozen_generation().unwrap();
            fence.wait().await.unwrap();
            let manifest = writer.manifest().await.unwrap().unwrap();
            writer.close().await.unwrap();
            for (id, row) in puts {
                self.live.insert(id, row);
            }
            for id in deletes {
                self.live.remove(id);
            }
            manifest
                .sstables
                .iter()
                .find(|sstable| sstable.generation == generation)
                .unwrap()
                .clone()
        }

        async fn compact(&self, sstables: Vec<SsTable>) {
            let outcome = CompactSsTablesByReference::new(
                self.base().await,
                &self.dir_id,
                self.shard_id,
                sstables,
            )
            .execute()
            .await
            .unwrap();
            assert!(
                matches!(outcome, CompactByReferenceOutcome::Committed(_)),
                "{outcome:?}"
            );
        }

        /// Base fragments adopted from an SSTable, with the SSTable's root.
        async fn adopted(&self) -> Vec<(u64, String)> {
            let base = self.base().await;
            base.fragments()
                .iter()
                .filter_map(|fragment| {
                    let base_path = fragment
                        .files
                        .iter()
                        .find_map(|file| base.manifest().base_paths.get(&file.base_id?))?;
                    let path = base_path.path.trim_end_matches('/');
                    let root = match base_path.is_dataset_root {
                        true => path,
                        false => path.strip_suffix("/data")?,
                    };
                    Some((fragment.id, root.trim_start_matches("file://").to_string()))
                })
                .collect()
        }

        async fn plan(
            &self,
            query: &[f32],
            k: usize,
            filter: Option<&str>,
            configure: impl FnOnce(LsmVectorSearchPlanner) -> LsmVectorSearchPlanner,
        ) -> Arc<dyn ExecutionPlan> {
            let base = self.base().await;
            let schema = Arc::new(ArrowSchema::from(base.schema()));
            let snapshots = base.mem_wal_shard_snapshots().await.unwrap();
            let collector = LsmDataSourceCollector::new(base.clone(), snapshots)
                .with_mem_wal_dir_id(self.dir_id.clone());
            let filter = filter.map(|filter| parse_filter_expr(&schema, filter).unwrap());
            let planner = LsmVectorSearchPlanner::new(
                collector,
                vec!["id".to_string()],
                schema,
                "vec".to_string(),
                self.metric,
            )
            .with_dataset(base)
            .with_filter(filter)
            .with_ef(Some(1_000))
            .with_refine_factor(Some(4))
            .with_adopted_serve_rule(SERVE_ALL);
            let query =
                FixedSizeListArray::try_new_from_values(Float32Array::from(query.to_vec()), DIM)
                    .unwrap();
            configure(planner)
                .plan_search(&query, k, 1, Some(&["id".to_string()]), false, 1.0)
                .await
                .unwrap()
        }

        async fn search(
            &self,
            query: &[f32],
            k: usize,
            filter: Option<&str>,
            configure: impl FnOnce(LsmVectorSearchPlanner) -> LsmVectorSearchPlanner,
        ) -> Searched {
            let plan = self.plan(query, k, filter, configure).await;
            let rows = Searched::execute(&plan).await;
            Searched { plan, rows }
        }

        /// The `k` live rows nearest `query` that `keep` accepts.
        fn nearest(
            &self,
            query: &[f32],
            k: usize,
            keep: impl Fn(i32, &Row) -> bool,
        ) -> Vec<(i32, f32)> {
            let distance = self.metric.try_func::<f32>().unwrap();
            let mut rows: Vec<_> = self
                .live
                .iter()
                .filter(|(id, row)| keep(**id, row))
                .filter_map(|(id, row)| Some((*id, distance(query, row.vector.as_ref()?))))
                .collect();
            rows.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            rows.truncate(k);
            rows
        }
    }

    fn assert_rows(searched: &Searched, expected: &[(i32, f32)]) {
        let ids = |rows: &[(i32, f32)]| rows.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        assert_eq!(
            ids(&searched.rows),
            ids(expected),
            "{:?} vs {expected:?}\n{}",
            searched.rows,
            searched.text()
        );
        for ((_, actual), (_, expected)) in searched.rows.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "{:?} vs {expected:?}",
                searched.rows
            );
        }
    }

    /// Two rounds adopted by reference: new rows, null vectors, upserts of base
    /// and of adopted rows, and deletes of both.
    async fn two_rounds(metric: DistanceType) -> Fixture {
        let mut fixture = Fixture::new(200, metric, true).await;
        let mut puts: Vec<_> = (1000..1300).map(|id| row(id, 1)).collect();
        puts.extend((0..20).map(|id| row(id, 1)));
        puts.extend((1300..1310).map(|id| {
            (
                id,
                Row {
                    cat: 0,
                    vector: None,
                },
            )
        }));
        let gen1 = fixture.flush(puts, &(20..30).collect::<Vec<_>>()).await;
        fixture.compact(vec![gen1]).await;
        let puts = (1000..1050).map(|id| row(id, 2)).collect();
        let gen2 = fixture.flush(puts, &(1050..1060).collect::<Vec<_>>()).await;
        fixture.compact(vec![gen2]).await;
        fixture
    }

    #[rstest]
    #[case::l2(DistanceType::L2)]
    #[case::cosine(DistanceType::Cosine)]
    #[tokio::test]
    async fn adopted_fragments_are_searched_through_their_sstables(#[case] metric: DistanceType) {
        let fixture = two_rounds(metric).await;
        let adopted: Vec<u64> = fixture
            .adopted()
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(adopted.len(), 2);
        for query in [vector_of(1010, 2), vector_of(1100, 1), vector_of(5, 1)] {
            let searched = fixture.search(&query, 10, None, |planner| planner).await;
            assert_eq!(searched.served(), adopted, "{}", searched.text());
            // The base index answers for fragment 0, and no fragment is read flat.
            assert!(searched.read().is_empty(), "{}", searched.text());
            assert_rows(&searched, &fixture.nearest(&query, 10, |_, _| true));
        }
    }

    /// A newer generation's rows block their older versions in the adopted
    /// fragments, which the index searches over-fetch for.
    #[tokio::test]
    async fn newer_generations_block_rows_of_served_fragments() {
        let mut fixture = two_rounds(DistanceType::L2).await;
        let query = vector_of(1020, 2);
        let puts = (1015..1030).map(|id| row(id, 3)).collect();
        fixture.flush(puts, &[1030, 1031]).await;
        let searched = fixture.search(&query, 10, None, |planner| planner).await;
        assert_eq!(searched.served().len(), 2, "{}", searched.text());
        assert_rows(&searched, &fixture.nearest(&query, 10, |_, _| true));
    }

    #[rstest]
    // Half of each adopted fragment: both are searched with an allow mask.
    #[case::both_searched("cat < 5", 2)]
    // A tenth: the older fragment is searched, the 5 rows of the newer scored.
    #[case::searched_and_scored("cat = 3", 1)]
    // Too few rows of either fragment to search: they are scored.
    #[case::few_rows_scored("id >= 1100 AND id < 1110", 0)]
    // A column added after adoption is null on the adopted rows.
    #[case::column_added_after_adoption("extra IS NULL AND cat = 3", 1)]
    #[tokio::test]
    async fn filters_are_evaluated_on_the_base(#[case] filter: &str, #[case] served: usize) {
        let fixture = two_rounds(DistanceType::L2).await;
        let mut base = (*fixture.base().await).clone();
        let extra = ArrowSchema::new(vec![Field::new("extra", DataType::Int32, true)]);
        base.add_columns(NewColumnTransform::AllNulls(Arc::new(extra)), None, None)
            .await
            .unwrap();
        let keep = |id: i32, row: &Row| match filter {
            "cat < 5" => row.cat < 5,
            "id >= 1100 AND id < 1110" => (1100..1110).contains(&id),
            _ => row.cat == 3,
        };
        // At least 12 rows of a fragment are searched through its index.
        let rule = ServeRule {
            min_rows_per_candidate: 0,
            min_elements: 12 * DIM as u64,
        };
        for query in [vector_of(1103, 1), vector_of(1013, 2)] {
            let searched = fixture
                .search(&query, 5, Some(filter), |planner| {
                    planner.with_adopted_serve_rule(rule)
                })
                .await;
            assert_eq!(searched.served().len(), served, "{}", searched.text());
            assert_rows(&searched, &fixture.nearest(&query, 5, keep));
        }
    }

    /// Row `offset` of `fragment` takes `vector` and category `cat`.
    async fn overlay(fixture: &Fixture, fragment: u64, rows: &[(u32, i32, Vec<f32>)]) {
        let base = fixture.base().await;
        let mut writer = base
            .get_fragment(fragment as usize)
            .unwrap()
            .write_overlay(&base.schema().project(&["cat", "vec"]).unwrap())
            .await
            .unwrap();
        let addresses: Vec<u64> = rows
            .iter()
            .map(|(offset, _, _)| u64::from(RowAddress::new_from_parts(fragment as u32, *offset)))
            .collect();
        let values: Vec<_> = rows
            .iter()
            .map(|(_, cat, vector)| {
                let vector = Some(vector.clone());
                (0, Row { cat: *cat, vector })
            })
            .collect();
        let values = batch(&values);
        let overlay = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new(ROW_ADDR, DataType::UInt64, false),
                values.schema().field(1).clone(),
                values.schema().field(2).clone(),
            ])),
            vec![
                Arc::new(arrow_array::UInt64Array::from(addresses)),
                values.column(1).clone(),
                values.column(2).clone(),
            ],
        )
        .unwrap();
        writer.write_batch(&overlay).await.unwrap();
        let group = writer.finish().await.unwrap().unwrap();
        Dataset::commit(
            WriteDestination::Dataset(base.clone()),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(base.version().version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();
    }

    /// Rows an overlay changed are scored on their current values; the
    /// SSTable's index still holds the old ones.
    #[rstest]
    #[case::unfiltered(None)]
    #[case::filtered(Some("cat = 7"))]
    #[tokio::test]
    async fn overlaid_rows_are_scored_on_current_values(#[case] filter: Option<&str>) {
        let mut fixture = Fixture::new(200, DistanceType::L2, true).await;
        let gen1 = fixture
            .flush((1000..1300).map(|id| row(id, 1)).collect(), &[])
            .await;
        fixture.compact(vec![gen1]).await;
        let (fragment, _) = fixture.adopted().await[0].clone();
        let query = vector_of(1150, 1);
        // Row 1000 moves onto the query, row 1150 away from it, and row 1151
        // only changes category.
        let far = vec![10.0; DIM as usize];
        let changes = [
            (0, 7, query.clone()),
            (150, 7, far.clone()),
            (151, 7, vector_of(1151, 1)),
        ];
        overlay(&fixture, fragment, &changes).await;
        for (offset, cat, vector) in changes {
            let vector = Some(vector);
            fixture
                .live
                .insert(1000 + offset as i32, Row { cat, vector });
        }
        let searched = fixture.search(&query, 5, filter, |planner| planner).await;
        assert_eq!(searched.served(), vec![fragment], "{}", searched.text());
        let keep = |_: i32, row: &Row| filter.is_none() || row.cat == 7;
        assert_rows(&searched, &fixture.nearest(&query, 5, keep));
    }

    #[rstest]
    #[case::no_sstable_index(false, DistanceType::L2, SERVE_ALL)]
    #[case::other_metric(true, DistanceType::Cosine, SERVE_ALL)]
    #[case::too_few_rows(true, DistanceType::L2, ServeRule::default())]
    #[tokio::test]
    async fn fragments_an_sstable_cannot_serve_are_read_flat(
        #[case] maintained: bool,
        #[case] query_metric: DistanceType,
        #[case] rule: ServeRule,
    ) {
        let mut fixture = Fixture::new(200, DistanceType::L2, maintained).await;
        let gen1 = fixture
            .flush((1000..1300).map(|id| row(id, 1)).collect(), &[1000])
            .await;
        fixture.compact(vec![gen1]).await;
        fixture.metric = query_metric;
        let query = vector_of(1150, 1);
        let searched = fixture
            .search(&query, 5, None, |planner| {
                planner.with_adopted_serve_rule(rule)
            })
            .await;
        assert!(searched.served().is_empty(), "{}", searched.text());
        let (adopted, _) = fixture.adopted().await[0].clone();
        assert!(searched.read().contains(&adopted), "{}", searched.text());
        assert_rows(&searched, &fixture.nearest(&query, 5, |_, _| true));
    }

    /// Cleanup removes a generation's index once the base index covers its
    /// rows, while a reader may still hold an older snapshot of the base.
    #[rstest]
    // Planning finds the SSTable or its index gone: the base arm reads them.
    #[case::manifest_before_planning("_versions", false, 0)]
    #[case::index_before_planning("_indices", false, 0)]
    // The searches find the index gone and read their fragments flat.
    #[case::index_after_planning("_indices", true, 2)]
    #[tokio::test]
    async fn missing_sstable_files_fall_back_to_a_flat_read(
        #[case] removed: &str,
        #[case] after_planning: bool,
        #[case] fallbacks: usize,
    ) {
        let fixture = two_rounds(DistanceType::L2).await;
        let query = vector_of(1010, 2);
        let remove = || async {
            for (_, root) in fixture.adopted().await {
                std::fs::remove_dir_all(format!("{root}/{removed}")).unwrap();
            }
        };
        let plan = if after_planning {
            let plan = fixture.plan(&query, 10, None, |planner| planner).await;
            remove().await;
            plan
        } else {
            remove().await;
            fixture.plan(&query, 10, None, |planner| planner).await
        };
        let rows = Searched::execute(&plan).await;
        let searched = Searched { plan, rows };
        assert_eq!(searched.served().len(), fallbacks, "{}", searched.text());
        assert_eq!(Searched::fallbacks(&searched.plan), fallbacks);
        assert_rows(&searched, &fixture.nearest(&query, 10, |_, _| true));
    }

    /// With every base fragment adopted, the adopted arms are the whole base arm.
    #[rstest]
    #[case::unfiltered(None, SERVE_ALL)]
    #[case::filter_keeps_nothing(Some("id < 0"), ServeRule::default())]
    #[tokio::test]
    async fn a_base_of_adopted_fragments_only(
        #[case] filter: Option<&str>,
        #[case] rule: ServeRule,
    ) {
        let mut fixture = Fixture::new(200, DistanceType::L2, true).await;
        let gen1 = fixture
            .flush((1000..1300).map(|id| row(id, 1)).collect(), &[])
            .await;
        fixture.compact(vec![gen1]).await;
        let mut base = Dataset::open(&fixture.uri).await.unwrap();
        base.delete("id < 1000").await.unwrap();
        fixture.live.retain(|id, _| *id >= 1000);
        let adopted: Vec<u64> = fixture
            .adopted()
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(base.fragments().len(), 1);
        assert_eq!(adopted.len(), 1);

        let query = vector_of(1100, 1);
        let searched = fixture
            .search(&query, 10, filter, |planner| {
                planner.with_adopted_serve_rule(rule)
            })
            .await;
        let (served, expected) = match filter {
            Some(_) => (vec![], vec![]),
            None => (adopted, fixture.nearest(&query, 10, |_, _| true)),
        };
        assert_eq!(searched.served(), served, "{}", searched.text());
        assert_eq!(searched.read(), Vec::<u64>::new(), "{}", searched.text());
        assert_rows(&searched, &expected);
    }

    /// A reader planned before the base index caught up keeps its answer
    /// after the catch-up and cleanup; a new one searches the base index.
    #[tokio::test]
    async fn catch_up_racing_a_reader() {
        let fixture = two_rounds(DistanceType::L2).await;
        let query = vector_of(1010, 2);
        let expected = fixture.nearest(&query, 10, |_, _| true);
        let before = fixture.plan(&query, 10, None, |planner| planner).await;
        let roots = fixture.adopted().await;
        let mut base = (*fixture.base().await).clone();
        base.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert!(
            base.unindexed_fragments("vec_idx")
                .await
                .unwrap()
                .is_empty()
        );
        for (_, root) in roots {
            std::fs::remove_dir_all(format!("{root}/_indices")).unwrap();
        }
        let rows = Searched::execute(&before).await;
        // Both searches planned on the SSTables found their indexes gone.
        assert_eq!(Searched::fallbacks(&before), 2);
        assert_rows(&Searched { plan: before, rows }, &expected);
        let after = fixture.search(&query, 10, None, |planner| planner).await;
        assert!(after.served().is_empty(), "{}", after.text());
        assert!(after.read().is_empty(), "{}", after.text());
        assert_rows(&after, &expected);
    }

    #[tokio::test]
    async fn fragments_compacted_before_catch_up_are_read_from_the_base() {
        let fixture = two_rounds(DistanceType::L2).await;
        let mut base = (*fixture.base().await).clone();
        compact_files(
            &mut base,
            CompactionOptions {
                target_rows_per_fragment: 10_000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(fixture.adopted().await.is_empty());
        let query = vector_of(1010, 2);
        let searched = fixture.search(&query, 10, None, |planner| planner).await;
        assert!(searched.served().is_empty(), "{}", searched.text());
        assert_rows(&searched, &fixture.nearest(&query, 10, |_, _| true));
    }

    fn one_row_batch(value: i32) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "v",
            DataType::Int32,
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![value]))]).unwrap()
    }

    fn stream_of(items: Vec<DFResult<RecordBatch>>) -> SendableRecordBatchStream {
        let schema = one_row_batch(0).schema();
        // Polling past an error would panic: the search must stop at the first.
        let items = futures::stream::iter(items).chain(futures::stream::poll_fn(|_| {
            panic!("the primary was polled after it ended")
        }));
        Box::pin(RecordBatchStreamAdapter::new(schema, items))
    }

    fn missing() -> DataFusionError {
        DataFusionError::External(Box::new(Error::not_found("_indices/segment")))
    }

    fn values(batches: &[RecordBatch]) -> Vec<i32> {
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    #[rstest]
    #[case::missing_before_any_row(vec![Err(missing())], Some(vec![9]))]
    #[case::missing_at_execute(vec![], Some(vec![9]))]
    #[case::missing_after_rows(vec![Ok(one_row_batch(1)), Err(missing())], None)]
    #[case::other_error(vec![Err(DataFusionError::Execution("boom".into()))], None)]
    #[tokio::test]
    async fn only_a_missing_file_before_any_row_falls_back(
        #[case] primary: Vec<DFResult<RecordBatch>>,
        #[case] expected: Option<Vec<i32>>,
    ) {
        let primary = match primary.is_empty() {
            true => Err(missing()),
            false => Ok(stream_of(primary)),
        };
        let fell_back = AtomicBool::new(false);
        let result = search_or_fall_back(primary, || {
            fell_back.store(true, Ordering::SeqCst);
            let rows = futures::stream::iter(vec![Ok(one_row_batch(9))]);
            let rows: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
                one_row_batch(0).schema(),
                rows,
            ));
            async { Ok(rows) }.boxed()
        })
        .await;
        assert_eq!(fell_back.load(Ordering::SeqCst), expected.is_some());
        match expected {
            Some(expected) => assert_eq!(values(&result.unwrap()), expected),
            None => assert!(result.is_err()),
        }
    }

    #[tokio::test]
    async fn a_complete_primary_is_returned_as_is() {
        let primary = futures::stream::iter(vec![Ok(one_row_batch(1)), Ok(one_row_batch(2))]);
        let primary = Box::pin(RecordBatchStreamAdapter::new(
            one_row_batch(0).schema(),
            primary,
        ));
        let result = search_or_fall_back(Ok(primary), || {
            panic!("a primary that completes needs no fallback")
        })
        .await
        .unwrap();
        assert_eq!(values(&result), vec![1, 2]);
    }
}
