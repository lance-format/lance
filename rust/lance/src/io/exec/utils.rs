// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::column_width::MeasuredWidths;
use crate::datatypes::Field as LanceField;
use crate::datatypes::Schema as LanceSchema;
use lance_datafusion::utils::{
    BYTES_READ_METRIC, ExecutionPlanMetricsSetExt, INDEX_CACHE_HITS_METRIC,
    INDEX_CACHE_MISSES_METRIC, INDEX_COMPARISONS_METRIC, INDICES_LOADED_METRIC, IOPS_METRIC,
    PARTS_LOADED_METRIC, REQUESTS_METRIC, SCALAR_INDEX_EVALUATIONS_METRIC,
};
use lance_encoding::decoder::estimate_bytes_per_row;
use lance_index::metrics::{IndexTiming, MetricsCollector};
use lance_io::read_budget::{BudgetReader, QueryId};
use lance_io::scheduler::{IoStats, ScanScheduler, ScanStats};
use lance_table::format::IndexMetadata;
use pin_project::pin_project;
use roaring::RoaringBitmap;
use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll};

use arrow_array::{Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, Gauge, MetricBuilder, MetricValue, Time,
};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, RecordBatchStream,
    SendableRecordBatchStream, coalesce_partitions::CoalescePartitionsExec,
};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning};
use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType};
use futures::future::{BoxFuture, Shared};
use futures::stream::FuturesUnordered;
use futures::{FutureExt, Stream, StreamExt, TryStreamExt};
use lance_arrow::DataTypeExt as _;
use lance_core::error::{CloneableResult, Error};
use lance_core::utils::futures::{Capacity, SharedStreamExt};
use lance_core::{ROW_ADDR, ROW_ID, Result};
use lance_select::{MaskDomain, RowAddrMask, RowAddrTreeMap, result::IndexExprResult};
use tracing::Instrument;

use super::prefilter_union::PrefilterUnionExec;
use super::scalar_index::{ScalarIndexExec, prefilter_upper_in_coverage};
use crate::Dataset;
use crate::dataset::rowids::DomainMask;
use crate::index::prefilter::DatasetPreFilter;
use crate::session::Session;

/// Open fragments on cancellation-safe tasks while preserving the stream's
/// ordering and readahead bound.
pub(crate) fn buffered_fragment_opens<S, Open, OpenFuture, Reader>(
    fragments: S,
    fragment_readahead: usize,
    mut open: Open,
) -> impl Stream<Item = DataFusionResult<Reader>>
where
    S: Stream + Send,
    Open: FnMut(S::Item) -> OpenFuture + Send,
    OpenFuture: Future<Output = DataFusionResult<Reader>> + Send + 'static,
    Reader: Send + 'static,
{
    fragments
        .map(move |fragment| {
            SpawnedTask::spawn(open(fragment).in_current_span()).map(|task_result| {
                task_result.map_err(|error| DataFusionError::External(Box::new(error)))?
            })
        })
        .buffered(fragment_readahead)
}

/// A scan of the rows that match a filter condition, and the domain it
/// identifies them in.
///
/// The scan identifies each row by its `_rowaddr` column or, without one, its
/// `_rowid` column. [`Self::try_new`] reads that from the plan's schema once, so
/// every consumer of the scan agrees on its domain.
#[derive(Debug, Clone)]
pub struct FilteredRows {
    plan: Arc<dyn ExecutionPlan>,
    domain: MaskDomain,
}

impl FilteredRows {
    /// Wrap a filtered scan, taking its domain from the identity column it
    /// projects. Fails if `plan` projects neither `_rowaddr` nor `_rowid`.
    pub fn try_new(plan: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let schema = plan.schema();
        let domain = if schema.column_with_name(ROW_ADDR).is_some() {
            MaskDomain::RowAddress
        } else if schema.column_with_name(ROW_ID).is_some() {
            MaskDomain::RowId
        } else {
            return Err(Error::invalid_input(format!(
                "prefilter input schema has neither a {ROW_ADDR} nor a {ROW_ID} column: {schema:?}"
            )));
        };
        Ok(Self { plan, domain })
    }

    /// The scan producing the matching rows.
    pub fn plan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.plan
    }

    /// The domain the scan identifies its rows in.
    pub fn domain(&self) -> MaskDomain {
        self.domain
    }

    /// The same scan, replaced by `plan`: an equivalent plan such as an
    /// optimized or shared copy. Its domain is read again rather than carried
    /// over, so a replacement that changes the identity column cannot be
    /// mislabeled.
    pub(crate) fn with_plan(&self, plan: Arc<dyn ExecutionPlan>) -> Result<Self> {
        Self::try_new(plan)
    }
}

#[derive(Debug, Clone)]
pub enum PreFilterSource {
    /// The prefilter input is a scan of the rows that match the filter condition
    FilteredRows(FilteredRows),
    /// The prefilter input is a scan of the rows that match the filter condition, identified
    /// by its `_rowaddr` column or, without one, its `_rowid` column
    ///
    /// Lance never builds this variant. A source that holds it behaves exactly
    /// like [`Self::FilteredRows`] built from the same plan.
    #[deprecated(
        since = "17.0.0",
        note = "use `PreFilterSource::filtered_rows`, which records the domain the scan identifies rows in"
    )]
    FilteredRowIds(Arc<dyn ExecutionPlan>),
    /// The input is one serialized selection mask, including composed index and row-ID sources.
    ScalarIndexQuery(Arc<dyn ExecutionPlan>),
    /// There is no prefilter
    None,
}

type SharedPreFilterFuture = Shared<BoxFuture<'static, CloneableResult<(DomainMask, bool)>>>;

/// A shared source's mask, whether it is exact, and the translations its
/// consumers share.
type SharedSourceMask = (DomainMask, bool, Arc<SharedTranslations>);

type SharedMaskFuture = Shared<BoxFuture<'static, CloneableResult<Arc<RowAddrMask>>>>;

/// The masks consumers of one shared prefilter source derived from it by
/// translating it into another domain.
///
/// The source is materialized once per query, but its consumers each need it
/// in the domain their own index searches in, intersected with their external
/// mask. Those are nearly always the same for every consumer, so the lookup
/// is done once and shared rather than repeated per MultiMatch field or
/// boolean leaf.
#[derive(Default, Debug)]
struct SharedTranslations {
    // A query has one or two distinct entries, so a scan is enough. Holding the
    // external mask keeps its allocation alive, which is what makes comparing
    // it by pointer sound.
    entries: Mutex<Vec<(MaskDomain, Option<DomainMask>, SharedMaskFuture)>>,
}

impl SharedTranslations {
    /// The mask for `target` and `external`, computed by `translate` unless a
    /// consumer has already asked for the same one.
    async fn get_or_translate(
        &self,
        target: MaskDomain,
        external: Option<&DomainMask>,
        translate: impl FnOnce() -> BoxFuture<'static, Result<Arc<RowAddrMask>>>,
    ) -> Result<Arc<RowAddrMask>> {
        let same_external = |cached: &Option<DomainMask>| match (cached, external) {
            (Some(cached), Some(external)) => {
                cached.domain == external.domain && Arc::ptr_eq(&cached.mask, &external.mask)
            }
            (None, None) => true,
            _ => false,
        };
        let future = {
            let mut entries = self
                .entries
                .lock()
                .map_err(|_| Error::internal("shared prefilter translation lock was poisoned"))?;
            let cached = entries
                .iter()
                .find(|(domain, cached, _)| *domain == target && same_external(cached));
            if let Some((_, _, future)) = cached {
                future.clone()
            } else {
                let translate = translate();
                let future = async move { CloneableResult::from(translate.await) }
                    .boxed()
                    .shared();
                entries.push((target, external.cloned(), future.clone()));
                future
            }
        };
        let CloneableResult(result) = future.await;
        result.map_err(|error| error.into_inner())
    }
}

struct SharedPreFilterEntry {
    context: std::sync::Weak<datafusion::execution::TaskContext>,
    future: SharedPreFilterFuture,
    translations: Arc<SharedTranslations>,
    waiters: usize,
    is_complete: bool,
    generation: u64,
}

/// Query-plan-local materialization state for a prefilter shared by FTS consumers.
///
/// Entries are keyed by task-context identity and partition. This prevents a
/// reused physical plan from carrying a mask into a later query and keeps an
/// accidental multi-partition execution from sharing across input partitions.
/// It relies on every execution running under its own task context, as
/// `execute_plan` guarantees.
/// The mutex is held only while installing or cloning a future; prefilter
/// execution never runs under it.
struct SharedPreFilterMaterialization {
    queries: Mutex<HashMap<(usize, usize), SharedPreFilterEntry>>,
    next_generation: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for SharedPreFilterMaterialization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let queries = self
            .queries
            .lock()
            .map(|queries| queries.len())
            .unwrap_or_default();
        f.debug_struct("SharedPreFilterMaterialization")
            .field("queries", &queries)
            .finish()
    }
}

impl SharedPreFilterMaterialization {
    fn new() -> Self {
        Self {
            queries: Mutex::new(HashMap::new()),
            next_generation: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

#[derive(Debug)]
struct SharedPreFilterExec {
    source: Arc<dyn ExecutionPlan>,
    materialization: Arc<SharedPreFilterMaterialization>,
    properties: Arc<PlanProperties>,
}

impl SharedPreFilterExec {
    fn new(
        source: Arc<dyn ExecutionPlan>,
        materialization: Arc<SharedPreFilterMaterialization>,
    ) -> Self {
        Self {
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(source.schema()),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
            source,
            materialization,
        }
    }
}

impl DisplayAs for SharedPreFilterExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "SharedPrefilter")
    }
}

impl ExecutionPlan for SharedPreFilterExec {
    fn name(&self) -> &str {
        "SharedPreFilterExec"
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.source]
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.children()
            .iter()
            .map(|_| Distribution::SinglePartition)
            .collect()
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let source = match children.len() {
            1 => children.pop().ok_or_else(|| {
                DataFusionError::Internal("shared prefilter lost its source child".to_string())
            })?,
            count => {
                return Err(DataFusionError::Internal(format!(
                    "shared prefilter expected one child, got {count}"
                )));
            }
        };
        Ok(Arc::new(Self::new(source, self.materialization.clone())))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<datafusion::execution::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        Err(DataFusionError::Internal(
            "shared prefilter must be materialized by its FTS consumer".to_string(),
        ))
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
}

/// The masks a search node was planned with, beside its prefilter source.
/// Each carries its own domain; [`build_prefilter`] brings them into the
/// domain the index searches in.
#[derive(Default)]
pub(crate) struct PreFilterMasks {
    pub overlay_block: Option<DomainMask>,
    pub external_mask: Option<DomainMask>,
}

impl PreFilterMasks {
    /// Masks the planner built in the row-id domain: the overlay block from
    /// `IndexVisibility::block_mask` and the mask a caller passed to
    /// `Scanner::with_row_id_prefilter`.
    pub(crate) fn row_ids(
        overlay_block: Option<RowAddrMask>,
        external_mask: Option<Arc<RowAddrMask>>,
    ) -> Self {
        Self {
            overlay_block: overlay_block.map(|mask| DomainMask::row_ids(Arc::new(mask))),
            external_mask: external_mask.map(DomainMask::row_ids),
        }
    }
}

impl PreFilterSource {
    /// A prefilter of the rows `plan` produces, in the domain of the identity
    /// column it projects. See [`FilteredRows::try_new`].
    pub fn filtered_rows(plan: Arc<dyn ExecutionPlan>) -> Result<Self> {
        Ok(Self::FilteredRows(FilteredRows::try_new(plan)?))
    }

    /// This source with a deprecated [`Self::FilteredRowIds`] replaced by the
    /// [`Self::FilteredRows`] it stands for, so code matching on a source has
    /// only one form of filtered scan to handle.
    #[allow(deprecated)]
    pub(crate) fn normalized(&self) -> Result<Self> {
        match self {
            Self::FilteredRowIds(plan) => Self::filtered_rows(plan.clone()),
            other => Ok(other.clone()),
        }
    }

    /// Return one plan-local shared source per consumer, e.g. per MultiMatch
    /// field or per boolean/boost leaf. The source then runs once per query
    /// instead of once per consumer, which also matters for correctness: the
    /// executions of one `FilteredReadExec` attach to a single running stream
    /// and would split its row IDs between the consumers.
    /// No-filter and already-shared sources retain their existing identity.
    pub(crate) fn shared_for_consumers(&self, consumer_count: usize) -> Vec<Self> {
        if consumer_count <= 1 {
            return vec![self.clone(); consumer_count];
        }
        let Some(source) = self.execution_plan() else {
            return vec![self.clone(); consumer_count];
        };
        // A compound nested in another compound inherits its parent's sharing.
        if source.downcast_ref::<SharedPreFilterExec>().is_some() {
            return vec![self.clone(); consumer_count];
        }
        let materialization = Arc::new(SharedPreFilterMaterialization::new());
        (0..consumer_count)
            .map(|_| {
                let shared = Arc::new(SharedPreFilterExec::new(
                    source.clone(),
                    materialization.clone(),
                ));
                // The shared node has its source's schema, so the source's
                // domain still describes it.
                #[allow(deprecated)]
                match self {
                    Self::FilteredRows(rows) => Self::FilteredRows(FilteredRows {
                        plan: shared,
                        domain: rows.domain,
                    }),
                    Self::FilteredRowIds(_) => Self::FilteredRowIds(shared),
                    Self::ScalarIndexQuery(_) => Self::ScalarIndexQuery(shared),
                    Self::None => unreachable!("a source without a plan was returned above"),
                }
            })
            .collect()
    }

    pub(crate) fn execution_plan(&self) -> Option<&Arc<dyn ExecutionPlan>> {
        #[allow(deprecated)]
        match self {
            Self::FilteredRows(rows) => Some(rows.plan()),
            Self::FilteredRowIds(source) | Self::ScalarIndexQuery(source) => Some(source),
            Self::None => None,
        }
    }

    pub(crate) fn with_execution_plan(
        &self,
        source: Arc<dyn ExecutionPlan>,
    ) -> DataFusionResult<Self> {
        #[allow(deprecated)]
        match self {
            Self::FilteredRows(rows) => Ok(Self::FilteredRows(rows.with_plan(source)?)),
            Self::FilteredRowIds(_) => Ok(Self::filtered_rows(source)?),
            Self::ScalarIndexQuery(_) => Ok(Self::ScalarIndexQuery(source)),
            Self::None => Err(DataFusionError::Internal(
                "prefilter source received an unexpected execution-plan child".to_string(),
            )),
        }
    }
}

struct SharedPreFilterWaiter {
    materialization: Arc<SharedPreFilterMaterialization>,
    key: (usize, usize),
    generation: u64,
}

impl SharedPreFilterWaiter {
    fn mark_complete(&self) {
        if let Ok(mut queries) = self.materialization.queries.lock()
            && let Some(entry) = queries.get_mut(&self.key)
            && entry.generation == self.generation
        {
            entry.is_complete = true;
        }
    }
}

impl Drop for SharedPreFilterWaiter {
    fn drop(&mut self) {
        let Ok(mut queries) = self.materialization.queries.lock() else {
            return;
        };
        let should_remove = if let Some(entry) = queries.get_mut(&self.key)
            && entry.generation == self.generation
        {
            let Some(waiters) = entry.waiters.checked_sub(1) else {
                debug_assert!(false, "shared prefilter waiter count underflowed");
                return;
            };
            entry.waiters = waiters;
            entry.waiters == 0 && !entry.is_complete
        } else {
            false
        };
        if should_remove {
            queries.remove(&self.key);
        }
    }
}

// Whether `node` is a `PrefilterUnionExec`, seeing through a single
// `CoalescePartitionsExec` wrapper (the generic single-partition normalization
// a caller may apply before handing the node off as a prefilter source).
// Untagged batches from a prefilter union already contain row IDs.
fn is_prefilter_union(node: &Arc<dyn ExecutionPlan>) -> bool {
    let node = match node.downcast_ref::<CoalescePartitionsExec>() {
        Some(coalesce) => coalesce.input(),
        None => node,
    };
    node.downcast_ref::<PrefilterUnionExec>().is_some()
}

/// `filtered_rows_domain` is the domain of a shared filtered scan, and `None`
/// for a shared scalar-index query.
fn shared_prefilter_future(
    materialization: Arc<SharedPreFilterMaterialization>,
    source: Arc<dyn ExecutionPlan>,
    filtered_rows_domain: Option<MaskDomain>,
    context: Arc<datafusion::execution::TaskContext>,
    partition: usize,
    dataset: Arc<Dataset>,
) -> BoxFuture<'static, Result<SharedSourceMask>> {
    async move {
        let context_id = Arc::as_ptr(&context) as usize;
        let key = (context_id, partition);
        let (future, translations, generation) = {
            let mut queries = materialization.queries.lock().map_err(|_| {
                Error::internal("shared prefilter materialization lock was poisoned")
            })?;
            queries.retain(|_, entry| entry.context.strong_count() > 0);
            if let Some(entry) = queries.get_mut(&key) {
                entry.waiters = entry
                    .waiters
                    .checked_add(1)
                    .ok_or_else(|| Error::internal("shared prefilter waiter count overflowed"))?;
                (
                    entry.future.clone(),
                    entry.translations.clone(),
                    entry.generation,
                )
            } else {
                let generation = materialization
                    .next_generation
                    .try_update(
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                        |generation| generation.checked_add(1),
                    )
                    .map_err(|_| {
                        Error::internal("shared prefilter generation counter overflowed")
                    })?;
                let entry = SharedPreFilterEntry {
                    context: Arc::downgrade(&context),
                    future: {
                        async move {
                            let result = async move {
                                if let Some(domain) = filtered_rows_domain {
                                    let stream = source.execute(partition, context)?;
                                    let mask = FilteredRowIdsToPrefilter::new(stream, domain)
                                        .load()
                                        .await?;
                                    Ok((mask, true))
                                } else {
                                    let exact_flag =
                                        Arc::new(std::sync::atomic::AtomicBool::new(false));
                                    let mask = scalar_index_prefilter_mask(
                                        &source,
                                        partition,
                                        context,
                                        dataset,
                                        Some(exact_flag.clone()),
                                    )?
                                    .await?;
                                    Ok((
                                        mask,
                                        exact_flag.load(std::sync::atomic::Ordering::Acquire),
                                    ))
                                }
                            }
                            .await;
                            CloneableResult::from(result)
                        }
                        .boxed()
                        .shared()
                    },
                    translations: Arc::default(),
                    waiters: 1,
                    is_complete: false,
                    generation,
                };
                let future = entry.future.clone();
                let translations = entry.translations.clone();
                queries.insert(key, entry);
                (future, translations, generation)
            }
        };
        let waiter = SharedPreFilterWaiter {
            materialization,
            key,
            generation,
        };
        let CloneableResult(result) = future.await;
        waiter.mark_complete();
        let (mask, is_exact) = result.map_err(|error| error.into_inner())?;
        Ok((mask, is_exact, translations))
    }
    .boxed()
}

/// A prefilter source's mask, and where its consumers share translations of
/// it when the source itself is shared.
struct SourceMask {
    mask: DomainMask,
    translations: Option<Arc<SharedTranslations>>,
}

type SourceMaskFuture = BoxFuture<'static, Result<SourceMask>>;
pub(crate) type MaskFuture = BoxFuture<'static, Result<Arc<RowAddrMask>>>;

/// Resolve a prefilter source into the future that yields its mask, tagged
/// with the domain the source produced it in.
///
/// `has_external_mask` says the caller will intersect the result with an
/// external mask. The source's exactness is then not reported: the combined
/// mask is no longer the one the source proved exact.
fn source_mask_future(
    context: Arc<datafusion::execution::TaskContext>,
    partition: usize,
    prefilter_source: &PreFilterSource,
    has_external_mask: bool,
    metrics: &ExecutionPlanMetricsSet,
    dataset: Arc<Dataset>,
) -> Result<(Option<SourceMaskFuture>, Arc<std::sync::atomic::AtomicBool>)> {
    let exact_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut shared_filter = None;
    let prefilter_source = prefilter_source.normalized()?;
    let prefilter_loader = match &prefilter_source {
        PreFilterSource::FilteredRows(rows) => {
            if let Some(shared) = rows.plan().downcast_ref::<SharedPreFilterExec>() {
                shared_filter = Some(shared_prefilter_future(
                    shared.materialization.clone(),
                    shared.source.clone(),
                    Some(rows.domain()),
                    context,
                    partition,
                    dataset,
                ));
                None
            } else {
                if !has_external_mask {
                    exact_flag.store(true, std::sync::atomic::Ordering::Release);
                }
                let stream = rows.plan().execute(partition, context)?;
                // Attribute physical materialization to this FTS node. Shared loaders
                // need a separate owner so racing consumers do not receive arbitrary metrics.
                let loader = FilteredRowIdsToPrefilter::new(stream, rows.domain())
                    .with_metrics(metrics, partition);
                Some(loader.load().boxed())
            }
        }
        PreFilterSource::ScalarIndexQuery(src_node) => {
            if let Some(shared) = src_node.downcast_ref::<SharedPreFilterExec>() {
                shared_filter = Some(shared_prefilter_future(
                    shared.materialization.clone(),
                    shared.source.clone(),
                    None,
                    context,
                    partition,
                    dataset,
                ));
                None
            } else {
                let target_flag = (!has_external_mask).then(|| exact_flag.clone());
                Some(scalar_index_prefilter_mask(
                    src_node,
                    partition,
                    context,
                    dataset,
                    target_flag,
                )?)
            }
        }
        PreFilterSource::None => None,
        #[allow(deprecated)]
        PreFilterSource::FilteredRowIds(_) => {
            unreachable!("a normalized prefilter source has no FilteredRowIds")
        }
    };
    if let Some(shared_filter) = shared_filter {
        let flag_for_task = exact_flag.clone();
        let shared_filter = async move {
            let (loaded, is_exact, translations) = shared_filter.await?;
            if !has_external_mask {
                flag_for_task.store(is_exact, std::sync::atomic::Ordering::Release);
            }
            Ok(SourceMask {
                mask: loaded,
                translations: Some(translations),
            })
        }
        .boxed();
        return Ok((Some(shared_filter), exact_flag));
    }
    let filter = prefilter_loader.map(|mask| {
        async move {
            Ok(SourceMask {
                mask: mask.await?,
                translations: None,
            })
        }
        .in_current_span()
        .boxed()
    });
    Ok((filter, exact_flag))
}

/// Build the prefilter an index search consults, in the domain that index's
/// own stored identifiers are in.
///
/// `address_domain` asks for a filter keyed by physical row address rather
/// than by stable row id. An index that checks the mask against its own
/// stored identifiers while it searches -- FTS against a posting, a vector
/// search against a partition's rows -- needs this whenever its segments
/// store addresses, since nothing has translated those to row ids yet. The
/// deletion mask is built in that domain, and the prefilter source, the
/// external mask and the overlay block are each translated into it unless
/// they are in it already (see [`filter_in_domain`]).
///
/// `address_domain: false` is the other convention, used by every index whose
/// results reach `ScalarIndexExec`: there the index's addresses are turned
/// into row ids before any mask is consulted, so the mask belongs in row-id
/// domain. On a dataset without stable row ids the two coincide and this
/// parameter changes nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_prefilter(
    context: Arc<datafusion::execution::TaskContext>,
    partition: usize,
    prefilter_source: &PreFilterSource,
    ds: Arc<Dataset>,
    index_meta: &[IndexMetadata],
    masks: PreFilterMasks,
    metrics: &ExecutionPlanMetricsSet,
    address_domain: bool,
) -> Result<Arc<DatasetPreFilter>> {
    let (source, exact_flag) = source_mask_future(
        context,
        partition,
        prefilter_source,
        masks.external_mask.is_some(),
        metrics,
        ds.clone(),
    )?;
    let (filter, overlay_block) =
        filter_in_domain(source, masks, ds.clone(), prefilter_domain(address_domain));
    let mut prefilter =
        DatasetPreFilter::new_with_filter_future(ds, index_meta, filter, address_domain)
            .with_exact_mask(exact_flag);
    if let Some(overlay_block) = overlay_block {
        prefilter = prefilter.with_overlay_block(overlay_block);
    }
    Ok(Arc::new(prefilter))
}

fn prefilter_domain(address_domain: bool) -> MaskDomain {
    if address_domain {
        MaskDomain::RowAddress
    } else {
        MaskDomain::RowId
    }
}

/// The mask a prefilter source selects, in `domain`, for a caller that builds
/// its own prefilters from it.
pub(crate) fn source_mask_in_domain(
    context: Arc<datafusion::execution::TaskContext>,
    partition: usize,
    prefilter_source: &PreFilterSource,
    metrics: &ExecutionPlanMetricsSet,
    dataset: Arc<Dataset>,
    domain: MaskDomain,
) -> Result<Option<MaskFuture>> {
    let (source, _) = source_mask_future(
        context,
        partition,
        prefilter_source,
        false,
        metrics,
        dataset.clone(),
    )?;
    let (mask, _) = filter_in_domain(source, PreFilterMasks::default(), dataset, domain);
    Ok(mask)
}

/// Combine a prefilter source's mask with the external mask and the overlay
/// block, in the `target` domain.
///
/// Each input is translated only if its domain differs from `target` on a
/// dataset where the two domains differ at all. Two inputs that already share
/// a domain are intersected before they are translated, so the lookup covers
/// the rows that survive both rather than each mask in full.
///
/// An overlay block already in `target` is returned for the caller to attach
/// with `DatasetPreFilter::with_overlay_block`. One that needs translating is
/// folded into the returned future instead, since translating may do I/O and
/// every caller's `execute()` is synchronous. The two are intersected into the
/// same final mask either way, and a prefilter with an overlay block already
/// reports itself as more than deletions.
fn filter_in_domain(
    source: Option<SourceMaskFuture>,
    masks: PreFilterMasks,
    ds: Arc<Dataset>,
    target: MaskDomain,
) -> (Option<MaskFuture>, Option<RowAddrMask>) {
    let PreFilterMasks {
        overlay_block,
        external_mask,
    } = masks;
    let domains_differ = ds.manifest.uses_stable_row_ids();
    let needs_translation = move |mask: &DomainMask| domains_differ && mask.domain != target;
    let (overlay_to_translate, overlay_block) = match overlay_block {
        Some(overlay) if needs_translation(&overlay) => (Some(overlay), None),
        Some(overlay) => (None, Some(Arc::unwrap_or_clone(overlay.mask))),
        None => (None, None),
    };
    let filter: Option<MaskFuture> = match (source, external_mask) {
        (Some(source), external) => {
            let ds = ds.clone();
            Some(
                async move {
                    let SourceMask { mask, translations } = source.await?;
                    let translates = needs_translation(&mask)
                        || external.as_ref().is_some_and(&needs_translation);
                    match translations {
                        Some(translations) if translates => {
                            let combine = {
                                let external = external.clone();
                                move || source_in_domain(mask, external, ds, target).boxed()
                            };
                            translations
                                .get_or_translate(target, external.as_ref(), combine)
                                .await
                        }
                        _ => source_in_domain(mask, external, ds, target).await,
                    }
                }
                .boxed(),
            )
        }
        (None, Some(external)) => {
            let ds = ds.clone();
            Some(async move { external.into_domain(&ds, target).await }.boxed())
        }
        (None, None) => None,
    };
    let overlay: Option<MaskFuture> = overlay_to_translate
        .map(|overlay| async move { overlay.into_domain(&ds, target).await }.boxed());
    let filter = match (filter, overlay) {
        (Some(filter), Some(overlay)) => Some(
            async move {
                let filter = filter.await?;
                let overlay = overlay.await?;
                Ok(Arc::new(filter.intersect_ref(&overlay)))
            }
            .boxed(),
        ),
        (filter, overlay) => filter.or(overlay),
    };
    (filter, overlay_block)
}

/// A source's mask intersected with the external mask, in `target`.
async fn source_in_domain(
    source: DomainMask,
    external: Option<DomainMask>,
    ds: Arc<Dataset>,
    target: MaskDomain,
) -> Result<Arc<RowAddrMask>> {
    let Some(external) = external else {
        return source.into_domain(&ds, target).await;
    };
    if source.domain == external.domain {
        let both = DomainMask {
            mask: Arc::new(external.mask.intersect_ref(&source.mask)),
            domain: source.domain,
        };
        both.into_domain(&ds, target).await
    } else {
        let source = source.into_domain(&ds, target).await?;
        let external = external.into_domain(&ds, target).await?;
        Ok(Arc::new(external.intersect_ref(&source)))
    }
}

/// Build a prefilter restricted to `fragments` rather than to the union of
/// `index_meta`'s fragment bitmaps, with the same `address_domain` meaning as
/// [`build_prefilter`]. See
/// [`DatasetPreFilter::new_restricted_to_fragments`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_prefilter_restricted_to_fragments(
    context: Arc<datafusion::execution::TaskContext>,
    partition: usize,
    prefilter_source: &PreFilterSource,
    ds: Arc<Dataset>,
    fragments: RoaringBitmap,
    masks: PreFilterMasks,
    metrics: &ExecutionPlanMetricsSet,
    address_domain: bool,
) -> Result<Arc<DatasetPreFilter>> {
    let (source, _) = source_mask_future(
        context,
        partition,
        prefilter_source,
        masks.external_mask.is_some(),
        metrics,
        ds.clone(),
    )?;
    let (filter, overlay_block) =
        filter_in_domain(source, masks, ds.clone(), prefilter_domain(address_domain));
    let mut prefilter =
        DatasetPreFilter::new_restricted_to_fragments(ds, fragments, filter, address_domain);
    if let Some(overlay_block) = overlay_block {
        prefilter = prefilter.with_overlay_block(overlay_block);
    }
    Ok(Arc::new(prefilter))
}

struct RowIdPrefilterMetrics {
    loads: Count,
    input_rows: Count,
    input_batches: Count,
    row_ids: Count,
    load_time: Time,
    input_time: Time,
    build_time: Time,
}

/// Converts a filtered scan's row identifiers into a prefilter.
///
/// `domain` is the domain the scan identifies its rows in, as recorded by
/// [`FilteredRows`]: an address-domain scan yields an address-domain mask
/// read from its `_rowaddr` column, a row-id one a row-id mask read from its
/// `_rowid` column.
pub(crate) struct FilteredRowIdsToPrefilter {
    stream: SendableRecordBatchStream,
    domain: MaskDomain,
    metrics: Option<RowIdPrefilterMetrics>,
}

impl FilteredRowIdsToPrefilter {
    pub(crate) fn new(stream: SendableRecordBatchStream, domain: MaskDomain) -> Self {
        Self {
            stream,
            domain,
            metrics: None,
        }
    }

    // Count physical loader executions: batch ANN shares one loader, whereas
    // multi-vector ANN can materialize one per query node.
    pub(crate) fn with_metrics(
        mut self,
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
    ) -> Self {
        self.metrics = Some(RowIdPrefilterMetrics {
            loads: metrics.new_count("prefilter_loads", partition),
            input_rows: metrics.new_count("prefilter_input_rows", partition),
            input_batches: metrics.new_count("prefilter_input_batches", partition),
            row_ids: metrics.new_count("prefilter_row_ids", partition),
            load_time: metrics.new_time("prefilter_load_time", partition),
            input_time: metrics.new_time("prefilter_input_time", partition),
            build_time: metrics.new_time("prefilter_build_time", partition),
        });
        self
    }
}

impl FilteredRowIdsToPrefilter {
    pub(crate) async fn load(mut self) -> Result<DomainMask> {
        let metrics = self.metrics.as_ref();
        let _load_timer = metrics.map(|m| m.load_time.timer());
        if let Some(metrics) = metrics {
            metrics.loads.add(1);
        }
        let domain = self.domain;
        let column = match domain {
            MaskDomain::RowAddress => ROW_ADDR,
            MaskDomain::RowId => ROW_ID,
        };
        let mut allow_list = RowAddrTreeMap::new();
        loop {
            // Input polling can include I/O, decoding and scheduling. Keep it separate
            // from set insertion, and time batches rather than individual rows.
            let batch = {
                let _input_timer = metrics.map(|m| m.input_time.timer());
                self.stream.next().await
            };
            let Some(batch) = batch else { break };
            let batch = batch?;
            let rows = batch.column_by_name(column).ok_or_else(|| {
                Error::internal(format!(
                    "prefilter input batch has neither a {ROW_ADDR} nor a {ROW_ID} column"
                ))
            })?;
            let rows = rows.as_any().downcast_ref::<UInt64Array>().ok_or_else(|| {
                Error::internal(format!(
                    "{column} column in prefilter input must be UInt64, got {}",
                    rows.data_type()
                ))
            })?;
            if let Some(metrics) = metrics {
                metrics.input_batches.add(1);
                metrics.input_rows.add(rows.len() - rows.null_count());
            }
            let _build_timer = metrics.map(|m| m.build_time.timer());
            allow_list.extend(rows.iter().flatten());
        }
        let mask = RowAddrMask::from_allowed(allow_list);
        if let Some(metrics) = metrics
            && let Some(rows) = mask.max_len()
        {
            metrics.row_ids.add(rows as usize);
        }
        Ok(DomainMask {
            mask: Arc::new(mask),
            domain,
        })
    }
}

// Utility to convert a serialized selection vector into a prefilter
pub(crate) struct SelectionVectorToPrefilter {
    stream: SendableRecordBatchStream,
    dataset: Arc<Dataset>,
    is_union: bool,
    exact_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl SelectionVectorToPrefilter {
    pub(crate) fn try_new(
        source: &Arc<dyn ExecutionPlan>,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
        dataset: Arc<Dataset>,
    ) -> Result<Self> {
        Self::try_new_with_exactness(source, partition, context, dataset, None)
    }

    pub(crate) fn try_new_with_exactness(
        source: &Arc<dyn ExecutionPlan>,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
        dataset: Arc<Dataset>,
        exact_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Self> {
        Ok(Self {
            stream: source.execute(partition, context)?,
            dataset,
            is_union: is_prefilter_union(source),
            exact_flag,
        })
    }
}

/// Resolves the read-budget [`QueryId`] for `context`.
///
/// Uses an inherited [`QueryId`] attached to `context.session_config()` when
/// present so derived [`TaskContext`](datafusion::execution::TaskContext)s
/// created during one query execution share one overdraft identity. Falls back
/// to [`QueryId::of`] on `context` when unset.
pub(crate) fn query_id_for_context(context: &Arc<datafusion::execution::TaskContext>) -> QueryId {
    context
        .session_config()
        .get_extension::<QueryId>()
        .map(|query| (*query).clone())
        .unwrap_or_else(|| QueryId::of(context))
}

/// A reader of `session`'s read memory budget for the query `context` runs,
/// `None` when the session has no budget.
pub(crate) fn query_read_budget(
    session: &Session,
    context: &Arc<datafusion::execution::TaskContext>,
) -> Option<BudgetReader> {
    session
        .read_budget()
        .map(|budget| budget.reader(query_id_for_context(context)))
}

/// The mask of a scalar-index prefilter source, in the domain the source
/// produced it in, with `exact_flag` set to whether it is an exact candidate
/// set.
///
/// Preserve the physical input boundary: only a direct scalar-index node may
/// hand off an owned mask. Wrappers can recheck data or restrict coverage and
/// therefore must execute and decode their original stream.
pub(crate) fn scalar_index_prefilter_mask(
    source: &Arc<dyn ExecutionPlan>,
    partition: usize,
    context: Arc<datafusion::execution::TaskContext>,
    dataset: Arc<Dataset>,
    exact_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
) -> Result<BoxFuture<'static, Result<DomainMask>>> {
    if let Some(scalar) = source.downcast_ref::<ScalarIndexExec>() {
        let mask = scalar.prefilter_mask_with_exactness_future(&context);
        Ok(async move {
            let (mask, is_exact) = mask.await?;
            if let Some(flag) = exact_flag {
                flag.store(is_exact, std::sync::atomic::Ordering::Release);
            }
            Ok(DomainMask::row_addrs(Arc::new(mask)))
        }
        .boxed())
    } else {
        let loader = SelectionVectorToPrefilter::try_new_with_exactness(
            source, partition, context, dataset, exact_flag,
        )?;
        Ok(loader.load().boxed())
    }
}

/// A scalar-index prefilter source's mask as a row-id consumer receives it.
#[cfg(test)]
pub(crate) async fn scalar_index_prefilter_row_ids(
    source: Arc<dyn ExecutionPlan>,
    partition: usize,
    context: Arc<datafusion::execution::TaskContext>,
    dataset: Arc<Dataset>,
) -> Result<Arc<RowAddrMask>> {
    scalar_index_prefilter_mask(&source, partition, context, dataset.clone(), None)?
        .await?
        .into_domain(&dataset, MaskDomain::RowId)
        .await
}

impl SelectionVectorToPrefilter {
    /// The source's upper bound, in the domain the source emitted it in.
    pub(crate) async fn load(mut self) -> Result<DomainMask> {
        let batch = self.stream.try_next().await?.ok_or_else(|| {
            Error::internal("Selection vector source for prefilter did not yield any batches")
        })?;
        // The vector-search prefilter wants the set of rows the search is
        // allowed to consider — the `upper` bound of the index expression
        // result. Rows outside the upper bound are guaranteed not to match,
        // so the vector search can skip them.
        let legacy_domain = if self.is_union {
            MaskDomain::RowId
        } else {
            MaskDomain::RowAddress
        };
        let (result, covered) =
            IndexExprResult::deserialize_with_legacy_domain(&batch, legacy_domain)?;
        let is_exact = result.is_exact();
        let upper = match result.domain {
            MaskDomain::RowAddress => prefilter_upper_in_coverage(result.upper, &covered),
            // Match prefilter_upper_in_coverage: restrict only allow lists.
            // Block lists keep all exclusions, even outside the covered fragments.
            MaskDomain::RowId
                if !self.is_union
                    && result.upper.allow_list().is_some()
                    && covered != *self.dataset.table_state.fragment_bitmap =>
            {
                let selection =
                    PrefilterUnionExec::selection(self.dataset, covered, MaskDomain::RowId).await?;
                result.upper.intersect_with(&selection)
            }
            MaskDomain::RowId => result.upper,
        };
        if let Some(flag) = self.exact_flag {
            flag.store(is_exact, std::sync::atomic::Ordering::Release);
        }
        Ok(DomainMask {
            mask: Arc::new(upper),
            domain: result.domain,
        })
    }
}

struct InnerState {
    cached: Option<SendableRecordBatchStream>,
    taken: bool,
}

impl std::fmt::Debug for InnerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InnerState")
            .field("cached", &self.cached.is_some())
            .field("taken", &self.taken)
            .finish()
    }
}

/// An execution node that can be used as an input twice
///
/// This can be used to broadcast an input to multiple outputs.
///
/// Note: this is done by caching the results.  If one output is consumed
/// more quickly than the other, this can lead to increased memory usage.
/// The `capacity` parameter can bound this, by blocking the faster output
/// when the cache is full.  Take care not to cause deadlock.
///
/// For example, if both outputs are fed to a HashJoinExec then one side
/// of the join will be fully consumed before the other side is read.  In
/// this case, you should probably use an unbounded capacity.
#[derive(Debug)]
pub struct ReplayExec {
    capacity: Capacity,
    input: Arc<dyn ExecutionPlan>,
    inner_state: Arc<Mutex<InnerState>>,
}

impl ReplayExec {
    pub fn new(capacity: Capacity, input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            capacity,
            input,
            inner_state: Arc::new(Mutex::new(InnerState {
                cached: None,
                taken: false,
            })),
        }
    }
}

impl DisplayAs for ReplayExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "Replay: capacity={:?}", self.capacity)
            }
            DisplayFormatType::TreeRender => {
                write!(f, "Replay\ncapacity={:?}", self.capacity)
            }
        }
    }
}

// There's some annoying adapter-work that needs to happen here.  In order
// to share a stream we need its items to be Clone and DataFusionError is
// not Clone.  So we wrap errors in Arc<DataFusionError> (which is Clone).
// In order for that shared stream to be a SendableRecordBatchStream it must
// use DataFusionError, so the adapter unwraps the Arc via DataFusionError::Shared,
// which preserves the typed source chain for both consumers.
pub struct ShareableRecordBatchStream(pub SendableRecordBatchStream);

type SharedBatchResult = std::result::Result<RecordBatch, std::sync::Arc<DataFusionError>>;

impl Stream for ShareableRecordBatchStream {
    type Item = SharedBatchResult;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        match self.0.poll_next_unpin(cx) {
            std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
            std::task::Poll::Ready(Some(res)) => {
                std::task::Poll::Ready(Some(res.map_err(std::sync::Arc::new)))
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

pub struct ShareableRecordBatchStreamAdapter<S: Stream<Item = SharedBatchResult> + Unpin> {
    schema: SchemaRef,
    stream: S,
}

impl<S: Stream<Item = SharedBatchResult> + Unpin> ShareableRecordBatchStreamAdapter<S> {
    pub fn new(schema: SchemaRef, stream: S) -> Self {
        Self { schema, stream }
    }
}

impl<S: Stream<Item = SharedBatchResult> + Unpin> Stream for ShareableRecordBatchStreamAdapter<S> {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        match self.stream.poll_next_unpin(cx) {
            std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
            std::task::Poll::Ready(Some(res)) => {
                std::task::Poll::Ready(Some(res.map_err(DataFusionError::Shared)))
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

impl<S: Stream<Item = SharedBatchResult> + Unpin> RecordBatchStream
    for ShareableRecordBatchStreamAdapter<S>
{
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[pin_project]
pub struct InstrumentedRecordBatchStreamAdapter<S> {
    schema: SchemaRef,

    #[pin]
    stream: S,
    baseline_metrics: BaselineMetrics,
    batch_count: Count,
}

impl<S> InstrumentedRecordBatchStreamAdapter<S> {
    pub fn new(
        schema: SchemaRef,
        stream: S,
        partition: usize,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Self {
        let batch_count = Count::new();
        MetricBuilder::new(metrics)
            .with_partition(partition)
            .build(MetricValue::OutputBatches(batch_count.clone()));
        Self {
            schema,
            stream,
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            batch_count,
        }
    }
}

impl<S> Stream for InstrumentedRecordBatchStreamAdapter<S>
where
    S: Stream<Item = DataFusionResult<RecordBatch>>,
{
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.as_mut().project();
        let timer = this.baseline_metrics.elapsed_compute().timer();
        let poll = this.stream.poll_next(cx);
        timer.done();
        if let Poll::Ready(Some(Ok(_))) = &poll {
            this.batch_count.add(1);
        }
        this.baseline_metrics.record_poll(poll)
    }
}

impl<S> RecordBatchStream for InstrumentedRecordBatchStreamAdapter<S>
where
    S: Stream<Item = DataFusionResult<RecordBatch>>,
{
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Stream wrapper for an `ExecutionPlan` node that pulls from a child input and
/// applies a per-batch async transform.
///
/// `elapsed_compute` measures only the time spent driving the transform
/// futures -- never the time spent polling the child input -- so wrapping a
/// chain of nodes does not double-count child CPU. `output_rows` and
/// `output_batches` are recorded as the transform produces batches.
///
/// `concurrency` caps how many transform futures may be in flight at once.
/// Use `1` for sequential transforms; larger values parallelize per-batch
/// work (e.g., KNN distance computation).
///
/// For leaf nodes (no child input), use [`InstrumentedRecordBatchStreamAdapter`]
/// instead.
pub struct InstrumentedChildInputStream<F, Fut> {
    schema: SchemaRef,
    input: SendableRecordBatchStream,
    transform: F,
    concurrency: usize,
    in_flight: FuturesUnordered<Fut>,
    input_done: bool,
    baseline_metrics: BaselineMetrics,
    batch_count: Count,
}

impl<F, Fut> InstrumentedChildInputStream<F, Fut>
where
    F: FnMut(RecordBatch) -> Fut,
    Fut: Future<Output = DataFusionResult<RecordBatch>>,
{
    pub fn new(
        input: SendableRecordBatchStream,
        schema: SchemaRef,
        transform: F,
        concurrency: usize,
        partition: usize,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Self {
        assert!(concurrency >= 1, "concurrency must be >= 1");
        let batch_count = Count::new();
        MetricBuilder::new(metrics)
            .with_partition(partition)
            .build(MetricValue::OutputBatches(batch_count.clone()));
        Self {
            schema,
            input,
            transform,
            concurrency,
            in_flight: FuturesUnordered::new(),
            input_done: false,
            baseline_metrics: BaselineMetrics::new(metrics, partition),
            batch_count,
        }
    }
}

impl<F, Fut> Stream for InstrumentedChildInputStream<F, Fut>
where
    F: FnMut(RecordBatch) -> Fut + Unpin,
    Fut: Future<Output = DataFusionResult<RecordBatch>>,
{
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();

        // Fill in-flight transforms up to `concurrency` from the input.
        // Polling the input does not count toward `elapsed_compute`.
        while !this.input_done && this.in_flight.len() < this.concurrency {
            match this.input.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(batch))) => {
                    this.in_flight.push((this.transform)(batch));
                }
                Poll::Ready(Some(Err(e))) => {
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(None) => {
                    this.input_done = true;
                }
                Poll::Pending => break,
            }
        }

        // Drive in-flight transforms; their poll time is counted.
        if !this.in_flight.is_empty() {
            let timer = this.baseline_metrics.elapsed_compute().timer();
            let poll = this.in_flight.poll_next_unpin(cx);
            timer.done();
            match poll {
                Poll::Ready(Some(result)) => {
                    if result.is_ok() {
                        this.batch_count.add(1);
                    }
                    return this.baseline_metrics.record_poll(Poll::Ready(Some(result)));
                }
                // `FuturesUnordered::poll_next` returns `Ready(None)` only
                // when empty, and we just checked `!is_empty` above.
                Poll::Ready(None) => unreachable!("non-empty transform queue yielded None"),
                Poll::Pending => return Poll::Pending,
            }
        }

        if this.input_done {
            return Poll::Ready(None);
        }

        Poll::Pending
    }
}

impl<F, Fut> RecordBatchStream for InstrumentedChildInputStream<F, Fut>
where
    F: FnMut(RecordBatch) -> Fut + Unpin,
    Fut: Future<Output = DataFusionResult<RecordBatch>>,
{
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl ExecutionPlan for ReplayExec {
    fn name(&self) -> &str {
        "ReplayExec"
    }

    fn schema(&self) -> arrow_schema::SchemaRef {
        self.input.schema()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> datafusion::error::Result<TreeNodeRecursion>,
    ) -> datafusion::error::Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        _: Vec<Arc<dyn ExecutionPlan>>,
    ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
        unimplemented!()
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // We aren't doing any work here, and it would be a little confusing
        // to have multiple replay queues.
        vec![false]
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::error::Result<SendableRecordBatchStream> {
        let mut inner_state = self.inner_state.lock().unwrap();
        if let Some(cached) = inner_state.cached.take() {
            if inner_state.taken {
                panic!("ReplayExec can only be executed twice");
            }
            inner_state.taken = true;
            Ok(cached)
        } else {
            let input = self.input.execute(partition, context)?;
            let schema = input.schema();
            let input = ShareableRecordBatchStream(input);
            let (to_return, to_cache) = input.boxed().share(self.capacity);
            inner_state.cached = Some(Box::pin(ShareableRecordBatchStreamAdapter {
                schema: schema.clone(),
                stream: to_cache,
            }));
            Ok(Box::pin(ShareableRecordBatchStreamAdapter {
                schema,
                stream: to_return,
            }))
        }
    }

    fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
        self.input.properties()
    }
}

#[derive(Debug, Clone)]
pub struct IoMetrics {
    // We use gauge and not counter here because the underlying ScanScheduler
    // reports cumulative stats, not deltas. We use set_max to ensure the gauge
    // always shows the highest value seen.
    iops: Gauge,
    requests: Gauge,
    bytes_read: Gauge,
}

impl IoMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        let iops = metrics.new_gauge(IOPS_METRIC, partition);
        let requests = metrics.new_gauge(REQUESTS_METRIC, partition);
        let bytes_read = metrics.new_gauge(BYTES_READ_METRIC, partition);
        Self {
            iops,
            requests,
            bytes_read,
        }
    }

    pub fn record(&self, scan_scheduler: &ScanScheduler) {
        self.record_stats(scan_scheduler.stats());
    }

    /// Record a snapshot of cumulative I/O statistics.
    ///
    /// Uses `set_max` because the underlying counters are cumulative; the gauge
    /// always reflects the highest (i.e. final) value seen.
    pub fn record_stats(&self, stats: ScanStats) {
        self.iops.set_max(stats.iops as usize);
        self.requests.set_max(stats.requests as usize);
        self.bytes_read.set_max(stats.bytes_read as usize);
    }
}

#[derive(Clone)]
pub struct IndexMetrics {
    selected_segments: Option<Arc<Mutex<BTreeSet<String>>>>,
    timings: [Time; IndexTiming::ALL.len()],
    indices_loaded: Count,
    /// Registered lazily, so only a plan that searched a scalar index reports it.
    scalar_index_evaluations: Arc<OnceLock<Count>>,
    metrics: ExecutionPlanMetricsSet,
    partition: usize,
    parts_loaded: Count,
    index_comparisons: Count,
    index_cache_hits: Count,
    index_cache_misses: Count,
    /// Per-query sink that accumulates exact index-file I/O as partitions are
    /// loaded from storage.  Shared by all clones of this `IndexMetrics`, so
    /// concurrent partition loads all funnel into the same counters.  Published
    /// to `io_metrics` for display via [`IndexMetrics::flush_io`].
    io_stats: IoStats,
    io_metrics: IoMetrics,
    read_budget: Option<BudgetReader>,
}

impl IndexMetrics {
    pub(crate) fn partitions_loaded(&self) -> usize {
        self.parts_loaded.value()
    }

    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            timings: IndexTiming::ALL.map(|stage| metrics.new_time(stage.name(), partition)),
            selected_segments: None,
            indices_loaded: metrics.new_count(INDICES_LOADED_METRIC, partition),
            scalar_index_evaluations: Default::default(),
            metrics: metrics.clone(),
            partition,
            parts_loaded: metrics.new_count(PARTS_LOADED_METRIC, partition),
            index_comparisons: metrics.new_count(INDEX_COMPARISONS_METRIC, partition),
            index_cache_hits: metrics.new_count(INDEX_CACHE_HITS_METRIC, partition),
            index_cache_misses: metrics.new_count(INDEX_CACHE_MISSES_METRIC, partition),
            io_stats: IoStats::new(),
            io_metrics: IoMetrics::new(metrics, partition),
            read_budget: None,
        }
    }

    /// Loads index data under `session`'s read memory budget, if it has one,
    /// as part of the query `context` runs.
    pub fn with_read_budget(
        mut self,
        session: &Session,
        context: &Arc<datafusion::execution::TaskContext>,
    ) -> Self {
        self.read_budget = query_read_budget(session, context);
        self
    }

    /// Publish the I/O accumulated in the per-query sink to the displayed
    /// `iops`/`requests`/`bytes_read` metrics.  Call once when the operator's
    /// stream finishes; the sink only accumulates on cache misses, so a fully
    /// cache-resident query publishes zeros.
    pub fn flush_io(&self) {
        self.io_metrics.record_stats(self.io_stats.snapshot());
    }

    pub(crate) fn with_segment_tracking(mut self, segments: Arc<Mutex<BTreeSet<String>>>) -> Self {
        self.selected_segments = Some(segments);
        self
    }
}

impl MetricsCollector for IndexMetrics {
    fn record_scalar_index_evaluation(&self) {
        let evaluations = self.scalar_index_evaluations.get_or_init(|| {
            self.metrics
                .new_count(SCALAR_INDEX_EVALUATIONS_METRIC, self.partition)
        });
        evaluations.add(1);
    }

    fn records_index_segments(&self) -> bool {
        self.selected_segments.is_some()
    }

    fn record_index_segments(&self, segments: &[String]) {
        if let Some(selected) = &self.selected_segments {
            selected
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(segments.iter().cloned());
        }
    }
    fn record_timing(&self, stage: IndexTiming, duration: std::time::Duration) {
        self.timings[stage as usize].add_duration(duration);
    }

    fn record_parts_loaded(&self, num_shards: usize) {
        self.parts_loaded.add(num_shards);
    }
    fn record_index_loads(&self, num_indexes: usize) {
        self.indices_loaded.add(num_indexes);
    }
    fn record_comparisons(&self, num_comparisons: usize) {
        self.index_comparisons.add(num_comparisons);
    }
    fn record_index_cache_hits(&self, num_hits: usize) {
        self.index_cache_hits.add(num_hits);
    }
    fn record_index_cache_misses(&self, num_misses: usize) {
        self.index_cache_misses.add(num_misses);
    }
    fn io_stats(&self) -> Option<IoStats> {
        Some(self.io_stats.clone())
    }
    fn read_budget(&self) -> Option<BudgetReader> {
        // A fresh reader holds nothing, so a load never waits behind memory
        // its own query's other loads hold.
        self.read_budget.as_ref().map(BudgetReader::sibling)
    }
}

/// Minimum estimated row width, matching DataFusion's default collect thresholds:
/// 1 MiB / 128 Ki rows = 8 bytes per row. DataFusion uses the byte threshold instead
/// of the row threshold whenever a byte estimate is available. This floor keeps
/// narrow schemas from admitting more rows than the default row threshold allows.
///
/// Custom threshold ratios can break that agreement. This is a planning estimate,
/// not a bound on runtime memory, which also includes allocation and join overhead.
const MIN_BYTES_PER_ROW: f64 = 8.0;

/// Whether the columns a node emits include a materialized blob payload.
///
/// A payload has no schema-determined width and is not bounded by the row count,
/// so a node carrying one reports no size at all.
///
/// Decided from what the node emits, matched against the dataset's own fields,
/// because the public output schema strips the blob marker and a projection's blob
/// mode describes what it fetches rather than what it carries. Descriptors remain
/// eligible for estimation, including a seeded width for any URI field.
fn carries_blob_payload(emitted: &arrow_schema::Fields, dataset: &[LanceField]) -> bool {
    // Nothing in the dataset is a blob, so nothing emitted can be carrying one.
    if !dataset.iter().any(holds_a_blob) {
        return false;
    }
    emitted.iter().any(
        |field| match dataset.iter().find(|f| f.name == *field.name()) {
            Some(lance) => carried(field.data_type(), lance),
            // An alias does not carry the blob marker, so a name the dataset does not
            // know could be any of its blob columns. Treat binary as a payload.
            None => holds_binary(field.data_type()),
        },
    )
}

/// Whether `lance` or any of its children is a blob field.
fn holds_a_blob(lance: &LanceField) -> bool {
    lance.is_blob() || lance.children.iter().any(holds_a_blob)
}

/// Whether `emitted` is, or nests, a binary payload.
fn holds_binary(emitted: &DataType) -> bool {
    match emitted {
        DataType::Binary | DataType::LargeBinary => true,
        DataType::Struct(children) => children.iter().any(|f| holds_binary(f.data_type())),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::FixedSizeList(child, _) => holds_binary(child.data_type()),
        DataType::Map(entries, _) => holds_binary(entries.data_type()),
        _ => false,
    }
}

/// Whether `emitted` holds a blob payload described by `lance`, at any nesting.
fn carried(emitted: &DataType, lance: &LanceField) -> bool {
    match emitted {
        DataType::Binary | DataType::LargeBinary => lance.is_blob(),
        DataType::Struct(children) => carries_blob_payload(children, &lance.children),
        // A list's payload is its child's. The dataset field nests the same way, so
        // the child is matched positionally rather than by name.
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::FixedSizeList(child, _) => lance
            .children
            .first()
            .is_some_and(|lance_child| carried(child.data_type(), lance_child)),
        DataType::Map(entries, _) => lance
            .children
            .first()
            .is_some_and(|lance_child| carried(entries.data_type(), lance_child)),
        _ => false,
    }
}

/// The average list length [`estimate_bytes_per_row`] assumes when it sizes a
/// list's values. Mirrored here so a list's child buffers are counted as many
/// times as its values are.
const ASSUMED_LIST_LENGTH: f64 = 5.0;

#[derive(Clone, Copy)]
enum DictionarySizing {
    /// Cold dictionaries have unknown shared value size; measured ones report
    /// `get_array_memory_size` (keys plus shared values).
    SharedValues,
    /// Count only dictionary keys, even after a scan has cached `get_array_memory_size`.
    KeysOnly,
}

impl DictionarySizing {
    fn width(self, key: &DataType) -> Option<f64> {
        match self {
            Self::SharedValues => None,
            Self::KeysOnly => key.primitive_width().map(|bytes| bytes as f64),
        }
    }
}

/// Values per row using the decoder's seeds for variable-sized containers.
fn seeded_value_bytes_per_row(data_type: &DataType, dictionary: DictionarySizing) -> Option<f64> {
    match data_type {
        DataType::Dictionary(key, _) => dictionary.width(key),
        DataType::List(child) | DataType::LargeList(child) => {
            Some(ASSUMED_LIST_LENGTH * seeded_value_bytes_per_row(child.data_type(), dictionary)?)
        }
        DataType::FixedSizeList(child, dim) => {
            Some(*dim as f64 * seeded_value_bytes_per_row(child.data_type(), dictionary)?)
        }
        DataType::Map(entries, _) => {
            Some(ASSUMED_LIST_LENGTH * seeded_value_bytes_per_row(entries.data_type(), dictionary)?)
        }
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| seeded_value_bytes_per_row(field.data_type(), dictionary))
            .sum(),
        other => Some(estimate_bytes_per_row(other)),
    }
}

/// Bytes per row of the Arrow buffers that hold no values: validity bitmaps and
/// offsets. [`seeded_value_bytes_per_row`] covers the values, so the two are summed.
///
/// Allocation padding and per-array object size are omitted; the schema describes
/// neither buffer capacities nor batch counts.
fn arrow_overhead_bytes_per_row(field: &arrow_schema::Field) -> f64 {
    let validity = if field.is_nullable() { 1.0 / 8.0 } else { 0.0 };
    // Variable-width types carry `n + 1` offsets; the extra one is a per-batch
    // constant this ignores.
    let buffers = match field.data_type() {
        DataType::Utf8 | DataType::Binary => 4.0,
        DataType::LargeUtf8 | DataType::LargeBinary => 8.0,
        DataType::List(child) => 4.0 + ASSUMED_LIST_LENGTH * arrow_overhead_bytes_per_row(child),
        DataType::Map(entries, _) => {
            4.0 + ASSUMED_LIST_LENGTH * arrow_overhead_bytes_per_row(entries)
        }
        DataType::LargeList(child) => {
            8.0 + ASSUMED_LIST_LENGTH * arrow_overhead_bytes_per_row(child)
        }
        DataType::FixedSizeList(child, dim) => *dim as f64 * arrow_overhead_bytes_per_row(child),
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| arrow_overhead_bytes_per_row(field))
            .sum(),
        // Keys are already charged; the shared dictionary values are omitted.
        DataType::Dictionary(_, _) => 0.0,
        _ => 0.0,
    };
    validity + buffers
}

/// Whether every leaf under `data_type` has a width the schema fixes.
pub(crate) fn schema_fixes_width(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null | DataType::Boolean => true,
        DataType::Struct(fields) => fields.iter().all(|f| schema_fixes_width(f.data_type())),
        DataType::FixedSizeList(child, _) => schema_fixes_width(child.data_type()),
        DataType::Dictionary(_, _) => false,
        other => other
            .byte_width_opt()
            .or_else(|| other.primitive_width())
            .is_some(),
    }
}

/// Whether `data_type` contains a dictionary leaf whose shared values buffer is
/// counted in `get_array_memory_size` and cannot be shrunk by splitting rows.
pub(crate) fn contains_dictionary(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(_, _) => true,
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _) => contains_dictionary(child.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| contains_dictionary(f.data_type())),
        _ => false,
    }
}

/// Estimated Arrow bytes per row of one field.
///
/// Uses schema widths for fixed-size values and assumes a validity bitmap for
/// nullable fields. Allocation padding and per-batch overhead are omitted.
/// Variable-width values use a width a scan measured, and decoder seeds otherwise.
fn arrow_bytes_per_row(
    field: &arrow_schema::Field,
    measured: &MeasuredWidths,
    dictionary: DictionarySizing,
) -> Option<f64> {
    // A `NullArray` is a row count and nothing else: no values buffer and no
    // validity bitmap whatever the field's nullability says.
    if matches!(field.data_type(), DataType::Null) {
        return Some(0.0);
    }
    // A measurement covers the whole column, nested children included, and those
    // children were never cached under their own identities. Take it wherever the
    // schema leaves a leaf unbounded, except under `KeysOnly` where a cached
    // measurement includes shared dictionary values that row splitting cannot shrink.
    let use_measured = !schema_fixes_width(field.data_type())
        && !(matches!(dictionary, DictionarySizing::KeysOnly)
            && contains_dictionary(field.data_type()));
    if use_measured && let Some(width) = measured.get(field) {
        return Some(width);
    }
    let validity = if field.is_nullable() { 1.0 / 8.0 } else { 0.0 };
    match field.data_type() {
        DataType::Boolean => Some(validity + 1.0 / 8.0),
        DataType::Struct(fields) => Some(
            validity
                + fields
                    .iter()
                    .map(|field| arrow_bytes_per_row(field, measured, dictionary))
                    .sum::<Option<f64>>()?,
        ),
        // Fixed-size lists store child values without an offset buffer.
        DataType::FixedSizeList(child, dim) => {
            Some(validity + *dim as f64 * arrow_bytes_per_row(child, measured, dictionary)?)
        }
        // An observed width (when `SharedValues` is active) already returned above.
        DataType::Dictionary(key, _) => dictionary.width(key).map(|width| validity + width),
        // Arrow covers fixed-width types missing from `byte_width_opt`.
        other => match other.byte_width_opt().or_else(|| other.primitive_width()) {
            Some(width) => Some(validity + width as f64),
            // The schema is silent here. A width a scan measured beats the seed;
            // `arrow_overhead_bytes_per_row` carries the validity term for both.
            None => use_measured
                .then(|| measured.get(field))
                .flatten()
                .or_else(|| {
                    Some(
                        seeded_value_bytes_per_row(other, dictionary)?
                            + arrow_overhead_bytes_per_row(field),
                    )
                }),
        },
    }
}

/// Estimated Arrow bytes per row, floored at [`MIN_BYTES_PER_ROW`].
///
/// Returns `None` for a carried blob payload or a nonpositive estimated width.
/// Uses schema widths where available, a width a scan measured where not, and
/// decoder seeds otherwise.
pub(crate) fn estimated_bytes_per_row(
    schema: &arrow_schema::Schema,
    dataset_schema: &LanceSchema,
    measured: &MeasuredWidths,
) -> Option<f64> {
    projection_width(
        schema,
        dataset_schema,
        measured,
        DictionarySizing::SharedValues,
    )
}

/// For automatic batching, dictionary values are shared across rows even after a
/// scan caches `get_array_memory_size`. Use key widths for dictionary columns and
/// measured widths (when available) for the rest of the projection. A materialized
/// blob still requires the byte target regardless of size.
pub(crate) fn estimated_batching_bytes_per_row(
    schema: &arrow_schema::Schema,
    dataset_schema: &LanceSchema,
    measured: &MeasuredWidths,
) -> Option<f64> {
    projection_width(schema, dataset_schema, measured, DictionarySizing::KeysOnly)
}

/// A decoded width estimate for an unaliased projection. Unknown columns, such
/// as materialized blob payloads, do not count toward admission. Their presence
/// does not erase the contribution of other projected columns.
pub(crate) fn estimated_projected_bytes_per_row(
    schema: &arrow_schema::Schema,
    dataset_schema: &LanceSchema,
    measured: &MeasuredWidths,
) -> f64 {
    schema
        .fields()
        .iter()
        .map(|field| {
            let dataset_field = dataset_schema
                .fields
                .iter()
                .find(|candidate| candidate.name == *field.name());
            known_arrow_bytes_per_row(field, dataset_field, Some(measured))
        })
        .sum()
}

fn known_arrow_bytes_per_row(
    field: &arrow_schema::Field,
    dataset_field: Option<&LanceField>,
    measured: Option<&MeasuredWidths>,
) -> f64 {
    let has_blob_payload = dataset_field.is_some_and(|f| carried(field.data_type(), f));
    if !has_blob_payload {
        // A cached width describes this top-level layout only. Use the shared
        // estimator with an empty cache for schema-based sizing of its children.
        let measured_width = measured
            .filter(|_| !schema_fixes_width(field.data_type()))
            .and_then(|widths| widths.get(field));
        if let Some(width) = measured_width.or_else(|| {
            arrow_bytes_per_row(
                field,
                &MeasuredWidths::default(),
                DictionarySizing::SharedValues,
            )
        }) {
            return width;
        }
    }

    // A whole struct can have an unknown width while its siblings still have
    // useful estimates. Cached widths apply only to full top-level layouts.
    match field.data_type() {
        DataType::Struct(children) => children
            .iter()
            .map(|child| {
                let dataset_child = dataset_field
                    .and_then(|field| field.children.iter().find(|f| f.name == *child.name()));
                known_arrow_bytes_per_row(child, dataset_child, None)
            })
            .sum(),
        DataType::FixedSizeList(child, length) => {
            *length as f64
                * known_arrow_bytes_per_row(
                    child,
                    dataset_field.and_then(|field| field.children.first()),
                    None,
                )
        }
        _ => 0.0,
    }
}

fn projection_width(
    schema: &arrow_schema::Schema,
    dataset_schema: &LanceSchema,
    measured: &MeasuredWidths,
    dictionary: DictionarySizing,
) -> Option<f64> {
    if carries_blob_payload(schema.fields(), &dataset_schema.fields) {
        return None;
    }
    let bytes_per_row: f64 = schema
        .fields()
        .iter()
        .map(|field| arrow_bytes_per_row(field, measured, dictionary))
        .sum::<Option<f64>>()?;
    if bytes_per_row <= 0.0 {
        return None;
    }
    Some(bytes_per_row.max(MIN_BYTES_PER_ROW))
}

/// A row count scaled by a width from [`estimated_bytes_per_row`], always inexact.
///
/// Returns `Absent` when either the row count or width is unavailable.
pub(crate) fn estimated_total_byte_size(
    num_rows: Precision<usize>,
    bytes_per_row: Option<f64>,
) -> Precision<usize> {
    let (Some(rows), Some(bytes_per_row)) = (num_rows.get_value(), bytes_per_row) else {
        return Precision::Absent;
    };
    // A float-to-int cast saturates at `usize::MAX` rather than wrapping, so a
    // huge row count degrades to an enormous estimate instead of a tiny one.
    Precision::Inexact((*rows as f64 * bytes_per_row).ceil() as usize)
}

#[cfg(test)]
mod tests {
    use super::LanceField;
    use super::LanceSchema;
    use super::MeasuredWidths;
    use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_META_KEY, BLOB_V2_EXT_NAME};

    use lance_index::metrics::{IndexTiming, LocalMetricsCollector, MetricsCollector};
    use std::ops::Bound;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{
        ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchReader, UInt64Array,
        cast::AsArray,
        record_batch,
        types::{UInt32Type, UInt64Type},
    };
    use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, SortOptions};
    use datafusion::common::NullEquality;
    use datafusion::common::stats::Precision;
    use datafusion::config::ConfigOptions;
    use datafusion::error::{DataFusionError, Result as DataFusionResult};
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion::{
        logical_expr::JoinType,
        physical_expr::expressions::Column,
        physical_plan::{
            ExecutionPlan, SendableRecordBatchStream, coalesce_partitions::CoalescePartitionsExec,
            joins::SortMergeJoinExec, stream::RecordBatchStreamAdapter,
        },
        scalar::ScalarValue,
    };
    use futures::{StreamExt, TryStreamExt, stream};
    use lance_core::{
        ROW_ID,
        utils::{futures::Capacity, tempfile::TempStrDir},
    };
    use lance_datafusion::exec::{LanceExecutionOptions, OneShotExec, execute_plan};
    use lance_datagen::{BatchCount, RowCount, array, gen_batch};
    use lance_index::{
        IndexType,
        scalar::{
            SargableQuery, ScalarIndexParams,
            expression::{ScalarIndexExpr, ScalarIndexSearch},
        },
    };
    use lance_io::{object_store::ObjectStoreParams, utils::tracking_store::IOTracker};
    use lance_select::result::IndexExprResultWireFormat;
    use lance_select::{RowAddrMask, RowAddrTreeMap, RowSetOps, result::IndexExprResult};
    use lance_table::io::deletion::relative_deletion_file_path;
    use roaring::RoaringBitmap;
    use rstest::rstest;

    use super::{
        FilteredRowIdsToPrefilter, InstrumentedChildInputStream, PreFilterSource, ReplayExec,
        SharedPreFilterExec, SharedPreFilterMaterialization, scalar_index_prefilter_row_ids,
        shared_prefilter_future, source_mask_future,
    };
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use crate::{
        Dataset,
        dataset::{ReadParams, WriteParams, builder::DatasetBuilder},
        index::DatasetIndexExt,
    };

    // A minimal non-stable-row-id dataset, purely to satisfy
    // `shared_prefilter_future`/`SelectionVectorToPrefilter`'s dataset
    // parameter in tests that don't otherwise need a real one — the
    // row-id -> row-address finalization it does is then a guaranteed no-op.
    async fn test_dataset() -> Arc<Dataset> {
        Arc::new(
            gen_batch()
                .col("i", array::step::<arrow_array::types::Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(1))
                .await
                .unwrap(),
        )
    }

    // A wrapped union has already applied its scope and produces row IDs
    // even when reading an untagged batch.
    #[tokio::test]
    async fn test_is_prefilter_union_sees_through_coalesce_wrapper() {
        use super::super::prefilter_union::PrefilterUnionExec;

        let dataset = test_dataset().await;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                ROW_ID,
                DataType::UInt64,
                false,
            )])),
            vec![Arc::new(UInt64Array::from_iter_values(0_u64..1))],
        )
        .unwrap();
        let scalar = Arc::new(OneShotExec::from_batch(batch.clone())) as Arc<dyn ExecutionPlan>;
        let union = Arc::new(PrefilterUnionExec::new(
            dataset,
            scalar,
            None,
            RoaringBitmap::new(),
            RoaringBitmap::new(),
            IndexExprResultWireFormat::default(),
        )) as Arc<dyn ExecutionPlan>;

        assert!(super::is_prefilter_union(&union));
        let wrapped =
            Arc::new(CoalescePartitionsExec::new(union.clone())) as Arc<dyn ExecutionPlan>;
        assert!(
            super::is_prefilter_union(&wrapped),
            "must see through a CoalescePartitionsExec wrapper"
        );

        let unrelated = Arc::new(OneShotExec::from_batch(batch)) as Arc<dyn ExecutionPlan>;
        assert!(!super::is_prefilter_union(&unrelated));
        let unrelated_wrapped =
            Arc::new(CoalescePartitionsExec::new(unrelated)) as Arc<dyn ExecutionPlan>;
        assert!(!super::is_prefilter_union(&unrelated_wrapped));
    }

    /// A shared index segment can list matches from fragments outside the
    /// scan's scope. Both prefilter paths must restrict the matches before
    /// resolving physical addresses to live stable row IDs.
    #[rstest]
    #[case::direct(false)]
    #[case::wrapped_stream(true)]
    #[tokio::test]
    async fn scoped_scalar_prefilter_reads_only_scoped_deletions(#[case] wrapped: bool) {
        let tmp = TempStrDir::default();
        let path = tmp.as_str();
        let prefix = if path.starts_with('/') { "" } else { "/" };
        let uri = format!("file-object-store://{prefix}{path}");
        let batch = record_batch!(("id", Int64, (0..12).collect::<Vec<_>>())).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset.delete("id IN (0, 5, 9)").await.unwrap();

        let io = Arc::new(IOTracker::default());
        let dataset = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_read_params(ReadParams {
                    store_options: Some(ObjectStoreParams {
                        object_store_wrapper: Some(io.clone()),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let fragment = &dataset.fragments()[1];
        let allowed_deletion =
            relative_deletion_file_path(fragment.id, fragment.deletion_file.as_ref().unwrap());

        let expression = |query: SargableQuery| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "id".into(),
                index_name: "id_idx".into(),
                index_type: "BTree".into(),
                query: Arc::new(query),
                needs_recheck: false,
                fragment_bitmap: None,
            })
        };
        let load = |expr| {
            let scalar: Arc<dyn ExecutionPlan> = Arc::new(
                super::ScalarIndexExec::new(
                    dataset.clone(),
                    expr,
                    IndexExprResultWireFormat::TwoMask,
                )
                .with_fragment_scope([1].into_iter().collect()),
            );
            let source = if wrapped {
                Arc::new(CoalescePartitionsExec::new(scalar)) as Arc<dyn ExecutionPlan>
            } else {
                scalar
            };
            scalar_index_prefilter_row_ids(
                source,
                0,
                Arc::new(TaskContext::default()),
                dataset.clone(),
            )
        };

        // One shared BTree segment contains all fragments, including addresses
        // for rows deleted after indexing. Only fragment 1 is in scope.
        io.incremental_stats();
        let prefilter = load(expression(SargableQuery::Range(
            Bound::Included(ScalarValue::Int64(Some(0))),
            Bound::Included(ScalarValue::Int64(Some(11))),
        )))
        .await
        .unwrap();
        // Fragment 1 holds rows 4..8 with id=5 deleted, so only its live
        // stable ids survive the conversion.
        assert_eq!(
            *prefilter,
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([4, 6, 7]))
        );

        let reads = io.incremental_stats();
        let deletion_reads = reads
            .requests
            .iter()
            .filter(|request| request.path.as_ref().contains("/_deletions/"))
            .collect::<Vec<_>>();
        assert!(!deletion_reads.is_empty());
        assert!(
            deletion_reads
                .iter()
                .all(|request| request.path.as_ref().ends_with(allowed_deletion.as_str())),
            "scoped prefilter read another fragment's deletion file: {deletion_reads:?}"
        );
        // A block list's exclusions stay effective even outside the scope.
        let negated = ScalarIndexExpr::Not(Box::new(expression(SargableQuery::IsIn(Arc::new(
            arrow_array::Int64Array::from(vec![2, 4, 10]),
        )))));
        let blocked = load(negated.clone()).await.unwrap();
        assert_eq!(
            *blocked,
            RowAddrMask::BlockList([2, 4, 10].into_iter().collect())
        );

        // A positive sibling can also change exclusions outside the scope.
        let include_two = expression(SargableQuery::Equals(ScalarValue::Int64(Some(2))));
        let blocked = load(ScalarIndexExpr::Or(
            Box::new(negated),
            Box::new(include_two),
        ))
        .await
        .unwrap();
        assert_eq!(
            *blocked,
            RowAddrMask::BlockList([4, 10].into_iter().collect())
        );
    }

    #[test]
    fn test_index_stage_timings() {
        let metrics = ExecutionPlanMetricsSet::new();
        let collector = super::IndexMetrics::new(&metrics, 0);
        let local = LocalMetricsCollector::default();
        for stage in IndexTiming::ALL {
            local.record_timing(stage, Duration::from_nanos(7));
            collector
                .clone()
                .record_timing(stage, Duration::from_nanos(11));
        }
        local.dump_into(&collector);
        for stage in IndexTiming::ALL {
            assert_eq!(
                metrics
                    .clone_inner()
                    .sum_by_name(stage.name())
                    .unwrap()
                    .as_usize(),
                18
            );
        }
    }

    fn identity_plan(columns: &[&str]) -> Arc<dyn ExecutionPlan> {
        let batch = RecordBatch::try_from_iter(columns.iter().map(|column| {
            (
                *column,
                Arc::new(UInt64Array::from(vec![1_u64, 2])) as ArrayRef,
            )
        }))
        .unwrap();
        Arc::new(OneShotExec::from_batch(batch))
    }

    #[rstest::rstest]
    #[case::row_ids(&[ROW_ID], lance_select::MaskDomain::RowId)]
    #[case::row_addrs(&[lance_core::ROW_ADDR], lance_select::MaskDomain::RowAddress)]
    // A scan that projects both identifies its rows by address.
    #[case::both(&[ROW_ID, lance_core::ROW_ADDR], lance_select::MaskDomain::RowAddress)]
    fn filtered_rows_takes_its_domain_from_the_identity_column(
        #[case] columns: &[&str],
        #[case] domain: lance_select::MaskDomain,
    ) {
        let rows = super::FilteredRows::try_new(identity_plan(columns)).unwrap();
        assert_eq!(rows.domain(), domain);
    }

    #[test]
    fn filtered_rows_rejects_a_plan_without_an_identity_column() {
        let error = super::FilteredRows::try_new(identity_plan(&["x"])).unwrap_err();
        assert!(error.to_string().contains("_rowaddr"), "{error}");
        // Replacing a filtered scan's plan validates the replacement too.
        let source = PreFilterSource::filtered_rows(identity_plan(&[ROW_ID])).unwrap();
        assert!(source.with_execution_plan(identity_plan(&["x"])).is_err());
    }

    #[test]
    #[allow(deprecated)]
    fn deprecated_filtered_row_ids_is_read_as_filtered_rows() {
        let source = PreFilterSource::FilteredRowIds(identity_plan(&[lance_core::ROW_ADDR]));
        let PreFilterSource::FilteredRows(rows) = source.normalized().unwrap() else {
            panic!("expected FilteredRows");
        };
        assert_eq!(rows.domain(), lance_select::MaskDomain::RowAddress);
        // A plan replacement, as in `with_new_children`, upgrades it as well.
        let replaced = source
            .with_execution_plan(identity_plan(&[ROW_ID]))
            .unwrap();
        let PreFilterSource::FilteredRows(rows) = replaced else {
            panic!("expected FilteredRows");
        };
        assert_eq!(rows.domain(), lance_select::MaskDomain::RowId);
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn deprecated_filtered_row_ids_loads_in_its_scan_domain() {
        let source = PreFilterSource::FilteredRowIds(identity_plan(&[lance_core::ROW_ADDR]));
        let (future, _) = source_mask_future(
            Arc::new(datafusion::execution::TaskContext::default()),
            0,
            &source,
            false,
            &ExecutionPlanMetricsSet::new(),
            test_dataset().await,
        )
        .unwrap();
        let loaded = future.unwrap().await.unwrap().mask;
        assert_eq!(loaded.domain, lance_select::MaskDomain::RowAddress);
        assert!(loaded.mask.selected(1) && loaded.mask.selected(2));
    }

    #[rstest::rstest]
    #[case::row_ids(ROW_ID, lance_select::MaskDomain::RowId)]
    #[case::row_addrs(lance_core::ROW_ADDR, lance_select::MaskDomain::RowAddress)]
    #[tokio::test]
    async fn test_row_id_prefilter_metrics(
        #[case] column: &str,
        #[case] domain: lance_select::MaskDomain,
    ) {
        let batch = RecordBatch::try_from_iter(vec![(
            column,
            Arc::new(UInt64Array::from(vec![Some(1), None, Some(2), Some(1)])) as ArrayRef,
        )])
        .unwrap();
        // The scan's domain is the one of the identity column it projects.
        let rows = super::FilteredRows::try_new(Arc::new(OneShotExec::from_batch(batch))).unwrap();
        assert_eq!(rows.domain(), domain);
        let stream = rows
            .plan()
            .execute(0, Arc::new(datafusion::execution::TaskContext::default()))
            .unwrap();
        let metrics = ExecutionPlanMetricsSet::new();
        let loader =
            FilteredRowIdsToPrefilter::new(stream, rows.domain()).with_metrics(&metrics, 0);
        let super::DomainMask {
            mask,
            domain: loaded,
        } = loader.load().await.unwrap();
        // The mask is tagged with the scan's domain.
        assert_eq!(loaded, domain);
        assert_eq!(mask.max_len(), Some(2));
        assert!(mask.selected(1));
        assert!(!mask.selected(3));
        let collected = metrics.clone_inner();
        for (name, expected) in [
            ("prefilter_loads", 1),
            ("prefilter_input_rows", 3),
            ("prefilter_input_batches", 1),
            ("prefilter_row_ids", 2),
        ] {
            assert_eq!(collected.sum_by_name(name).unwrap().as_usize(), expected);
        }
        for name in [
            "prefilter_load_time",
            "prefilter_input_time",
            "prefilter_build_time",
        ] {
            assert!(collected.sum_by_name(name).unwrap().as_usize() > 0);
        }
    }

    #[rstest]
    #[case::two_mask(IndexExprResultWireFormat::TwoMask)]
    #[case::legacy_three_variant(IndexExprResultWireFormat::ThreeVariant)]
    #[tokio::test]
    async fn scalar_prefilter_unknown_plan_preserves_upper(
        #[case] wire_format: IndexExprResultWireFormat,
    ) {
        let dataset = test_dataset().await;
        let allowed = || RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(1_u64..4));
        let definite = || RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([2_u64]));
        for result in [
            IndexExprResult::exact(allowed()),
            IndexExprResult::at_least(definite()),
            IndexExprResult::new(definite(), allowed()),
        ] {
            let batch = result
                .serialize(&RoaringBitmap::from_iter([0]), wire_format)
                .unwrap();
            let expected = result.upper;
            // This unknown physical node must execute its stream. In particular,
            // legacy refined results decode as AtMost(upper), not lower.
            let source: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(batch));
            let actual = scalar_index_prefilter_row_ids(
                source,
                0,
                Arc::new(TaskContext::default()),
                dataset.clone(),
            )
            .await
            .unwrap();
            assert_eq!(*actual, expected);
        }
    }

    fn prefilter_source(is_scalar_index_query: bool, is_empty: bool) -> PreFilterSource {
        let mask = if is_empty {
            RowAddrMask::allow_nothing()
        } else {
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0_u64..4))
        };
        let batch = if is_scalar_index_query {
            IndexExprResult::exact(mask)
                .serialize(
                    &RoaringBitmap::from_iter([0_u32]),
                    IndexExprResultWireFormat::TwoMask,
                )
                .unwrap()
        } else {
            let row_ids = if is_empty {
                UInt64Array::from(Vec::<u64>::new())
            } else {
                UInt64Array::from_iter_values(0_u64..4)
            };
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    ROW_ID,
                    DataType::UInt64,
                    false,
                )])),
                vec![Arc::new(row_ids)],
            )
            .unwrap()
        };
        // A duplicate source execution fails, so successful concurrent
        // materialization verifies sharing without production metrics.
        let source = Arc::new(OneShotExec::from_batch(batch));
        if is_scalar_index_query {
            PreFilterSource::ScalarIndexQuery(source)
        } else {
            PreFilterSource::filtered_rows(source).unwrap()
        }
    }

    fn shared_materialization(source: &PreFilterSource) -> Arc<SharedPreFilterMaterialization> {
        source
            .execution_plan()
            .and_then(|source| source.downcast_ref::<SharedPreFilterExec>())
            .expect("expected a shared prefilter source")
            .materialization
            .clone()
    }

    fn shared_source(source: &PreFilterSource) -> Arc<dyn ExecutionPlan> {
        source
            .execution_plan()
            .and_then(|source| source.downcast_ref::<SharedPreFilterExec>())
            .expect("expected a shared prefilter source")
            .source
            .clone()
    }

    #[rstest]
    #[case::two_fields(2)]
    #[case::four_fields(4)]
    #[case::eight_fields(8)]
    #[tokio::test]
    async fn shared_multimatch_prefilter_materializes_once(
        #[case] field_count: usize,
        #[values(false, true)] is_scalar_index_query: bool,
        #[values(false, true)] is_empty: bool,
    ) {
        let shared_sources =
            prefilter_source(is_scalar_index_query, is_empty).shared_for_consumers(field_count);
        assert_eq!(
            shared_sources
                .iter()
                .filter(|source| source.execution_plan().is_some())
                .count(),
            field_count,
            "every field must declare its shared source dependency"
        );
        let context = Arc::new(datafusion::execution::TaskContext::default());
        let dataset = test_dataset().await;
        let masks = futures::future::try_join_all(shared_sources.iter().map(|source| {
            shared_prefilter_future(
                shared_materialization(source),
                shared_source(source),
                (!is_scalar_index_query).then_some(lance_select::MaskDomain::RowId),
                context.clone(),
                0,
                dataset.clone(),
            )
        }))
        .await
        .unwrap();

        assert!(
            masks
                .windows(2)
                .all(|pair| Arc::ptr_eq(&pair[0].0.mask, &pair[1].0.mask))
        );
        assert_eq!(masks[0].0.mask.allow_list().unwrap().is_empty(), is_empty);
    }

    #[test]
    fn no_filter_and_single_field_do_not_install_sharing() {
        let no_filter = PreFilterSource::None.shared_for_consumers(8);
        assert!(
            no_filter
                .iter()
                .all(|source| matches!(source, PreFilterSource::None))
        );

        let single = prefilter_source(false, false).shared_for_consumers(1);
        assert!(matches!(
            single.as_slice(),
            [PreFilterSource::FilteredRows(_)]
        ));
    }

    #[test]
    fn nested_compound_keeps_parent_sharing() {
        let parent = prefilter_source(false, false).shared_for_consumers(2);
        let parent_source = parent[0].execution_plan().unwrap();
        let nested = parent[0].shared_for_consumers(3);
        assert_eq!(nested.len(), 3);
        // Wrapping again would execute the parent's shared node as a source.
        assert!(nested.iter().all(|source| {
            matches!(source, PreFilterSource::FilteredRows(_))
                && Arc::ptr_eq(source.execution_plan().unwrap(), parent_source)
        }));
    }

    #[tokio::test]
    async fn shared_multimatch_prefilter_caches_source_error() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            ROW_ID,
            DataType::UInt64,
            false,
        )]));
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Err(DataFusionError::Execution(
                "shared prefilter failure".to_string(),
            ))]),
        ));
        let source = PreFilterSource::filtered_rows(Arc::new(OneShotExec::new(stream))).unwrap();
        let shared_sources = source.shared_for_consumers(2);
        let context = Arc::new(datafusion::execution::TaskContext::default());
        let dataset = test_dataset().await;
        let left = shared_prefilter_future(
            shared_materialization(&shared_sources[0]),
            shared_source(&shared_sources[0]),
            Some(lance_select::MaskDomain::RowId),
            context.clone(),
            0,
            dataset.clone(),
        );
        let right = shared_prefilter_future(
            shared_materialization(&shared_sources[1]),
            shared_source(&shared_sources[1]),
            Some(lance_select::MaskDomain::RowId),
            context,
            0,
            dataset,
        );
        let (left, right) = tokio::join!(left, right);

        assert!(
            left.unwrap_err()
                .to_string()
                .contains("shared prefilter failure")
        );
        assert!(
            right
                .unwrap_err()
                .to_string()
                .contains("shared prefilter failure")
        );
    }

    #[tokio::test]
    async fn shared_multimatch_prefilter_survives_waiter_cancellation() {
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                ROW_ID,
                DataType::UInt64,
                false,
            )])),
            vec![Arc::new(UInt64Array::from_iter_values(0_u64..4))],
        )
        .unwrap();
        let schema = batch.schema();
        let (started, has_started) = tokio::sync::oneshot::channel::<()>();
        let (release, wait) = tokio::sync::oneshot::channel::<()>();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move {
                started.send(()).map_err(|_| {
                    DataFusionError::Execution(
                        "shared prefilter startup receiver dropped".to_string(),
                    )
                })?;
                wait.await.map_err(|error| {
                    DataFusionError::Execution(format!(
                        "shared prefilter release sender dropped: {error}"
                    ))
                })?;
                Ok(batch)
            }),
        ));
        let source = PreFilterSource::filtered_rows(Arc::new(OneShotExec::new(stream))).unwrap();
        let shared_sources = source.shared_for_consumers(2);
        let materialization = shared_materialization(&shared_sources[0]);
        let context = Arc::new(datafusion::execution::TaskContext::default());
        let dataset = test_dataset().await;
        let first = tokio::spawn(shared_prefilter_future(
            materialization.clone(),
            shared_source(&shared_sources[0]),
            Some(lance_select::MaskDomain::RowId),
            context.clone(),
            0,
            dataset.clone(),
        ));
        tokio::time::timeout(std::time::Duration::from_secs(5), has_started)
            .await
            .expect("shared prefilter source should start")
            .expect("shared prefilter startup sender should remain alive");
        let second = tokio::spawn(shared_prefilter_future(
            materialization.clone(),
            shared_source(&shared_sources[1]),
            Some(lance_select::MaskDomain::RowId),
            context,
            0,
            dataset,
        ));
        loop {
            let waiters = materialization
                .queries
                .lock()
                .unwrap()
                .values()
                .map(|entry| entry.waiters)
                .sum::<usize>();
            if waiters == 2 {
                break;
            }
            tokio::task::yield_now().await;
        }
        first.abort();
        release.send(()).unwrap();
        let mask = tokio::time::timeout(std::time::Duration::from_secs(5), second)
            .await
            .expect("replacement waiter should resume the shared source")
            .unwrap()
            .unwrap();
        assert_eq!(mask.0.mask.allow_list().unwrap().len(), Some(4));
    }

    #[tokio::test]
    async fn shared_multimatch_prefilter_drops_fully_canceled_query() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            ROW_ID,
            DataType::UInt64,
            false,
        )]));
        let (started, has_started) = tokio::sync::oneshot::channel::<()>();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(async move {
                started.send(()).map_err(|_| {
                    DataFusionError::Execution(
                        "shared prefilter startup receiver dropped".to_string(),
                    )
                })?;
                std::future::pending::<DataFusionResult<RecordBatch>>().await
            }),
        ));
        let source = PreFilterSource::filtered_rows(Arc::new(OneShotExec::new(stream))).unwrap();
        let shared_sources = source.shared_for_consumers(2);
        let materialization = shared_materialization(&shared_sources[0]);
        let waiter = tokio::spawn(shared_prefilter_future(
            materialization.clone(),
            shared_source(&shared_sources[0]),
            Some(lance_select::MaskDomain::RowId),
            Arc::new(datafusion::execution::TaskContext::default()),
            0,
            test_dataset().await,
        ));
        tokio::time::timeout(std::time::Duration::from_secs(5), has_started)
            .await
            .expect("shared prefilter source should start")
            .expect("shared prefilter startup sender should remain alive");
        waiter.abort();
        assert!(waiter.await.unwrap_err().is_cancelled());
        assert!(materialization.queries.lock().unwrap().is_empty());
    }

    /// A row-id prefilter source whose first execution fails, like a transient
    /// object store error.
    #[derive(Debug)]
    struct FlakyRowIdSource {
        schema: SchemaRef,
        executions: AtomicUsize,
    }

    impl PartitionStream for FlakyRowIdSource {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
            let batch = if self.executions.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(DataFusionError::Execution(
                    "transient prefilter failure".to_string(),
                ))
            } else {
                RecordBatch::try_new(
                    self.schema.clone(),
                    vec![Arc::new(UInt64Array::from_iter_values(0_u64..4))],
                )
                .map_err(DataFusionError::from)
            };
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                stream::iter([batch]),
            ))
        }
    }

    /// Stands in for the FTS leaves of one MultiMatch: every execution loads
    /// each field's prefilter under the task context it executes with and
    /// reports how many rows the mask allows.
    #[derive(Debug)]
    struct MultiMatchPrefilterConsumer {
        field_sources: Vec<PreFilterSource>,
        schema: SchemaRef,
        dataset: Arc<Dataset>,
    }

    impl PartitionStream for MultiMatchPrefilterConsumer {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
            let masks = self
                .field_sources
                .iter()
                .map(|source| {
                    source_mask_future(
                        ctx.clone(),
                        0,
                        source,
                        false,
                        &ExecutionPlanMetricsSet::new(),
                        self.dataset.clone(),
                    )
                    .map(|(mask, _)| mask.expect("a filtered MultiMatch field loads a prefilter"))
                })
                .collect::<lance_core::Result<Vec<_>>>();
            let schema = self.schema.clone();
            let batch = async move {
                let masks = futures::future::try_join_all(masks?).await?;
                let allowed_rows = masks[0].mask.mask.allow_list().and_then(|rows| rows.len());
                RecordBatch::try_new(
                    schema,
                    vec![Arc::new(UInt64Array::from(vec![allowed_rows]))],
                )
                .map_err(DataFusionError::from)
            };
            Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                stream::once(batch),
            ))
        }
    }

    #[tokio::test]
    async fn shared_multimatch_prefilter_reruns_source_for_each_execution() {
        let row_id_schema = Arc::new(Schema::new(vec![Field::new(
            ROW_ID,
            DataType::UInt64,
            false,
        )]));
        let source = Arc::new(FlakyRowIdSource {
            schema: row_id_schema.clone(),
            executions: AtomicUsize::new(0),
        });
        let source_plan = StreamingTableExec::try_new(
            row_id_schema,
            vec![source.clone() as Arc<dyn PartitionStream>],
            None,
            [],
            false,
            None,
        )
        .unwrap();
        let field_sources = PreFilterSource::filtered_rows(Arc::new(source_plan))
            .unwrap()
            .shared_for_consumers(2);
        let output_schema = Arc::new(Schema::new(vec![Field::new(
            "allowed_rows",
            DataType::UInt64,
            true,
        )]));
        let dataset = Arc::new(
            gen_batch()
                .col("i", array::step::<arrow_array::types::Int32Type>())
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(1))
                .await
                .unwrap(),
        );
        let consumer = Arc::new(MultiMatchPrefilterConsumer {
            field_sources,
            schema: output_schema.clone(),
            dataset,
        });
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            StreamingTableExec::try_new(
                output_schema,
                vec![consumer as Arc<dyn PartitionStream>],
                None,
                [],
                false,
                None,
            )
            .unwrap(),
        );

        // A reused plan must load its prefilter again on every execution
        // instead of replaying the failure of an earlier one.
        let failure = execute_plan(plan.clone(), LanceExecutionOptions::default())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            failure.to_string().contains("transient prefilter failure"),
            "{failure}"
        );
        let batches = execute_plan(plan, LanceExecutionOptions::default())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            batches[0]["allowed_rows"].as_primitive::<UInt64Type>(),
            &UInt64Array::from(vec![4])
        );
        // Both fields of one execution still share a single source execution.
        assert_eq!(source.executions.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn instrumented_child_input_stream_excludes_child_poll_time() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Poll;
        use std::time::Duration;

        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::physical_plan::SendableRecordBatchStream;
        use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
        let n_batches: usize = 3;
        let child_delay = Duration::from_millis(150);

        let counter = Arc::new(AtomicUsize::new(0));
        let s = schema.clone();
        let child = futures::stream::poll_fn(move |_cx| {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n >= n_batches {
                return Poll::Ready(None);
            }
            std::thread::sleep(child_delay);
            let batch = arrow_array::RecordBatch::try_new(
                s.clone(),
                vec![Arc::new(Int32Array::from(vec![n as i32]))],
            )
            .unwrap();
            Poll::Ready(Some(Ok(batch)))
        });
        let child: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema.clone(), child));

        let metrics = ExecutionPlanMetricsSet::new();
        let stream = InstrumentedChildInputStream::new(
            child,
            schema,
            move |batch| async move { Ok(batch) },
            1,
            0,
            &metrics,
        );

        let batches: Vec<_> = stream.try_collect().await.unwrap();
        assert_eq!(batches.len(), n_batches);

        let elapsed_ns = metrics
            .clone_inner()
            .elapsed_compute()
            .expect("elapsed_compute should be recorded");
        let elapsed = Duration::from_nanos(elapsed_ns as u64);

        // The transform is immediate, so `elapsed_compute` should stay well
        // below even one child poll delay. A version that double-counts child
        // input time would include roughly `child_delay * n_batches`.
        let upper = child_delay;
        assert!(
            elapsed < upper,
            "elapsed_compute={:?} >= {:?}; child input time was double-counted",
            elapsed,
            upper,
        );
    }

    #[tokio::test]
    async fn instrumented_child_input_stream_propagates_child_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Poll;

        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::error::DataFusionError;
        use datafusion::physical_plan::SendableRecordBatchStream;
        use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
        let s = schema.clone();
        let step = Arc::new(AtomicUsize::new(0));
        // Yield one OK batch, then an Err, then None.
        let child = futures::stream::poll_fn(move |_cx| {
            let n = step.fetch_add(1, Ordering::SeqCst);
            match n {
                0 => {
                    let batch = arrow_array::RecordBatch::try_new(
                        s.clone(),
                        vec![Arc::new(Int32Array::from(vec![1]))],
                    )
                    .unwrap();
                    Poll::Ready(Some(Ok(batch)))
                }
                1 => Poll::Ready(Some(Err(DataFusionError::Execution("boom".into())))),
                _ => Poll::Ready(None),
            }
        });
        let child: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema.clone(), child));

        let metrics = ExecutionPlanMetricsSet::new();
        let stream = InstrumentedChildInputStream::new(
            child,
            schema,
            move |batch| async move { Ok(batch) },
            1,
            0,
            &metrics,
        );

        let mut stream = Box::pin(stream);
        let first = stream.next().await.expect("first item present");
        assert!(first.is_ok(), "expected first batch ok, got {:?}", first);

        let second = stream.next().await.expect("error item present");
        let err = second.expect_err("expected propagated error");
        assert!(err.to_string().contains("boom"), "got {}", err);
    }

    #[tokio::test]
    async fn test_replay() {
        let data = lance_datagen::gen_batch()
            .col("x", array::step::<UInt32Type>())
            .into_reader_rows(RowCount::from(1024), BatchCount::from(16));
        let schema = data.schema();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(data).map_err(datafusion::error::DataFusionError::from),
        ));

        let input = Arc::new(OneShotExec::new(data));
        let shared = Arc::new(ReplayExec::new(Capacity::Bounded(4), input));

        let joined = Arc::new(
            SortMergeJoinExec::try_new(
                shared.clone(),
                shared,
                vec![(Arc::new(Column::new("x", 0)), Arc::new(Column::new("x", 0)))],
                None,
                JoinType::Inner,
                vec![SortOptions::default()],
                NullEquality::NullEqualsNull,
            )
            .unwrap(),
        );

        let mut join_stream = joined
            .execute(0, Arc::new(datafusion::execution::TaskContext::default()))
            .unwrap();

        while let Some(batch) = join_stream.next().await {
            // We don't test much here but shouldn't really need to.  The join and stream sharing
            // are tested on their own.  We just need to make sure they get hooked up correctly
            assert_eq!(batch.unwrap().num_columns(), 2);
        }
    }

    /// Verify that a typed error survives both consumers of a `ReplayExec`.
    #[tokio::test]
    async fn test_replay_preserves_typed_error() {
        use datafusion::error::DataFusionError;
        use datafusion::physical_plan::SendableRecordBatchStream;

        // A marker type that we will look for in the source chain.
        #[derive(Debug)]
        struct MarkerError;
        impl std::fmt::Display for MarkerError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "marker error")
            }
        }
        impl std::error::Error for MarkerError {}

        let schema = Arc::new(arrow_schema::Schema::empty());

        // Build a stream that immediately yields a typed external DataFusion error.
        let typed_err = DataFusionError::External(Box::new(MarkerError));
        let err_stream: SendableRecordBatchStream = Box::pin(
            datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::once(async move { Err(typed_err) }),
            ),
        );

        let input = Arc::new(OneShotExec::new(err_stream));
        let shared = Arc::new(ReplayExec::new(Capacity::Bounded(4), input));

        let ctx = Arc::new(datafusion::execution::TaskContext::default());

        // Both consumers must receive an error whose source chain includes MarkerError.
        for partition in 0..2 {
            let mut stream = shared.execute(partition, ctx.clone()).unwrap();
            let err = stream
                .next()
                .await
                .expect("stream should yield an error item")
                .expect_err("expected error");

            let mut found = false;
            let mut src: Option<&dyn std::error::Error> = Some(&err);
            while let Some(e) = src {
                if e.downcast_ref::<MarkerError>().is_some() {
                    found = true;
                    break;
                }
                src = e.source();
            }
            assert!(
                found,
                "partition {partition}: MarkerError not found in source chain: {err}"
            );
        }
    }

    #[rstest]
    // The estimate is inexact whatever the row count's precision.
    #[case::exact_row_count(Precision::Exact(10), Some(72.0), Precision::Inexact(720))]
    #[case::inexact_row_count(Precision::Inexact(10), Some(72.0), Precision::Inexact(720))]
    #[case::no_row_count(Precision::Absent, Some(72.0), Precision::Absent)]
    #[case::no_width(Precision::Exact(1_000_000_000), None, Precision::Absent)]
    fn estimated_byte_size_needs_both_a_row_count_and_a_width(
        #[case] num_rows: Precision<usize>,
        #[case] bytes_per_row: Option<f64>,
        #[case] expected: Precision<usize>,
    ) {
        assert_eq!(
            super::estimated_total_byte_size(num_rows, bytes_per_row),
            expected
        );
    }

    #[test]
    fn row_width_combines_fixed_and_seeded_fields() {
        let blobless = LanceSchema::default();
        let mut fields = vec![
            Arc::new(Field::new("a", DataType::UInt32, false)),
            Arc::new(Field::new("b", DataType::Float64, false)),
        ];
        assert_eq!(
            super::estimated_bytes_per_row(
                &Schema::new(fields.clone()),
                &blobless,
                &MeasuredWidths::default()
            ),
            Some(12.0)
        );

        // Empty and null-only schemas have no value or validity buffers.
        assert_eq!(
            super::estimated_bytes_per_row(&Schema::empty(), &blobless, &MeasuredWidths::default()),
            None
        );
        assert_eq!(
            super::estimated_bytes_per_row(
                &Schema::new(vec![Field::new("null", DataType::Null, true)]),
                &blobless,
                &MeasuredWidths::default(),
            ),
            None
        );

        // A partly measurable schema is seeded rather than withdrawn: 12 bytes of
        // fixed width, plus 64 of string, 4 of offset and a validity bit.
        fields.push(Arc::new(Field::new("note", DataType::Utf8, true)));
        assert_eq!(
            super::estimated_bytes_per_row(
                &Schema::new(fields),
                &blobless,
                &MeasuredWidths::default()
            ),
            Some(80.125)
        );
    }

    #[test]
    fn batching_sizes_nested_dictionary_keys_and_their_siblings() {
        let dictionary = DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8));
        let keys = Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", dictionary, false))),
            false,
        );
        let mixed = Field::new(
            "record",
            DataType::Struct(Fields::from(vec![
                keys,
                Field::new("wide", DataType::FixedSizeBinary(4096), false),
            ])),
            false,
        );
        let schema = Schema::new(vec![mixed.clone()]);
        let ds = LanceSchema::try_from(&schema).unwrap();
        let measured = MeasuredWidths::from_iter([(mixed, 999_999.0)]);
        // One 4-byte list offset and five 2-byte keys, plus the wide sibling,
        // even after a cached measurement includes shared dictionary values.
        assert_eq!(
            super::estimated_batching_bytes_per_row(&schema, &ds, &MeasuredWidths::default()),
            Some(4110.0)
        );
        assert_eq!(
            super::estimated_batching_bytes_per_row(&schema, &ds, &measured),
            Some(4110.0)
        );
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &ds, &MeasuredWidths::default()),
            None
        );
    }

    /// Nested blob payloads must suppress the whole output estimate.
    #[test]
    fn a_blob_nested_in_a_list_is_still_carried() {
        let emitted = Schema::new(vec![Field::new(
            "blobs",
            DataType::List(Arc::new(Field::new("item", DataType::LargeBinary, true))),
            true,
        )]);
        let mut dataset = LanceSchema::try_from(&emitted).unwrap();
        dataset.fields[0].children[0]
            .metadata
            .insert(BLOB_META_KEY.to_string(), "true".to_string());

        assert_eq!(
            super::estimated_bytes_per_row(&emitted, &dataset, &MeasuredWidths::default()),
            None
        );
        assert_eq!(
            super::estimated_batching_bytes_per_row(&emitted, &dataset, &MeasuredWidths::default()),
            None
        );
    }

    /// Arrow counts a dictionary's shared values buffer in `get_array_memory_size`,
    /// so a measurement is the only honest width for one. The key width is a floor
    /// for a cold cache, not a substitute: a thousand rows keyed into one 100 KB
    /// value cost ~102 bytes a row, not the 2 the keys suggest.
    #[test]
    fn a_measured_dictionary_width_beats_its_key_width() {
        use arrow_array::{Array, DictionaryArray, Int16Array, StringArray, types::Int16Type};
        let field = Field::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
            false,
        );
        let value = "x".repeat(100_000);
        let values = Arc::new(StringArray::from(vec![value.as_str()]));
        let keys = Int16Array::from(vec![0; 1_000]);
        let array = DictionaryArray::<Int16Type>::try_new(keys, values).unwrap();
        let actual = array.get_array_memory_size() as f64 / 1_000.0;
        let measured = MeasuredWidths::from_iter([(field.clone(), actual)]);
        let reported =
            super::arrow_bytes_per_row(&field, &measured, super::DictionarySizing::SharedValues)
                .expect("a measured dictionary reports its measurement");
        assert!(
            reported >= actual / 2.0,
            "actual={actual}, reported={reported}"
        );
        assert_eq!(
            super::arrow_bytes_per_row(&field, &measured, super::DictionarySizing::KeysOnly),
            Some(2.0)
        );

        // Cold, there is no width to report rather than a key-only under-estimate.
        assert_eq!(
            super::arrow_bytes_per_row(
                &field,
                &MeasuredWidths::default(),
                super::DictionarySizing::SharedValues
            ),
            None
        );
    }

    /// A materialized blob renamed by a projection loses its marker, so binary the
    /// dataset cannot account for counts as a payload.
    #[rstest]
    #[case::same_name("blob", DataType::LargeBinary, true)]
    #[case::aliased("payload", DataType::LargeBinary, true)]
    // A column the dataset does not know, of a type no payload hides in, is fine.
    #[case::aliased_fixed_width("count", DataType::Int64, false)]
    fn binary_of_unknown_provenance_is_treated_as_a_payload(
        #[case] emitted_name: &str,
        #[case] emitted: DataType,
        #[case] expected: bool,
    ) {
        let mut lance =
            LanceField::try_from(&Field::new("blob", DataType::LargeBinary, true)).unwrap();
        lance
            .metadata
            .insert(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string());
        let emitted = Schema::new(vec![Field::new(emitted_name, emitted, true)]);

        assert_eq!(
            super::carries_blob_payload(emitted.fields(), std::slice::from_ref(&lance)),
            expected
        );
    }

    /// The rule above costs nothing in a dataset that holds no blobs.
    #[test]
    fn an_alias_in_a_blobless_dataset_is_still_measurable() {
        let lance = LanceField::try_from(&Field::new("data", DataType::LargeBinary, true)).unwrap();
        let aliased = Schema::new(vec![Field::new("renamed", DataType::LargeBinary, true)]);

        assert!(!super::carries_blob_payload(
            aliased.fields(),
            std::slice::from_ref(&lance)
        ));
    }

    /// The guard keys on what a node emits, matched against the dataset's fields.
    /// A v1 blob carries `BLOB_META_KEY` and no v2 extension name, so a v2-only
    /// check misses it and bills an unbounded payload the seed width.
    #[rstest]
    #[case::v2_payload(ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME, DataType::LargeBinary, true)]
    #[case::v1_payload(BLOB_META_KEY, "true", DataType::LargeBinary, true)]
    // A descriptor is a fixed-width column, not a payload, so it stays measurable.
    #[case::v1_descriptor(
        BLOB_META_KEY,
        "true",
        DataType::Struct(Fields::from(vec![
            Field::new("position", DataType::UInt64, false),
            Field::new("size", DataType::UInt64, false),
        ])),
        false
    )]
    // An ordinary binary column that is not a blob is measurable.
    #[case::plain_binary("unrelated-key", "true", DataType::LargeBinary, false)]
    fn a_carried_blob_payload_is_recognised_whatever_marked_it(
        #[case] key: &str,
        #[case] value: &str,
        #[case] emitted: DataType,
        #[case] expected: bool,
    ) {
        let mut lance =
            LanceField::try_from(&Field::new("blob", DataType::LargeBinary, true)).unwrap();
        lance.metadata.insert(key.to_string(), value.to_string());
        let emitted = Schema::new(vec![Field::new("blob", emitted, true)]);

        assert_eq!(
            super::carries_blob_payload(emitted.fields(), std::slice::from_ref(&lance)),
            expected
        );
    }

    #[test]
    fn projected_width_counts_nested_vector_beside_an_unknown_blob() {
        let blob = Field::new("blob.with.dot", DataType::LargeBinary, false).with_metadata(
            std::collections::HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]),
        );
        let vector = Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 768),
            false,
        );
        let nested = |blob: Field| {
            Schema::new(vec![Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![blob, vector.clone()])),
                false,
            )])
        };
        let payload = nested(blob);
        let dataset = LanceSchema::try_from(&payload).unwrap();
        let descriptor = nested(Field::new(
            "blob.with.dot",
            DataType::Struct(Fields::from(vec![
                Field::new("position", DataType::UInt64, false),
                Field::new("size", DataType::UInt64, false),
            ])),
            false,
        ));
        let measured = MeasuredWidths::from_iter([(payload.field(0).clone(), 4_096.0)]);
        assert_eq!(
            super::estimated_projected_bytes_per_row(&payload, &dataset, &measured),
            3072.0
        );
        assert_eq!(
            super::estimated_projected_bytes_per_row(&descriptor, &dataset, &measured),
            3088.0
        );
    }

    #[test]
    fn projected_width_does_not_reuse_a_top_level_measurement_for_a_nested_field() {
        let name = Field::new("name", DataType::Utf8, false);
        let schema = Schema::new(vec![Field::new(
            "nested",
            DataType::Struct(Fields::from(vec![name.clone()])),
            false,
        )]);
        let measured = MeasuredWidths::from_iter([(name, 4_096.0)]);
        assert_eq!(
            super::estimated_projected_bytes_per_row(&schema, &LanceSchema::default(), &measured),
            68.0
        );
    }

    /// A measured width replaces the seed where the schema is silent. Without it a
    /// string reports the decoder's guess, which is what measuring exists to fix.
    #[test]
    fn a_measured_width_replaces_the_seed() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]);
        let blobless = LanceSchema::default();

        // Seeded: 4 of int plus 64 of string and a 4-byte offset.
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &blobless, &MeasuredWidths::default()),
            Some(72.0)
        );

        let measured =
            MeasuredWidths::from_iter([(Field::new("name", DataType::Utf8, false), 20.0)]);
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &blobless, &measured),
            Some(24.0),
            "4 bytes of int plus the 20 measured for the string"
        );
    }

    /// A measurement must not displace a width the schema already fixes: that would
    /// fold one batch's padding into every later estimate.
    #[test]
    fn a_measurement_does_not_displace_a_width_the_schema_fixes() {
        let schema = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let measured =
            MeasuredWidths::from_iter([(Field::new("id", DataType::Int64, false), 999.0)]);

        assert_eq!(
            super::estimated_bytes_per_row(&schema, &LanceSchema::default(), &measured),
            Some(super::MIN_BYTES_PER_ROW),
            "8 bytes of int64, not the 999 measured"
        );
    }

    /// Covers schema widths, nullable overhead, variable-width seeds, and the
    /// types a cold cache cannot size.
    #[rstest]
    #[case::fixed_width(Field::new("a", DataType::Int64, false), Some(8.0))]
    // A nullable field pays one validity bit a row.
    #[case::fixed_width_nullable(Field::new("a", DataType::Int64, true), Some(8.125))]
    // Boolean values are a bit a row as well, so validity doubles the column.
    #[case::boolean_nullable(Field::new("a", DataType::Boolean, true), Some(0.25))]
    #[case::fixed_size_binary(Field::new("a", DataType::FixedSizeBinary(12), false), Some(12.0))]
    // Children pay their own validity once per value, not once per row: a 4-dim
    // vector of nullable floats carries four bits a row.
    #[case::fixed_size_list(
        Field::new(
            "a",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ),
        Some(16.5)
    )]
    #[case::nested_struct(
        Field::new(
            "a",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int64, true),
                Field::new("y", DataType::Float32, false),
            ])),
            false,
        ),
        Some(12.125)
    )]
    #[case::null(Field::new("a", DataType::Null, true), Some(0.0))]
    // Below: everything whose per-row cost the schema is silent about, seeded from
    // the decoder's estimate plus the buffers around it.
    // 64 bytes of value and 4 of offset.
    #[case::utf8(Field::new("a", DataType::Utf8, false), Some(68.0))]
    // 64 and an 8-byte offset.
    #[case::large_binary(Field::new("a", DataType::LargeBinary, false), Some(72.0))]
    // The decoder's catch-all, with no offset buffer of its own.
    #[case::utf8_view(Field::new("a", DataType::Utf8View, false), Some(64.0))]
    #[case::list(
        Field::new(
            "a",
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            true,
        ),
        // Five 8-byte items, a 4-byte offset, and a validity bit for the list and
        // each assumed item.
        Some(44.75)
    )]
    // The keys are bounded but the shared values buffer is not, so a cold
    // dictionary has no width to report.
    #[case::dictionary(
        Field::new(
            "a",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            false,
        ),
        None
    )]
    // A nested dictionary is no more bounded than a top-level one.
    #[case::nested_dictionary(
        Field::new(
            "a",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
                false,
            ))),
            false,
        ),
        None
    )]
    // A fixed-width type `byte_width_opt` does not enumerate still reports exactly,
    // via Arrow's own width rather than the 64-byte seed.
    #[case::decimal64(Field::new("a", DataType::Decimal64(18, 2), false), Some(8.0))]
    // A struct sums its children, seeded child included.
    #[case::struct_with_a_string(
        Field::new(
            "a",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int64, false),
                Field::new("y", DataType::Utf8, false),
            ])),
            false,
        ),
        Some(76.0)
    )]
    fn width_includes_schema_sizes_and_seeds(#[case] field: Field, #[case] expected: Option<f64>) {
        assert_eq!(
            super::arrow_bytes_per_row(
                &field,
                &MeasuredWidths::default(),
                super::DictionarySizing::SharedValues
            ),
            expected
        );
    }

    /// The floor reaches the default byte threshold at the default row threshold.
    #[test]
    fn a_narrow_row_is_floored_to_the_row_guard() {
        // Read DataFusion's guards rather than copy them. The floor is derived from
        // both, so an upgrade that moves either default has to fail here instead of
        // leaving behind a floor that no longer reproduces the row cap.
        let optimizer = ConfigOptions::default().optimizer;
        let collect_bytes = optimizer.hash_join_single_partition_threshold;
        let collect_rows = optimizer.hash_join_single_partition_threshold_rows;
        assert_eq!(
            super::MIN_BYTES_PER_ROW,
            collect_bytes as f64 / collect_rows as f64,
            "the floor is the byte guard spread across the row guard"
        );

        // A quarter byte a row: a bit of value and a bit of validity. Unfloored,
        // four million rows of this would still pass for less than 1 MiB.
        let narrow = Schema::new(vec![Field::new("flag", DataType::Boolean, true)]);

        let width = super::estimated_bytes_per_row(
            &narrow,
            &LanceSchema::default(),
            &MeasuredWidths::default(),
        );
        assert_eq!(width, Some(super::MIN_BYTES_PER_ROW), "the floor applies");

        let under = super::estimated_total_byte_size(Precision::Exact(collect_rows - 1), width);
        assert!(
            under
                .get_value()
                .is_some_and(|bytes| *bytes < collect_bytes),
            "a row short of the row guard has to stay under the byte guard: {under:?}"
        );

        let over = super::estimated_total_byte_size(Precision::Exact(collect_rows), width);
        assert!(
            over.get_value()
                .is_some_and(|bytes| *bytes >= collect_bytes),
            "the row count the row guard rejects has to fail the byte guard too: {over:?}"
        );
    }
    /// A list of dictionaries reaches the container seed, which bounds the keys but
    /// not the values buffer they index. Arrow counts that buffer, so a seeded width
    /// under-reports by three orders of magnitude and would hand a hash join the
    /// wrong build side.
    #[test]
    fn a_cold_nested_dictionary_has_no_width() {
        use arrow_array::{
            Array, DictionaryArray, Int16Array, ListArray, StringArray, types::Int16Type,
        };
        use arrow_buffer::{OffsetBuffer, ScalarBuffer};

        let value = "x".repeat(100_000);
        let values = Arc::new(StringArray::from(vec![value.as_str()]));
        let keys = Int16Array::from(vec![0; 1_000]);
        let dictionary = DictionaryArray::<Int16Type>::try_new(keys, values).unwrap();
        let offsets = OffsetBuffer::new(ScalarBuffer::from(
            (0..=100).map(|i| i * 10).collect::<Vec<i32>>(),
        ));
        let child = Arc::new(Field::new("item", dictionary.data_type().clone(), false));
        let array = ListArray::new(child.clone(), offsets, Arc::new(dictionary), None);
        let list = Field::new("items", DataType::List(child), false);
        let schema = Schema::new(vec![list.clone()]);
        let dataset_schema = LanceSchema::try_from(&schema).unwrap();
        let actual = array.get_array_memory_size() as f64 / 100.0;

        assert!(actual > 1_000.0, "the shared values dominate: {actual}");
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &dataset_schema, &MeasuredWidths::default()),
            None,
            "the seed would have reported 14 bytes a row against {actual}"
        );

        // Measured, the column reports what the batch actually held.
        let measured = MeasuredWidths::from_iter([(list, actual)]);
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &dataset_schema, &measured),
            Some(actual)
        );
    }
    /// A measurement covers a whole column, and a struct's children were never
    /// cached under their own identities, so recursing past the measurement leaves
    /// a large nested string on the 64-byte seed.
    #[test]
    fn a_measured_struct_of_strings_reports_its_measurement() {
        use arrow_array::{Array, StringArray, StructArray};

        let child = Field::new("text", DataType::Utf8, false);
        let children = Fields::from(vec![child]);
        let field = Field::new("payload", DataType::Struct(children.clone()), false);
        let value = "x".repeat(4_096);
        let array = StructArray::new(
            children,
            vec![Arc::new(StringArray::from(vec![value.as_str(); 100]))],
            None,
        );
        let actual = array.get_array_memory_size() as f64 / 100.0;
        let schema = Schema::new(vec![field.clone()]);
        let dataset_schema = LanceSchema::try_from(&schema).unwrap();

        // Cold, the seed is all there is: 64 bytes of string and a 4-byte offset.
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &dataset_schema, &MeasuredWidths::default()),
            Some(68.0)
        );

        let measured = MeasuredWidths::from_iter([(field, actual)]);
        assert_eq!(
            super::estimated_bytes_per_row(&schema, &dataset_schema, &measured),
            Some(actual),
            "the seed reports 68 against {actual}"
        );
    }

    /// The rule above must not reach a struct the schema already sizes, or one
    /// batch's padding would displace exact arithmetic.
    #[test]
    fn a_measurement_does_not_displace_a_fixed_width_struct() {
        let field = Field::new(
            "point",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int64, false),
                Field::new("y", DataType::Int64, false),
            ])),
            false,
        );
        let schema = Schema::new(vec![field.clone()]);
        let measured = MeasuredWidths::from_iter([(field, 999.0)]);

        assert_eq!(
            super::estimated_bytes_per_row(&schema, &LanceSchema::default(), &measured),
            Some(16.0),
            "two int64s, not the 999 measured"
        );
    }
}

#[cfg(test)]
mod row_addr_domain_tests {
    use super::*;
    use crate::dataset::{UpdateBuilder, WriteParams};
    use arrow_array::{RecordBatchIterator, record_batch};
    use datafusion::execution::TaskContext;
    use lance_core::utils::address::RowAddress;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::exec::OneShotExec;
    use lance_select::result::IndexExprResultWireFormat;
    use rstest::rstest;

    /// Four rows over two fragments under stable row ids, so a row id and its
    /// row address are two different numbers for every row past the first
    /// fragment.
    async fn two_fragment_dataset(uri: &str) -> Dataset {
        let batch = record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    fn treemap(rows: impl IntoIterator<Item = u64>) -> RowAddrTreeMap {
        let mut map = RowAddrTreeMap::new();
        for row in rows {
            map.insert(row);
        }
        map
    }

    fn addr(fragment: u32, offset: u32) -> u64 {
        u64::from(RowAddress::new_from_parts(fragment, offset))
    }

    #[rstest]
    #[case::two_mask(IndexExprResultWireFormat::TwoMask)]
    #[case::three_variant(IndexExprResultWireFormat::ThreeVariant)]
    #[tokio::test]
    async fn partial_prefilter_coverage_preserves_candidates(
        #[case] format: IndexExprResultWireFormat,
        #[values(MaskDomain::RowAddress, MaskDomain::RowId)] domain: MaskDomain,
    ) {
        let dataset = Arc::new(two_fragment_dataset("memory://").await);
        let load = |mask| {
            let batch = IndexExprResult::exact(mask)
                .with_domain(domain)
                .serialize(&RoaringBitmap::from_iter([1]), format)
                .unwrap();
            let source: Arc<dyn ExecutionPlan> = Arc::new(OneShotExec::from_batch(batch));
            scalar_index_prefilter_row_ids(
                source,
                0,
                Arc::new(TaskContext::default()),
                dataset.clone(),
            )
        };

        // Only fragment 1 is covered. ID 0 is outside it and ID 3 is inside.
        let row = match domain {
            MaskDomain::RowAddress => addr(1, 1),
            MaskDomain::RowId => 3,
        };
        let entries = treemap([0, row]);
        let allowed = load(RowAddrMask::from_allowed(entries.clone()))
            .await
            .unwrap();
        assert_eq!(*allowed, RowAddrMask::from_allowed(treemap([3])));

        let all = load(RowAddrMask::all_rows()).await.unwrap();
        assert_eq!(*all, RowAddrMask::all_rows());

        let blocked = load(RowAddrMask::from_block(entries)).await.unwrap();
        assert_eq!(*blocked, RowAddrMask::from_block(treemap([0, 3])));
    }

    async fn to_row_addrs(dataset: &Dataset, mask: RowAddrMask) -> Arc<RowAddrMask> {
        DomainMask::row_ids(Arc::new(mask))
            .into_domain(dataset, MaskDomain::RowAddress)
            .await
            .unwrap()
    }

    /// Row ids 0..4 lie in fragments 0 and 1, so the second fragment's ids and
    /// addresses disagree. Translating has to move exactly those.
    #[tokio::test]
    async fn translates_row_ids_in_every_fragment() {
        let dir = TempStrDir::default();
        let dataset = two_fragment_dataset(&dir).await;

        let translated = to_row_addrs(&dataset, RowAddrMask::from_allowed(treemap(0..4))).await;
        let expected = treemap([addr(0, 0), addr(0, 1), addr(1, 0), addr(1, 1)]);
        assert_eq!(translated.allow_list(), Some(&expected));

        // The ids of the second fragment really do differ from their
        // addresses, or this test would pass without translating anything.
        assert_ne!(treemap(0..4), expected);
    }

    /// Both mask shapes carry the same translation, in both directions: an
    /// allow-list and a block-list of the same rows must name the same rows.
    #[rstest]
    #[case::to_row_addrs(MaskDomain::RowId)]
    #[case::to_row_ids(MaskDomain::RowAddress)]
    #[tokio::test]
    async fn translates_allow_lists_and_block_lists_alike(#[case] from: MaskDomain) {
        let dir = TempStrDir::default();
        let dataset = two_fragment_dataset(&dir).await;
        let row_ids = treemap([2, 3]);
        let row_addrs = treemap([addr(1, 0), addr(1, 1)]);
        let (rows, expected, to) = match from {
            MaskDomain::RowId => (row_ids, row_addrs, MaskDomain::RowAddress),
            MaskDomain::RowAddress => (row_addrs, row_ids, MaskDomain::RowId),
        };
        let translate = |mask| {
            DomainMask {
                mask: Arc::new(mask),
                domain: from,
            }
            .into_domain(&dataset, to)
        };

        let allow = translate(RowAddrMask::from_allowed(rows.clone()))
            .await
            .unwrap();
        assert_eq!(allow.allow_list(), Some(&expected));
        assert!(allow.block_list().is_none());

        let block = translate(RowAddrMask::from_block(rows)).await.unwrap();
        assert_eq!(block.block_list(), Some(&expected));
        assert!(block.allow_list().is_none());
    }

    /// A mask already in the wanted domain is handed back, not rebuilt. So is
    /// any mask on a dataset without stable row ids, where a row id is its
    /// address -- including a whole-fragment entry, which only an
    /// address-domain mask can hold and translation would reject.
    #[rstest]
    #[case::same_domain(true, MaskDomain::RowAddress)]
    #[case::no_stable_row_ids(false, MaskDomain::RowId)]
    #[tokio::test]
    async fn leaves_a_mask_that_needs_no_translation(
        #[case] enable_stable_row_ids: bool,
        #[case] from: MaskDomain,
    ) {
        let batch = record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let params = WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids,
            ..Default::default()
        };
        let dataset = Dataset::write(reader, "memory://", Some(params))
            .await
            .unwrap();
        let mut fragments = RowAddrTreeMap::new();
        fragments.insert_fragment(1);
        let mask = Arc::new(RowAddrMask::from_allowed(fragments));

        let translated = DomainMask {
            mask: mask.clone(),
            domain: from,
        }
        .into_domain(&dataset, MaskDomain::RowAddress)
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&mask, &translated));
    }

    /// An update rewrites a row into a new fragment while it keeps its row id.
    /// The translation has to follow it there -- taking the id for an address
    /// would name whatever now sits at the old location.
    #[tokio::test]
    async fn follows_a_row_moved_by_an_update() {
        let dir = TempStrDir::default();
        let dataset = two_fragment_dataset(&dir).await;
        let before = to_row_addrs(&dataset, RowAddrMask::from_allowed(treemap([0]))).await;
        assert_eq!(before.allow_list(), Some(&treemap([addr(0, 0)])));

        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 0")
            .unwrap()
            .set("id", "100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        // Row id 0 survives the update; its address does not.
        let after = to_row_addrs(&dataset, RowAddrMask::from_allowed(treemap([0]))).await;
        assert_ne!(after, before, "the row moved, so its address must change");
        assert_eq!(after.max_len(), Some(1));
    }

    /// A row id that no longer resolves contributes no address rather than
    /// leaking through untranslated.
    #[tokio::test]
    async fn drops_row_ids_that_no_longer_resolve() {
        let dir = TempStrDir::default();
        let dataset = two_fragment_dataset(&dir).await;
        let translated =
            to_row_addrs(&dataset, RowAddrMask::from_allowed(treemap([0, 9_999]))).await;
        assert_eq!(translated.allow_list(), Some(&treemap([addr(0, 0)])));
    }

    /// The source allows rows 1, 2 and 3, the external mask rows 0, 2 and 3,
    /// and the overlay blocks row 3, so only row 2 may be searched. That has
    /// to hold whichever domain each of the three arrives in and whichever
    /// one the index wants -- row 2 is id 2 but address (1, 0), so a mask
    /// combined across domains without translation selects something else.
    #[rstest]
    #[tokio::test]
    async fn combines_masks_from_either_domain(
        #[values(MaskDomain::RowAddress, MaskDomain::RowId)] source_domain: MaskDomain,
        #[values(MaskDomain::RowAddress, MaskDomain::RowId)] external_domain: MaskDomain,
        #[values(MaskDomain::RowAddress, MaskDomain::RowId)] overlay_domain: MaskDomain,
        #[values(MaskDomain::RowAddress, MaskDomain::RowId)] target: MaskDomain,
    ) {
        let dataset = Arc::new(two_fragment_dataset("memory://").await);
        let rows = |row_ids: &[u64], domain| {
            treemap(row_ids.iter().map(|row_id| match domain {
                MaskDomain::RowId => *row_id,
                MaskDomain::RowAddress => addr((row_id / 2) as u32, (row_id % 2) as u32),
            }))
        };
        let tagged = |mask, domain| DomainMask {
            mask: Arc::new(mask),
            domain,
        };
        let source = tagged(
            RowAddrMask::from_allowed(rows(&[1, 2, 3], source_domain)),
            source_domain,
        );
        let masks = PreFilterMasks {
            external_mask: Some(tagged(
                RowAddrMask::from_allowed(rows(&[0, 2, 3], external_domain)),
                external_domain,
            )),
            overlay_block: Some(tagged(
                RowAddrMask::from_block(rows(&[3], overlay_domain)),
                overlay_domain,
            )),
        };

        let (filter, overlay_block) = filter_in_domain(
            Some(
                async move {
                    Ok(SourceMask {
                        mask: source,
                        translations: None,
                    })
                }
                .boxed(),
            ),
            masks,
            dataset,
            target,
        );

        // Only an overlay block that needed translating is folded into the
        // filter; one already in the target domain stays the caller's to attach.
        assert_eq!(overlay_block.is_some(), overlay_domain == target);
        let mut selected = filter.unwrap().await.unwrap();
        if let Some(overlay_block) = overlay_block {
            selected = Arc::new(selected.intersect_ref(&overlay_block));
        }
        for row_id in 0..4 {
            let row = rows(&[row_id], target).row_addrs().unwrap().next().unwrap();
            assert_eq!(
                selected.selected(u64::from(row)),
                row_id == 2,
                "row {row_id}"
            );
        }
    }

    /// Consumers of one shared source that want the same translation get the
    /// same mask rather than each looking the rows up again. A consumer with
    /// a different external mask, or a different domain, cannot reuse it.
    #[tokio::test]
    async fn shared_source_is_translated_once_per_distinct_consumer() {
        let dataset = Arc::new(two_fragment_dataset("memory://").await);
        let source = Arc::new(RowAddrMask::from_allowed(treemap([1, 2, 3])));
        let translations = Arc::new(SharedTranslations::default());
        let external = DomainMask::row_ids(Arc::new(RowAddrMask::from_allowed(treemap([2, 3]))));
        let other_external =
            DomainMask::row_ids(Arc::new(RowAddrMask::from_allowed(treemap([2, 3]))));
        let filter = |external_mask: Option<&DomainMask>, target| {
            let source = SourceMask {
                mask: DomainMask::row_ids(source.clone()),
                translations: Some(translations.clone()),
            };
            let masks = PreFilterMasks {
                external_mask: external_mask.cloned(),
                overlay_block: None,
            };
            let (filter, _) = filter_in_domain(
                Some(async move { Ok(source) }.boxed()),
                masks,
                dataset.clone(),
                target,
            );
            filter.unwrap()
        };

        let first = filter(Some(&external), MaskDomain::RowAddress)
            .await
            .unwrap();
        let second = filter(Some(&external), MaskDomain::RowAddress)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.allow_list(), Some(&treemap([addr(1, 0), addr(1, 1)])));

        let other = filter(Some(&other_external), MaskDomain::RowAddress)
            .await
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &other));
        let unmasked = filter(None, MaskDomain::RowAddress).await.unwrap();
        assert_eq!(
            unmasked.allow_list(),
            Some(&treemap([addr(0, 1), addr(1, 0), addr(1, 1)]))
        );

        // Nothing to translate: the source's own mask is used as it is.
        let untranslated = filter(None, MaskDomain::RowId).await.unwrap();
        assert!(Arc::ptr_eq(&untranslated, &source));
        assert_eq!(translations.entries.lock().unwrap().len(), 3);
    }
}
