// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Single-field Match execution node.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use arrow_schema::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning, PhysicalExpr};
use futures::StreamExt;
use futures::stream::{self};
use lance_core::{Error, Result, utils::tracing::StreamTracingExt};
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;

use crate::Dataset;
use crate::dataset::rowids::DomainMask;
use crate::io::exec::PreFilterSource;
use crate::io::exec::utils::{PreFilterMasks, build_prefilter};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::query::{
    FtsSearchParams, FtsStableRowIdResolver, MatchQuery, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    DocumentGranularity, FtsIdentityDomain, FtsSearchMemory, MemBM25Scorer, PreparedBm25Query,
    fts_schema,
};
use tracing::instrument;
use uuid::Uuid;

use super::corpus::SharedFtsScorer;
use super::covering::{
    FTS_DOC_LOCATION, located_documents_batch, location_schema, search_with_locations,
};
use super::matches::{
    PreparedMatch, apply_match_boost, native_scored_documents_batch, native_search_error,
    search_with_tie_completion,
};
use super::query_tokens::{TokenizedQuery, fmt_tokenized_query, record_tokenized_query};
use super::segments::{
    cutoff_may_be_tied, cutoff_tie_unresolved, fts_completes_cutoff_ties,
    fts_segments_are_address_domain, indexed_stable_row_id_resolver, matching_segments,
    open_fts_segments_with_partitions, search_prepared_segments,
    search_prepared_segments_with_stable_row_ids, segments_the_prefilter_may_match,
    translate_legacy_hits, translate_legacy_row_ids, widen_limit_for_tie_rerank,
};
use super::selection::{FtsIndexMetrics, FtsSegmentSelection};

/// Indexed Match search with an explicit document boundary and candidate scope.
///
/// Codecs must preserve the resolved granularity independently of the logical
/// query, as well as the kind of segment selection, masks and scoring override.
/// The example reuses value objects and child plans; a transport codec supplies
/// their decoded equivalents from the same pinned dataset snapshot.
///
/// ```
/// # use std::sync::Arc;
/// # use lance::{io::exec::fts::MatchQueryExec, Error, Result};
/// # use lance_index::scalar::inverted::PreparedBm25Query;
/// # fn rebuild(exec: &MatchQueryExec) -> Result<MatchQueryExec> {
/// if exec.has_shared_scorer() {
///     return Err(Error::invalid_input("reconstruct the enclosing corpus owner"));
/// }
/// let mut rebuilt = if let Some(segments) = exec.preset_segments() {
///     MatchQueryExec::new_with_segments_and_document_granularity(
///         exec.dataset().clone(), exec.query().clone(), exec.params().clone(),
///         exec.prefilter_source().clone(), segments.to_vec(), exec.document_granularity(),
///     )
/// } else if let Some(uuids) = exec.explicit_segment_uuids() {
///     MatchQueryExec::new_with_segment_uuids_and_document_granularity(
///         exec.dataset().clone(), exec.query().clone(), exec.params().clone(),
///         exec.prefilter_source().clone(), uuids, exec.document_granularity(),
///     )
/// } else {
///     MatchQueryExec::new_with_document_granularity(
///         exec.dataset().clone(), exec.query().clone(), exec.params().clone(),
///         exec.prefilter_source().clone(), exec.document_granularity(),
///     )
/// }.with_external_mask(exec.external_mask().cloned());
/// if let Some(index_name) = exec.index_name() {
///     rebuilt = rebuilt.with_index_name(index_name)?;
/// }
/// if let Some(scopes) = exec.segment_partition_scopes() {
///     rebuilt = rebuilt.with_segment_partition_scopes(scopes.clone())?;
/// }
/// if let Some(mask) = exec.overlay_block() {
///     rebuilt = rebuilt.with_overlay_block(mask.clone());
/// }
/// if let Some(scorer) = exec.base_scorer() {
///     rebuilt = rebuilt.with_base_scorer(scorer.clone());
/// }
/// if let Some(prepared) = exec.prepared_query() {
///     rebuilt = rebuilt.with_prepared_query(Arc::new(PreparedBm25Query::from_parts(
///         prepared.tokens().clone(), prepared.scorer().clone(),
///         prepared.has_all_query_positions(),
///     )));
/// }
/// # Ok(rebuilt)
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MatchQueryExec {
    dataset: Arc<Dataset>,
    query: MatchQuery,
    tokenized_query: Arc<OnceLock<TokenizedQuery>>,
    params: FtsSearchParams,
    unordered_results: bool,
    stable_row_id_tiebreak: bool,
    prefilter_source: PreFilterSource,
    /// When set, `execute()` skips `build_global_bm25_scorer` and threads this
    /// scorer down to `InvertedIndex::bm25_search`.
    base_scorer: Option<Arc<MemBM25Scorer>>,
    /// Canonical fuzzy vocabulary and corpus-wide scorer prepared against the
    /// complete distributed corpus. Unlike `base_scorer`, this is safe to
    /// forward to an exec that searches only a segment subset.
    prepared_query: Option<Arc<PreparedBm25Query>>,
    /// Corpus-wide scorer published by the flat branch of a mixed search.
    shared_scorer: Option<Arc<SharedFtsScorer>>,
    segment_selection: FtsSegmentSelection,
    masks: PreFilterMasks,
    document_granularity: DocumentGranularity,
    schema: SchemaRef,

    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl DisplayAs for MatchQueryExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "MatchQuery: column={}, query=[{}]",
                    self.query.column.as_deref().unwrap_or_default(),
                    self.query.terms
                )?;
                if self.unordered_results {
                    write!(f, ", output_order=heap")?;
                }
                fmt_tokenized_query(&self.tokenized_query, ", ", f)
            }
            DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "MatchQuery\ncolumn={}\nquery={}",
                    self.query.column.as_deref().unwrap_or_default(),
                    self.query.terms
                )?;
                if self.unordered_results {
                    write!(f, "\noutput_order=heap")?;
                }
                fmt_tokenized_query(&self.tokenized_query, "\n", f)
            }
        }
    }
}

impl MatchQueryExec {
    pub(super) fn with_doc_locations(&self) -> Option<Self> {
        if self.stable_row_id_tiebreak && self.params.limit.is_some() {
            return None;
        }
        let schema = location_schema();
        let properties = self
            .properties
            .as_ref()
            .clone()
            .with_eq_properties(EquivalenceProperties::new(schema.clone()));
        Some(Self {
            schema,
            properties: Arc::new(properties),
            ..self.clone()
        })
    }

    /// Pin the logical FTS index without changing the explicit segment scope.
    ///
    /// UUID selections are checked against this name when the stream is polled.
    /// Pre-resolved metadata must agree with the name but remains caller-trusted.
    /// See [`Self`] for a reconstruction example.
    pub fn with_index_name(mut self, index_name: impl Into<String>) -> DataFusionResult<Self> {
        self.segment_selection = self.segment_selection.with_index_name(index_name.into())?;
        self.tokenized_query = Arc::new(OnceLock::new());
        Ok(self)
    }

    /// Explicit logical index name, or `None` for the existing selection rules.
    /// Preserve it when reconstructing this node; see [`Self`].
    pub fn index_name(&self) -> Option<&str> {
        self.segment_selection.index_name()
    }

    /// Restrict execution of specific selected segments to explicit physical
    /// postings-partition IDs.
    ///
    /// Segments omitted from `scopes` are searched whole. Passing an empty map
    /// clears any partition scope. Requires an explicit segment selection
    /// (`new_with_segments*` or `new_with_segment_uuids*`). Duplicate partition
    /// IDs are deduplicated and sorted ascending.
    pub fn with_segment_partition_scopes(
        mut self,
        scopes: BTreeMap<Uuid, Vec<u64>>,
    ) -> DataFusionResult<Self> {
        self.segment_selection = self.segment_selection.with_partition_scopes(scopes)?;
        Ok(self)
    }

    /// Explicit per-segment postings-partition scopes, or `None` when every
    /// selected segment is searched whole.
    pub fn segment_partition_scopes(&self) -> Option<&BTreeMap<Uuid, Vec<u64>>> {
        self.segment_selection.partition_scopes()
    }

    /// Merge the fuzzy fields from `query` into `params` so that the stored
    /// params reflect what BM25 stat collection and search will actually use.
    pub(super) fn effective_params(query: &MatchQuery, params: FtsSearchParams) -> FtsSearchParams {
        params
            .with_fuzziness(query.fuzziness)
            .with_max_expansions(query.max_expansions)
            .with_prefix_length(query.prefix_length)
            .with_last_as_prefix(query.last_as_prefix)
    }

    pub fn new(
        dataset: Arc<Dataset>,
        query: MatchQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
    ) -> Result<Self> {
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::invalid_input("MatchQuery document granularity must be resolved".to_string())
        })?;
        Ok(Self::new_with_document_granularity(
            dataset,
            query,
            params,
            prefilter_source,
            document_granularity,
        ))
    }

    pub fn new_with_document_granularity(
        dataset: Arc<Dataset>,
        query: MatchQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
        document_granularity: DocumentGranularity,
    ) -> Self {
        let schema = fts_schema(document_granularity, FtsIdentityDomain::RowAddr);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        let params = Self::effective_params(&query, params);
        Self {
            dataset,
            query,
            tokenized_query: Arc::new(OnceLock::new()),
            unordered_results: false,
            params,
            prefilter_source,
            base_scorer: None,
            prepared_query: None,
            stable_row_id_tiebreak: false,
            shared_scorer: None,
            segment_selection: FtsSegmentSelection::all_committed(),
            masks: PreFilterMasks::default(),
            document_granularity,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Construct a `MatchQueryExec` bound to an explicit, pre-resolved set of
    /// FTS segments. Unlike [`Self::new`], `execute()` will not call
    /// [`crate::index::scalar::inverted::load_segments`] — it will search
    /// exactly the segments supplied here.
    ///
    /// Useful when a caller has already enumerated segments and wants to scope
    /// this exec to a strict subset — for example, a distributed query that
    /// routes per-segment work across hosts, where each per-host leaf should
    /// only search its own assigned subset of the dataset's committed
    /// segments.
    pub fn new_with_segments(
        dataset: Arc<Dataset>,
        query: MatchQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
        segments: Vec<IndexMetadata>,
    ) -> Result<Self> {
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::invalid_input("MatchQuery document granularity must be resolved".to_string())
        })?;
        Ok(Self::new_with_segments_and_document_granularity(
            dataset,
            query,
            params,
            prefilter_source,
            segments,
            document_granularity,
        ))
    }

    pub fn new_with_segments_and_document_granularity(
        dataset: Arc<Dataset>,
        query: MatchQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
        segments: Vec<IndexMetadata>,
        document_granularity: DocumentGranularity,
    ) -> Self {
        let schema = fts_schema(document_granularity, FtsIdentityDomain::RowAddr);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        let params = Self::effective_params(&query, params);
        Self {
            dataset,
            query,
            tokenized_query: Arc::new(OnceLock::new()),
            unordered_results: false,
            params,
            prefilter_source,
            base_scorer: None,
            prepared_query: None,
            stable_row_id_tiebreak: false,
            shared_scorer: None,
            segment_selection: FtsSegmentSelection::exact_resolved(Arc::from(segments)),
            masks: PreFilterMasks::default(),
            document_granularity,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Construct a `MatchQueryExec` bound to an exact ordered set of committed
    /// FTS segment UUIDs.
    ///
    /// The UUIDs are resolved from this exec's dataset snapshot when the output
    /// stream is polled. Duplicate UUIDs are removed while preserving their
    /// first-occurrence order. Resolution searches all logical indices, not only
    /// the unnamed query's default index. The selection must be nonempty and
    /// belong to one committed FTS index with compatible query column, document
    /// granularity, and index settings. It never falls back to another index.
    pub fn new_with_segment_uuids(
        dataset: Arc<Dataset>,
        query: MatchQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
        segment_uuids: Vec<Uuid>,
    ) -> Result<Self> {
        let document_granularity = query.document_granularity.ok_or_else(|| {
            Error::invalid_input("MatchQuery document granularity must be resolved".to_string())
        })?;
        Ok(Self::new_with_segment_uuids_and_document_granularity(
            dataset,
            query,
            params,
            prefilter_source,
            segment_uuids,
            document_granularity,
        ))
    }

    /// Bind an exact ordered UUID selection with an already resolved document
    /// granularity, retaining the logical query unchanged.
    ///
    /// This supports reconstruction when the logical query leaves granularity
    /// unset. UUID resolution remains deferred until execution, with the same
    /// validation as [`Self::new_with_segment_uuids`]. See [`Self`] for an example.
    pub fn new_with_segment_uuids_and_document_granularity(
        dataset: Arc<Dataset>,
        query: MatchQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
        segment_uuids: Vec<Uuid>,
        document_granularity: DocumentGranularity,
    ) -> Self {
        let schema = fts_schema(document_granularity, FtsIdentityDomain::RowAddr);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        let params = Self::effective_params(&query, params);
        Self {
            dataset,
            query,
            tokenized_query: Arc::new(OnceLock::new()),
            unordered_results: false,
            params,
            prefilter_source,
            base_scorer: None,
            prepared_query: None,
            stable_row_id_tiebreak: false,
            shared_scorer: None,
            segment_selection: FtsSegmentSelection::exact_uuids(segment_uuids),
            masks: PreFilterMasks::default(),
            document_granularity,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Override the BM25 scorer used by `execute()`. When set, the local
    /// `build_global_bm25_scorer` call is skipped and the supplied scorer is
    /// threaded down to `InvertedIndex::bm25_search`.
    ///
    /// The default path builds a scorer from the segments this exec searches,
    /// which is correct when those segments are the entire corpus. A caller
    /// would override that scorer to keep BM25 IDFs corpus-wide when the exec
    /// is searching only a subset — for example, a distributed query that
    /// routes per-segment work to multiple hosts and aggregates stats
    /// out-of-band, so each per-host leaf scores against the full corpus
    /// rather than its local segment subset. See
    /// [`lance_index::scalar::inverted::build_global_bm25_scorer`] for
    /// constructing one. For a fuzzy query over an explicit segment subset,
    /// use [`Self::with_prepared_query`] so the globally selected vocabulary
    /// travels with the scorer.
    pub fn with_base_scorer(mut self, scorer: Arc<MemBM25Scorer>) -> Self {
        self.base_scorer = Some(scorer);
        self.prepared_query = None;
        self
    }

    /// Override local query preparation with one canonical vocabulary/scorer
    /// pair built against the complete corpus.
    ///
    /// Distributed fuzzy callers must use this instead of
    /// [`Self::with_base_scorer`], because worker-local expansion can select a
    /// different capped vocabulary from the one used to build the scorer.
    pub fn with_prepared_query(mut self, query: Arc<PreparedBm25Query>) -> Self {
        self.prepared_query = Some(query);
        self.base_scorer = None;
        self
    }

    pub(crate) fn with_shared_scorer(mut self, scorer: Arc<SharedFtsScorer>) -> Self {
        self.shared_scorer = Some(scorer);
        self
    }

    /// Whether reconstruction must reconnect this leaf to its enclosing corpus
    /// owner. Process-local scorer coordination is not exported.
    pub fn has_shared_scorer(&self) -> bool {
        self.shared_scorer.is_some()
    }

    /// Resolved document boundary, which may differ from an unset logical query
    /// option. See [`Self`] for reconstruction preserving this distinction.
    pub fn document_granularity(&self) -> DocumentGranularity {
        self.document_granularity
    }

    pub(super) fn uses_shared_scorer(&self, scorer: &Arc<SharedFtsScorer>) -> bool {
        self.shared_scorer
            .as_ref()
            .is_some_and(|shared| Arc::ptr_eq(shared, scorer))
    }

    pub(super) fn rebuilt_with_shared_scorer(
        &self,
        scorer: Arc<SharedFtsScorer>,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(Self {
            dataset: self.dataset.clone(),
            query: self.query.clone(),
            tokenized_query: self.tokenized_query.clone(),
            unordered_results: self.unordered_results,
            stable_row_id_tiebreak: self.stable_row_id_tiebreak,
            params: self.params.clone(),
            prefilter_source: self.prefilter_source.clone(),
            base_scorer: self.base_scorer.clone(),
            prepared_query: self.prepared_query.clone(),
            shared_scorer: Some(scorer),
            segment_selection: self.segment_selection.clone(),
            masks: self.masks.clone(),
            document_granularity: self.document_granularity,
            schema: self.schema.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
        })
    }

    /// Exclude rows whose indexed text was superseded by a newer data overlay.
    /// Supply dataset row IDs, including stable IDs when enabled.
    /// Preserve it separately from the candidate prefilter.
    pub fn with_overlay_block(mut self, overlay_block: RowAddrMask) -> Self {
        self.masks.overlay_block = Some(DomainMask::row_ids(Arc::new(overlay_block)));
        self
    }

    pub(crate) fn with_masks(mut self, masks: PreFilterMasks) -> Self {
        self.masks = masks;
        self
    }

    /// Restrict BM25 scoring to rows selected by an external row-ID mask.
    /// The mask is combined (logical AND) with the prefilter built by
    /// `build_prefilter`, so top-k is computed over masked rows only. No-op when
    /// `mask` is `None`.
    pub fn with_external_mask(mut self, mask: Option<Arc<RowAddrMask>>) -> Self {
        self.masks.external_mask = mask.map(DomainMask::row_ids);
        self
    }

    pub fn query(&self) -> &MatchQuery {
        &self.query
    }

    pub fn params(&self) -> &FtsSearchParams {
        &self.params
    }

    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    pub fn prefilter_source(&self) -> &PreFilterSource {
        &self.prefilter_source
    }

    pub fn base_scorer(&self) -> Option<&Arc<MemBM25Scorer>> {
        self.base_scorer.as_ref()
    }

    /// Overlay exclusion by dataset row ID in an exported plan, if present.
    pub fn overlay_block(&self) -> Option<&RowAddrMask> {
        self.masks.row_id_overlay_block()
    }

    /// Additional candidate restriction by dataset row ID, or `None`.
    /// This mask does not narrow the statistics corpus.
    pub fn external_mask(&self) -> Option<&Arc<RowAddrMask>> {
        self.masks.external_mask.as_ref().map(|mask| &mask.mask)
    }

    /// Canonical vocabulary/scorer override, or `None` for native preparation.
    /// Reconstruct its values with [`PreparedBm25Query::from_parts`], preserving
    /// token groups and completeness while discarding local dictionary caches.
    pub fn prepared_query(&self) -> Option<&Arc<PreparedBm25Query>> {
        self.prepared_query.as_ref()
    }

    pub fn preset_segments(&self) -> Option<&[IndexMetadata]> {
        self.segment_selection.preset_segments()
    }

    /// Return the ordered segment UUIDs for an explicit selection.
    ///
    /// Returns `None` when this exec searches all committed segments. UUID-based
    /// selections omit duplicates while preserving first-occurrence order.
    /// Pre-resolved selections preserve the supplied metadata order.
    pub fn explicit_segment_uuids(&self) -> Option<Vec<Uuid>> {
        self.segment_selection.explicit_segment_uuids()
    }

    /// On a dataset with stable row IDs, order FTS results by descending score
    /// and ascending stable row ID before applying the limit. Tied list elements
    /// of the same row are ordered by document coordinate. Bounded searches
    /// use an exact competitive floor. The output contains physical row addresses.
    ///
    /// A distributed reader serving a client that pages by stable row ID can
    /// enable this on the scorer before adapting its output column.
    ///
    /// ```
    /// # use lance::io::exec::fts::MatchQueryExec;
    /// # fn legacy_reader(exec: MatchQueryExec) -> MatchQueryExec {
    /// exec.with_stable_row_id_tiebreak()
    /// # }
    /// ```
    pub fn with_stable_row_id_tiebreak(mut self) -> Self {
        self.stable_row_id_tiebreak = self.dataset.manifest.uses_stable_row_ids();
        self
    }

    /// Re-cut this scorer at `limit`, keeping its segment selection, scorers
    /// and masks. See [`super::CompoundQueryExec::with_limit`].
    ///
    /// A shared scorer is kept by identity, so the result still binds to the
    /// enclosing corpus node and its flat producer.
    pub fn with_limit(&self, limit: usize) -> Self {
        self.with_result_options(Some(limit), self.unordered_results)
    }

    pub(crate) fn with_unordered_results(&self) -> Self {
        self.with_result_options(self.params.limit, true)
    }

    fn with_result_options(&self, limit: Option<usize>, unordered_results: bool) -> Self {
        let mut params = self.params.clone();
        params.limit = limit;
        Self {
            dataset: self.dataset.clone(),
            query: self.query.clone(),
            tokenized_query: self.tokenized_query.clone(),
            unordered_results,
            stable_row_id_tiebreak: self.stable_row_id_tiebreak,
            params,
            prefilter_source: self.prefilter_source.clone(),
            base_scorer: self.base_scorer.clone(),
            prepared_query: self.prepared_query.clone(),
            shared_scorer: self.shared_scorer.clone(),
            segment_selection: self.segment_selection.clone(),
            masks: self.masks.clone(),
            document_granularity: self.document_granularity,
            schema: self.schema.clone(),
            properties: self.properties.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl ExecutionPlan for MatchQueryExec {
    fn name(&self) -> &str {
        "MatchQueryExec"
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.prefilter_source.execution_plan().into_iter().collect()
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        // Prefilter inputs must be a single partition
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
        let plan = match children.len() {
            0 => {
                if !matches!(self.prefilter_source, PreFilterSource::None) {
                    return Err(DataFusionError::Internal(
                        "Unexpected prefilter source".to_string(),
                    ));
                }

                Self {
                    dataset: self.dataset.clone(),
                    query: self.query.clone(),
                    tokenized_query: self.tokenized_query.clone(),
                    unordered_results: self.unordered_results,
                    stable_row_id_tiebreak: self.stable_row_id_tiebreak,
                    params: self.params.clone(),
                    prefilter_source: PreFilterSource::None,
                    base_scorer: self.base_scorer.clone(),
                    prepared_query: self.prepared_query.clone(),
                    shared_scorer: self.shared_scorer.clone(),
                    segment_selection: self.segment_selection.clone(),
                    masks: self.masks.clone(),
                    document_granularity: self.document_granularity,
                    schema: self.schema.clone(),
                    properties: self.properties.clone(),
                    metrics: ExecutionPlanMetricsSet::new(),
                }
            }
            1 => {
                let src = children.pop().unwrap();
                let prefilter_source = self.prefilter_source.with_execution_plan(src)?;

                Self {
                    dataset: self.dataset.clone(),
                    query: self.query.clone(),
                    tokenized_query: self.tokenized_query.clone(),
                    unordered_results: self.unordered_results,
                    stable_row_id_tiebreak: self.stable_row_id_tiebreak,
                    params: self.params.clone(),
                    prefilter_source,
                    base_scorer: self.base_scorer.clone(),
                    prepared_query: self.prepared_query.clone(),
                    shared_scorer: self.shared_scorer.clone(),
                    segment_selection: self.segment_selection.clone(),
                    masks: self.masks.clone(),
                    document_granularity: self.document_granularity,
                    schema: self.schema.clone(),
                    properties: self.properties.clone(),
                    metrics: ExecutionPlanMetricsSet::new(),
                }
            }
            _ => {
                return Err(DataFusionError::Internal(
                    "Unexpected number of children".to_string(),
                ));
            }
        };
        Ok(Arc::new(plan))
    }

    #[instrument(name = "match_query_exec", level = "debug", skip_all)]
    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let unordered_results = self.unordered_results;
        let stable_row_id_tiebreak = self.stable_row_id_tiebreak;
        let query = self.query.clone();
        let tokenized_query = self.tokenized_query.clone();
        let params = self.params.clone();
        let ds = self.dataset.clone();
        let prefilter_source = self.prefilter_source.clone();
        let preset_base_scorer = self.base_scorer.clone();
        let preset_prepared_query = self.prepared_query.clone();
        let shared_scorer = self.shared_scorer.clone();
        let segment_selection = self.segment_selection.clone();
        let masks = self.masks.clone();
        let document_granularity = self.document_granularity;
        let schema = self.schema.clone();
        let metrics_set = self.metrics.clone();
        let metrics = Arc::new(
            FtsIndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.dataset.session, &context),
        );
        let column = query.column.ok_or(DataFusionError::Execution(format!(
            "column not set for MatchQuery {}",
            query.terms
        )))?;
        let stream = stream::once(async move {
            let _timer = metrics.baseline_metrics.elapsed_compute().timer();
            let segments = segment_selection
                .resolve(
                    &ds,
                    &column,
                    document_granularity,
                    &metrics.segment_bind_duration,
                )
                .await?;
            let scorer_only_fuzzy = preset_prepared_query.is_none()
                && params.expands_vocabulary()
                && (preset_base_scorer.is_some() || shared_scorer.is_some());
            let scorer_override_covers_all = if scorer_only_fuzzy {
                segment_selection
                    .covers_all_committed(&ds, &segments)
                    .await?
            } else {
                true
            };
            let address_domain = fts_segments_are_address_domain(&ds, &segments)?;
            let ds_for_scope = ds.clone();
            let indices = open_fts_segments_with_partitions(
                &ds,
                &column,
                &segments,
                segment_selection.partition_scopes(),
                &metrics.index_metrics,
            )
            .await?;

            let mut pre_filter = build_prefilter(
                context.clone(),
                partition,
                &prefilter_source,
                ds,
                &segments,
                masks,
                &metrics_set,
                // The whole FTS path is address domain
                // (`fts_segments_are_address_domain`), so the masks pushed into the
                // index's own search are read in that domain.
                address_domain,
            )?;
            let deleted_fragments =
                indices
                    .iter()
                    .fold(roaring::RoaringBitmap::new(), |mut deleted, index| {
                        deleted |= index.deleted_fragments().clone();
                        deleted
                    });
            if !deleted_fragments.is_empty() {
                Arc::get_mut(&mut pre_filter)
                    .expect("prefilter just created")
                    .set_deleted_fragments(deleted_fragments);
            }
            metrics
                .record_parts_searched(indices.iter().map(|index| index.partition_count()).sum());

            let first_index = indices.first().ok_or(DataFusionError::Execution(format!(
                "FTS index for column {} has no segments",
                column
            )))?;
            let mut tokenizer = first_index.tokenizer_for_match_query(query.fuzziness);
            let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer)?;
            record_tokenized_query(&tokenized_query, &tokens);
            let prepared = if let Some(prepared_query) = preset_prepared_query {
                Arc::new(PreparedMatch {
                    query: prepared_query,
                    params: Arc::new(params),
                    operator: query.operator,
                })
            } else {
                let (base_scorer, shared_prepared) = match (preset_base_scorer, shared_scorer) {
                    (Some(scorer), _) => (Some(scorer), None),
                    (None, Some(shared_scorer)) => {
                        let (scorer, prepared) = shared_scorer.wait_with_prepared().await?;
                        (Some(scorer), prepared)
                    }
                    (None, None) => (None, None),
                };
                if let Some(prepared_query) = shared_prepared {
                    Arc::new(PreparedMatch {
                        query: prepared_query,
                        params: Arc::new(params),
                        operator: query.operator,
                    })
                } else {
                    if base_scorer.is_some() && scorer_only_fuzzy && !scorer_override_covers_all {
                        return Err(DataFusionError::Execution(
                            "fuzzy MatchQuery cannot use a scorer-only override; prepare the canonical vocabulary with prepare_bm25_query_with_operator and pass it with with_prepared_query"
                                .to_string(),
                        ));
                    }
                    let builds_local_scorer = base_scorer.is_none();
                    let scorer_start = std::time::Instant::now();
                    let prepared = Arc::new(
                        PreparedMatch::new(
                            &indices,
                            tokens,
                            params,
                            query.operator,
                            metrics.as_ref(),
                            base_scorer,
                        )
                        .await?,
                    );
                    if builds_local_scorer {
                        metrics.record_scorer_build(scorer_start.elapsed());
                    }
                    prepared
                }
            };

            pre_filter.wait_for_ready().await?;
            let requested_limit = prepared.params.limit;
            let completing_ties = fts_completes_cutoff_ties(&ds_for_scope);
            let stable_bounded = stable_row_id_tiebreak && requested_limit.is_some();
            let stable_row_id_dataset = stable_row_id_tiebreak.then_some(ds_for_scope.as_ref());
            let batch = if schema.column_with_name(FTS_DOC_LOCATION).is_some() {
                if stable_bounded {
                    return Err(Error::not_supported(
                        "bounded stable-row-ID FTS cannot carry covering document locations",
                    )
                    .into());
                }
                let positions = matching_segments(
                    &ds_for_scope,
                    &indices,
                    &segments,
                    pre_filter.as_ref(),
                    address_domain,
                    |position, _| position,
                )
                .await;
                metrics.record_segments_skipped(indices.len() - positions.len());
                let memory = positions
                    .iter()
                    .any(|&i| !indices[i].is_legacy())
                    .then(|| FtsSearchMemory::for_pool(context.memory_pool()))
                    .flatten();
                let mut hits = search_with_tie_completion(
                    prepared,
                    completing_ties,
                    query.boost,
                    memory.as_deref(),
                    |prepared| {
                        search_with_locations(
                            &indices,
                            &segments,
                            &positions,
                            prepared,
                            pre_filter.clone(),
                            metrics.clone(),
                            unordered_results,
                            memory.clone(),
                        )
                    },
                    |hit| &hit.document,
                )
                .await
                .map_err(native_search_error)?;
                if !address_domain {
                    translate_legacy_hits(&ds_for_scope, &mut hits.rows, |hit| &mut hit.document)
                        .await?;
                }
                located_documents_batch(
                    hits,
                    query.boost,
                    completing_ties,
                    requested_limit,
                    memory.as_deref(),
                    stable_row_id_dataset,
                )
                .await
                .map_err(native_search_error)?
            } else {
                let indices = segments_the_prefilter_may_match(
                    &ds_for_scope,
                    &indices,
                    &segments,
                    pre_filter.as_ref(),
                    address_domain,
                    &metrics,
                )
                .await;
                let memory = (stable_bounded || indices.iter().any(|index| !index.is_legacy()))
                    .then(|| FtsSearchMemory::for_pool(context.memory_pool()))
                    .flatten();
                let is_resources_exhausted = |error: &Error| {
                    matches!(
                        error,
                        Error::External { source }
                            if matches!(
                                source.downcast_ref::<DataFusionError>(),
                                Some(DataFusionError::ResourcesExhausted(_))
                            )
                    )
                };
                let address_ranked_eligible = completing_ties
                    && address_domain
                    && !stable_row_id_tiebreak
                    && requested_limit.is_some()
                    && !unordered_results
                    && !document_granularity.is_list_element()
                    && !prepared.params.expands_vocabulary()
                    && prepared.params.wand_factor == 1.0
                    && query.boost == 1.0
                    && !indices.is_empty()
                    && indices.iter().all(|index| !index.is_legacy());
                let (mut documents, ranked_exact) = if stable_bounded {
                    let rank_key = indexed_stable_row_id_resolver(
                        ds_for_scope.clone(),
                        address_domain,
                        memory.clone(),
                    );
                    let documents = search_prepared_segments_with_stable_row_ids(
                        &indices,
                        prepared,
                        pre_filter.clone(),
                        metrics.clone(),
                        query.boost,
                        rank_key,
                        context.memory_pool().clone(),
                        memory.clone(),
                    )
                    .await
                    .map_err(native_search_error)?;
                    (documents, true)
                } else if address_ranked_eligible {
                    if !pre_filter.mask().is_select_all() {
                        // Active deletions or prefilters already load `docs.lance` for
                        // visibility, so run the exact single-pass `(score DESC, _rowaddr ASC)`
                        // ranked search directly with `StoredIds` (pinning the address
                        // projection across visibility, WAND, and candidate extraction).
                        // On finite-pool exhaustion, fall back to full widened tie completion
                        // and final reranking.
                        match search_prepared_segments_with_stable_row_ids(
                            &indices,
                            prepared.clone(),
                            pre_filter.clone(),
                            metrics.clone(),
                            1.0,
                            FtsStableRowIdResolver::StoredIds,
                            context.memory_pool().clone(),
                            memory.clone(),
                        )
                        .await
                        {
                            Ok(documents) => (documents, true),
                            Err(err) if is_resources_exhausted(&err) => {
                                let documents = search_with_tie_completion(
                                    prepared,
                                    completing_ties,
                                    query.boost,
                                    memory.as_deref(),
                                    |prepared| {
                                        search_prepared_segments(
                                            &indices,
                                            prepared,
                                            pre_filter.clone(),
                                            metrics.clone(),
                                            None,
                                            unordered_results,
                                            memory.clone(),
                                        )
                                    },
                                    |document| document,
                                )
                                .await
                                .map_err(native_search_error)?;
                                (documents, false)
                            }
                            Err(err) => return Err(native_search_error(err)),
                        }
                    } else {
                        // Unfiltered 0-deletion queries avoid reading full `docs.lance` on
                        // Attempt 1 when no cutoff tie exists. If a tie straddles the widened
                        // cutoff, resolve it in bounded O(k) via `StoredIds` (falling back to
                        // unbounded replay + final reranking on finite-pool exhaustion).
                        let searched_limit =
                            widen_limit_for_tie_rerank(requested_limit, completing_ties);
                        let with_limit = |limit| {
                            let mut params = prepared.params.as_ref().clone();
                            params.limit = limit;
                            Arc::new(PreparedMatch {
                                params: Arc::new(params),
                                ..prepared.as_ref().clone()
                            })
                        };
                        let attempt1_params = if requested_limit == searched_limit {
                            prepared.clone()
                        } else {
                            with_limit(searched_limit)
                        };
                        let attempt1 = search_prepared_segments(
                            &indices,
                            attempt1_params,
                            pre_filter.clone(),
                            metrics.clone(),
                            None,
                            unordered_results,
                            memory.clone(),
                        )
                        .await
                        .map_err(native_search_error)?;
                        let mut unresolved_tie = false;
                        if cutoff_may_be_tied(attempt1.len(), requested_limit, searched_limit) {
                            let mut scores =
                                lance_index::scalar::inverted::FtsSearchResults::collect(
                                    attempt1.iter().map(|hit| hit.score.0),
                                    memory.as_deref(),
                                )
                                .map_err(native_search_error)?;
                            scores
                                .rows
                                .sort_unstable_by(|left, right| right.total_cmp(left));
                            unresolved_tie =
                                cutoff_tie_unresolved(&scores, requested_limit, searched_limit);
                        }
                        if unresolved_tie {
                            drop(attempt1);
                            match search_prepared_segments_with_stable_row_ids(
                                &indices,
                                prepared.clone(),
                                pre_filter.clone(),
                                metrics.clone(),
                                1.0,
                                FtsStableRowIdResolver::StoredIds,
                                context.memory_pool().clone(),
                                memory.clone(),
                            )
                            .await
                            {
                                Ok(documents) => (documents, true),
                                Err(err) if is_resources_exhausted(&err) => {
                                    let documents = search_prepared_segments(
                                        &indices,
                                        with_limit(None),
                                        pre_filter.clone(),
                                        metrics.clone(),
                                        None,
                                        unordered_results,
                                        memory.clone(),
                                    )
                                    .await
                                    .map_err(native_search_error)?;
                                    (documents, false)
                                }
                                Err(err) => return Err(native_search_error(err)),
                            }
                        } else {
                            (attempt1, false)
                        }
                    }
                } else {
                    let mut documents = search_with_tie_completion(
                        prepared,
                        completing_ties,
                        query.boost,
                        memory.as_deref(),
                        |prepared| {
                            search_prepared_segments(
                                &indices,
                                prepared,
                                pre_filter.clone(),
                                metrics.clone(),
                                None,
                                unordered_results,
                                memory.clone(),
                            )
                        },
                        |document| document,
                    )
                    .await
                    .map_err(native_search_error)?;
                    apply_match_boost(&mut documents.rows, query.boost)?;
                    (documents, false)
                };
                if !address_domain {
                    translate_legacy_row_ids(&ds_for_scope, &mut documents.rows).await?;
                }
                native_scored_documents_batch(
                    schema,
                    documents,
                    completing_ties && !ranked_exact,
                    requested_limit,
                    memory.as_deref(),
                    stable_row_id_dataset.filter(|_| !ranked_exact),
                )
                .await
                .map_err(native_search_error)?
            };
            metrics.baseline_metrics.record_output(batch.num_rows());
            Ok::<_, DataFusionError>(batch)
        });

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream.stream_in_current_span().boxed(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::types::Float32Type;
    use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator};
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion::physical_plan::{ChildrenPropertiesMode, ReplaceChildrenOptions};
    use lance_index::IndexType;
    use lance_index::scalar::inverted::DocumentGranularity;
    use lance_index::scalar::inverted::query::{FtsSearchParams, MatchQuery};
    use lance_index::scalar::{InvertedIndexParams, ScalarIndexParams};
    use lance_linalg::distance::DistanceType;
    use rstest::rstest;
    use uuid::Uuid;

    use crate::dataset::WriteParams;
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use crate::io::exec::PreFilterSource;
    use crate::io::exec::fts::FTS_SEGMENT_BIND_DURATION_METRIC;
    use crate::io::exec::fts::tests::{
        assert_execution_error, create_segment_selection_fixture, execute_results, execute_row_ids,
        expected_row_ids, metric_value, segment_uuid_for_fragment,
    };
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    #[rstest]
    #[case::rows(false)]
    #[case::with_locations(true)]
    #[tokio::test]
    async fn test_match_query_exec_boost_overflow(#[case] with_locations: bool) {
        // One hit among four equal-length documents gives a BM25 score greater than one.
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "text",
                lance_datagen::array::cycle_utf8_literals(&["red", "blue", "green", "gold"]),
            )
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(4))
            .await
            .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let plan = |boost| {
            let query = MatchQuery::new("red".into())
                .with_column(Some("text".into()))
                .with_document_granularity(DocumentGranularity::Row)
                .with_boost(boost);
            let exec = MatchQueryExec::new(
                dataset.clone(),
                query,
                FtsSearchParams::default(),
                PreFilterSource::None,
            )
            .unwrap();
            if with_locations {
                exec.with_doc_locations().unwrap()
            } else {
                exec
            }
        };
        let hits = execute_results(&plan(1.0)).await.unwrap();
        assert_eq!(hits.len(), 1);
        let (row, score) = hits[0];
        assert!(score > 1.0 && score.is_finite());
        assert_eq!(execute_results(&plan(0.0)).await.unwrap(), [(row, 0.0)]);
        assert_eq!(
            execute_results(&plan(2.0)).await.unwrap(),
            [(row, 2.0 * score)]
        );

        let error = execute_results(&plan(f32::MAX)).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("MatchQuery boost produced a non-finite FTS score"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_match_query_exec_segment_selection() {
        let (dataset, segments, fragment_ids) = create_segment_selection_fixture().await;
        let query = MatchQuery::new("quick".to_string())
            .with_column(Some("text".to_string()))
            .with_document_granularity(DocumentGranularity::Row);
        let params = FtsSearchParams::default().with_limit(Some(20));
        let committed_uuids = segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();

        let all_committed = MatchQueryExec::new(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
        )
        .unwrap();
        assert!(all_committed.preset_segments().is_none());
        assert!(all_committed.explicit_segment_uuids().is_none());
        let all_results = execute_results(&all_committed).await.unwrap();
        assert_eq!(
            all_results
                .iter()
                .map(|(row_id, _)| *row_id)
                .collect::<Vec<_>>(),
            expected_row_ids(&fragment_ids)
        );
        assert_eq!(
            metric_value(&all_committed, FTS_SEGMENT_BIND_DURATION_METRIC),
            0
        );

        let exact_resolved = MatchQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            segments.clone(),
        )
        .unwrap();
        assert_eq!(exact_resolved.preset_segments(), Some(segments.as_slice()));
        assert_eq!(
            exact_resolved.explicit_segment_uuids(),
            Some(committed_uuids.clone())
        );
        assert_eq!(execute_results(&exact_resolved).await.unwrap(), all_results);
        assert_eq!(
            metric_value(&exact_resolved, FTS_SEGMENT_BIND_DURATION_METRIC),
            0
        );

        // Read the physical docs row identified by each winner, including across
        // independently built segments with overlapping partition-local ordinals.
        {
            use crate::dataset::index::LanceIndexStoreExt;
            use crate::io::exec::fts::fts_doc_location;
            use arrow_array::{UInt64Array, cast::AsArray, types::UInt64Type};
            use futures::TryStreamExt;
            use lance_core::ROW_ADDR;
            use lance_index::scalar::inverted::InvertedIndexPlugin;
            use lance_index::scalar::{IndexStore, lance_format::LanceIndexStore};

            assert!(
                all_committed
                    .schema()
                    .column_with_name(FTS_DOC_LOCATION)
                    .is_none()
            );
            let plan = exact_resolved.with_doc_locations().unwrap();
            let batches: Vec<_> = plan
                .execute(0, Arc::new(TaskContext::default()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut addresses = Vec::new();
            for batch in batches {
                let rows: &UInt64Array = batch[ROW_ADDR].as_primitive::<UInt64Type>();
                for (i, &address) in rows.values().iter().enumerate() {
                    let (uuid, part, ordinal) = fts_doc_location(&batch, i).unwrap().unwrap();
                    let segment = segments.iter().find(|s| s.uuid == uuid).unwrap();
                    let store = LanceIndexStore::from_dataset_for_existing(&dataset, segment)
                        .await
                        .unwrap();
                    let file = store
                        .open_index_file(&format!("part_{part}_docs.lance"))
                        .await
                        .unwrap();
                    let ordinal = ordinal as usize;
                    // Without stable row IDs the file can store the same address
                    // under the legacy identity column for reader compatibility.
                    let identity = InvertedIndexPlugin::identity_column_for_version(
                        segment.index_version.try_into().unwrap(),
                    );
                    let backref = file
                        .read_range(ordinal..ordinal + 1, Some(&[identity]))
                        .await
                        .unwrap();
                    assert_eq!(
                        backref[identity].as_primitive::<UInt64Type>().value(0),
                        address
                    );
                    addresses.push(address);
                }
            }
            addresses.sort_unstable();
            assert_eq!(addresses, expected_row_ids(&fragment_ids));
        }

        let mismatched_granularity = MatchQueryExec::new_with_segments_and_document_granularity(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            segments.clone(),
            DocumentGranularity::ListElement,
        );
        assert_execution_error(
            execute_row_ids(&mismatched_granularity).await.unwrap_err(),
            "use Row document granularity",
        );

        let selected_fragment = fragment_ids[1];
        let selected_uuid = segment_uuid_for_fragment(&segments, selected_fragment);
        let unpolled = MatchQueryExec::new_with_segment_uuids(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![selected_uuid],
        )
        .unwrap();
        drop(
            unpolled
                .execute(0, Arc::new(TaskContext::default()))
                .unwrap(),
        );
        assert_eq!(
            metric_value(&unpolled, FTS_SEGMENT_BIND_DURATION_METRIC),
            0,
            "UUID binding should not start until the output stream is polled"
        );

        let exact_uuids = MatchQueryExec::new_with_segment_uuids(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![selected_uuid],
        )
        .unwrap();
        assert!(exact_uuids.preset_segments().is_none());
        assert_eq!(
            exact_uuids.explicit_segment_uuids(),
            Some(vec![selected_uuid])
        );
        assert_eq!(
            execute_row_ids(&exact_uuids).await.unwrap(),
            expected_row_ids(&[selected_fragment])
        );
        assert!(
            metric_value(&exact_uuids, FTS_SEGMENT_BIND_DURATION_METRIC) > 0,
            "successful UUID binding should record a duration"
        );

        let input_uuids = vec![
            segment_uuid_for_fragment(&segments, fragment_ids[2]),
            segment_uuid_for_fragment(&segments, fragment_ids[0]),
            segment_uuid_for_fragment(&segments, fragment_ids[2]),
        ];
        let deduplicated_uuids = input_uuids[..2].to_vec();
        let ordered_plan = Arc::new(
            MatchQueryExec::new_with_segment_uuids(
                dataset.clone(),
                query.clone(),
                params.clone(),
                PreFilterSource::None,
                input_uuids,
            )
            .unwrap(),
        )
        .replace_children(
            vec![],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap();
        let rewritten = ordered_plan.downcast_ref::<MatchQueryExec>().unwrap();
        assert_eq!(
            rewritten.explicit_segment_uuids(),
            Some(deduplicated_uuids.clone())
        );
        assert_eq!(
            execute_row_ids(rewritten).await.unwrap(),
            expected_row_ids(&[fragment_ids[2], fragment_ids[0]])
        );
        let resolver_metrics_set = ExecutionPlanMetricsSet::new();
        let resolver_metrics = super::FtsIndexMetrics::new(&resolver_metrics_set, 0);
        let resolved = rewritten
            .segment_selection
            .resolve(
                &dataset,
                "text",
                DocumentGranularity::Row,
                &resolver_metrics.segment_bind_duration,
            )
            .await
            .unwrap();
        assert_eq!(
            resolved
                .iter()
                .map(|segment| segment.uuid)
                .collect::<Vec<_>>(),
            deduplicated_uuids
        );

        let empty = MatchQueryExec::new_with_segment_uuids(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![],
        )
        .unwrap();
        assert_execution_error(
            execute_row_ids(&empty).await.unwrap_err(),
            "requires at least one segment UUID",
        );

        let missing_uuid = Uuid::new_v4();
        let missing = MatchQueryExec::new_with_segment_uuids(
            dataset.clone(),
            query,
            params.clone(),
            PreFilterSource::None,
            vec![missing_uuid],
        )
        .unwrap();
        assert_execution_error(
            execute_row_ids(&missing).await.unwrap_err(),
            &missing_uuid.to_string(),
        );

        let wrong_column = MatchQueryExec::new_with_segment_uuids(
            dataset,
            MatchQuery::new("quick".to_string())
                .with_column(Some("other".to_string()))
                .with_document_granularity(DocumentGranularity::Row),
            params,
            PreFilterSource::None,
            vec![selected_uuid],
        )
        .unwrap();
        assert_execution_error(
            execute_row_ids(&wrong_column).await.unwrap_err(),
            "does not index column other",
        );
    }

    #[tokio::test]
    async fn test_match_query_exec_accepts_covered_fts_uuid() {
        let (snapshot, _, fragment_ids) = create_segment_selection_fixture().await;
        let mut dataset = snapshot.as_ref().clone();
        let mut segment = dataset
            .create_index_builder(
                &["text"],
                IndexType::Inverted,
                &InvertedIndexParams::default().with_position(true),
            )
            .name("covered_fts".into())
            .execute_uncommitted()
            .await
            .unwrap();
        let other_field_id = dataset.schema().field("other").unwrap().id;
        // Carried columns are part of the persisted declaration, not FTS inputs.
        segment.fields.push(other_field_id);
        segment.covering_fields.push(other_field_id);
        let uuid = segment.uuid;
        // Drop the pre-mutation build receipt so this synthetic covered-FTS
        // declaration is not rejected as contradicting the original build.
        dataset
            .table_state
            .storage
            .delete(
                &dataset
                    .indices_dir()
                    .join(uuid.to_string())
                    .join(crate::index::provenance::STAGED_COVERAGE_FILE),
            )
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("covered_fts", "text", vec![segment])
            .await
            .unwrap();
        let plan = MatchQueryExec::new_with_segment_uuids(
            Arc::new(dataset),
            MatchQuery::new("quick".into())
                .with_column(Some("text".into()))
                .with_document_granularity(DocumentGranularity::Row),
            FtsSearchParams::default(),
            PreFilterSource::None,
            vec![uuid],
        )
        .unwrap();
        assert_eq!(
            execute_row_ids(&plan).await.unwrap(),
            expected_row_ids(&fragment_ids)
        );
    }

    #[tokio::test]
    async fn test_match_query_exec_rejects_mixed_index_names() {
        let (first_snapshot, first_segments, _) = create_segment_selection_fixture().await;
        let mut dataset = first_snapshot.as_ref().clone();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("second_fts".into()),
                &InvertedIndexParams::default().with_position(true),
                false,
            )
            .await
            .unwrap();
        let second_segments = dataset.load_indices_by_name("second_fts").await.unwrap();
        let plan = MatchQueryExec::new_with_segment_uuids(
            Arc::new(dataset),
            MatchQuery::new("quick".into())
                .with_column(Some("text".into()))
                .with_document_granularity(DocumentGranularity::Row),
            FtsSearchParams::default(),
            PreFilterSource::None,
            vec![first_segments[0].uuid, second_segments[0].uuid],
        )
        .unwrap();
        let error = execute_row_ids(&plan).await.unwrap_err();
        let message = error.to_string();
        for name in ["segment_selection_fts", "second_fts"] {
            assert!(message.contains(name), "{message}");
        }
        assert_execution_error(error, "must belong to a single logical index");
    }

    #[tokio::test]
    async fn test_match_query_exec_rejects_uuid_from_later_snapshot() {
        let (first_snapshot, first_segments, fragment_ids) =
            create_segment_selection_fixture().await;
        let mut latest = first_snapshot.as_ref().clone();
        latest
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("second_fts".into()),
                &InvertedIndexParams::default().with_position(true),
                false,
            )
            .await
            .unwrap();
        let second = latest.load_indices_by_name("second_fts").await.unwrap();
        let query = MatchQuery::new("quick".into())
            .with_column(Some("text".into()))
            .with_document_granularity(DocumentGranularity::Row);
        let plan = MatchQueryExec::new_with_segment_uuids(
            first_snapshot.clone(),
            query.clone(),
            FtsSearchParams::default(),
            PreFilterSource::None,
            vec![second[0].uuid],
        )
        .unwrap();
        let error = execute_row_ids(&plan).await.unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&second[0].uuid.to_string()), "{message}");
        assert_execution_error(
            error,
            &format!(
                "not committed in dataset version {}",
                first_snapshot.version_id()
            ),
        );

        let control = MatchQueryExec::new_with_segment_uuids(
            first_snapshot,
            query,
            FtsSearchParams::default(),
            PreFilterSource::None,
            first_segments.iter().map(|segment| segment.uuid).collect(),
        )
        .unwrap();
        assert_eq!(
            execute_row_ids(&control).await.unwrap(),
            expected_row_ids(&fragment_ids)
        );
    }

    #[rstest]
    #[case::ngram(IndexType::NGram)]
    #[case::vector(IndexType::Vector)]
    #[tokio::test]
    async fn test_match_query_exec_rejects_non_fts_uuid(#[case] index_type: IndexType) {
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "text",
                lance_datagen::array::cycle_utf8_literals(&["quick brown"]),
            )
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(2)),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
            .await
            .unwrap();
        let column = match index_type {
            IndexType::NGram => "text",
            IndexType::Vector => "vector",
            _ => unreachable!(),
        };
        let segment = match index_type {
            IndexType::NGram => dataset
                .create_index_builder(&[column], index_type, &ScalarIndexParams::default())
                .name("not_fts".into())
                .execute_uncommitted()
                .await
                .unwrap(),
            IndexType::Vector => dataset
                .create_index_builder(
                    &[column],
                    index_type,
                    &VectorIndexParams::ivf_flat(1, DistanceType::L2),
                )
                .name("not_fts".into())
                .train(false)
                .execute_uncommitted()
                .await
                .unwrap(),
            _ => unreachable!(),
        };
        let uuid = segment.uuid;
        dataset
            .commit_existing_index_segments("not_fts", column, vec![segment])
            .await
            .unwrap();
        let plan = MatchQueryExec::new_with_segment_uuids(
            Arc::new(dataset),
            MatchQuery::new("quick".into())
                .with_column(Some("text".into()))
                .with_document_granularity(DocumentGranularity::Row),
            FtsSearchParams::default(),
            PreFilterSource::None,
            vec![uuid],
        )
        .unwrap();
        let error = execute_row_ids(&plan).await.unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&uuid.to_string()), "{message}");
        assert!(message.contains("not_fts"), "{message}");
        assert_execution_error(error, "is not an Inverted index");
    }

    #[rstest]
    #[case::row(DocumentGranularity::Row, DocumentGranularity::ListElement)]
    #[case::list_element(DocumentGranularity::ListElement, DocumentGranularity::Row)]
    #[tokio::test]
    async fn test_match_query_exec_rejects_incompatible_uuid_granularity(
        #[case] indexed: DocumentGranularity,
        #[case] requested: DocumentGranularity,
    ) {
        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("quick");
        tags.values().append_null();
        tags.append(true);
        tags.append(true);
        tags.append(false);
        tags.values().append_null();
        tags.append(true);
        let batch =
            RecordBatch::try_from_iter([("tags", Arc::new(tags.finish()) as ArrayRef)]).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["tags"],
                IndexType::Inverted,
                Some("tags_fts".into()),
                &InvertedIndexParams::default().document_granularity(indexed),
                false,
            )
            .await
            .unwrap();
        let segments = dataset.load_indices_by_name("tags_fts").await.unwrap();
        let dataset = Arc::new(dataset);
        let query = MatchQuery::new("quick".into()).with_column(Some("tags".into()));
        let invalid = MatchQueryExec::new_with_segment_uuids(
            dataset.clone(),
            query.clone().with_document_granularity(requested),
            FtsSearchParams::default(),
            PreFilterSource::None,
            vec![segments[0].uuid],
        )
        .unwrap();
        assert_execution_error(
            execute_row_ids(&invalid).await.unwrap_err(),
            &format!("use {indexed:?} document granularity"),
        );
        let control = MatchQueryExec::new_with_segment_uuids(
            dataset,
            query.with_document_granularity(indexed),
            FtsSearchParams::default(),
            PreFilterSource::None,
            vec![segments[0].uuid],
        )
        .unwrap();
        assert_eq!(execute_row_ids(&control).await.unwrap(), vec![0]);
    }

    #[tokio::test]
    async fn test_match_query_exec_stored_ids_differential_parity_and_finite_pool_fallback() {
        use datafusion::execution::memory_pool::{
            MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation, UnboundedMemoryPool,
        };
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion::physical_plan::collect;
        use lance_index::scalar::inverted::query::Operator;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct RejectingProjectionPool {
            inner: UnboundedMemoryPool,
            rejected: AtomicUsize,
        }

        impl RejectingProjectionPool {
            fn new() -> Self {
                Self {
                    inner: UnboundedMemoryPool::default(),
                    rejected: AtomicUsize::new(0),
                }
            }
        }

        impl std::fmt::Display for RejectingProjectionPool {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "RejectingProjectionPool")
            }
        }

        impl MemoryPool for RejectingProjectionPool {
            fn name(&self) -> &str {
                "RejectingProjectionPool"
            }
            fn register(&self, consumer: &MemoryConsumer) {
                self.inner.register(consumer);
            }
            fn unregister(&self, consumer: &MemoryConsumer) {
                self.inner.unregister(consumer);
            }
            fn grow(&self, reservation: &MemoryReservation, additional: usize) {
                self.inner.grow(reservation, additional);
            }
            fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
                self.inner.shrink(reservation, shrink);
            }
            fn try_grow(
                &self,
                reservation: &MemoryReservation,
                additional: usize,
            ) -> datafusion::error::Result<()> {
                if reservation.consumer().name() == "FtsSearchAfterAddressProjection" {
                    self.rejected.fetch_add(1, Ordering::SeqCst);
                    return Err(DataFusionError::ResourcesExhausted(
                        "injected FtsSearchAfterAddressProjection refusal".to_string(),
                    ));
                }
                self.inner.try_grow(reservation, additional)
            }
            fn reserved(&self) -> usize {
                self.inner.reserved()
            }
            fn memory_limit(&self) -> MemoryLimit {
                self.inner.memory_limit()
            }
        }

        // Build a 2-segment dataset with massive identical-score ties (`>= 600` rows per
        // segment) where segment 0 has higher row addresses than segment 1 when queried
        // in reversed segment order. Exercise BOTH:
        // - unfiltered (`is_select_all() == true` -> Attempt 2 tie-completion route)
        // - filtered/deleted (`!is_select_all()` -> Attempt 1 direct `StoredIds` route)
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let make_batch = |n: usize, id_start: i32| {
            let ids = arrow_array::Int32Array::from_iter_values(id_start..id_start + n as i32);
            let texts = arrow_array::StringArray::from_iter_values((0..n).map(|i| {
                if i % 3 == 0 {
                    "alpha beta gamma"
                } else {
                    "alpha beta delta"
                }
            }));
            RecordBatch::try_from_iter([
                ("id", Arc::new(ids) as ArrayRef),
                ("text", Arc::new(texts) as ArrayRef),
            ])
            .unwrap()
        };

        let b0 = make_batch(600, 0);
        let schema = b0.schema();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(b0)], schema.clone()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 600,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        // Append second fragment and create an incremental segment (so we have 2 segments).
        let b1 = make_batch(600, 600);
        ds.append(RecordBatchIterator::new([Ok(b1)], schema), None)
            .await
            .unwrap();
        ds.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();

        let extract_rows = |batches: Vec<RecordBatch>| -> Vec<(u64, f32)> {
            let mut rows = Vec::new();
            for batch in batches {
                let ids = batch
                    .column_by_name(lance_core::ROW_ADDR)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::UInt64Array>()
                    .unwrap();
                let scores = batch
                    .column_by_name(lance_index::scalar::inverted::SCORE_COL)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::Float32Array>()
                    .unwrap();
                for i in 0..batch.num_rows() {
                    rows.push((ids.value(i), scores.value(i)));
                }
            }
            rows
        };

        for phase in ["unfiltered_attempt2", "filtered_attempt1"] {
            if phase == "filtered_attempt1" {
                // Delete the first 20 rows in fragment 0 (filtered-out early winners -> non-select-all mask).
                ds.delete("id < 20").await.unwrap();
            }

            // Reopen with zero-capacity Session::new(0, 0) to stress eviction under StoredIds.
            let ds_zero = Arc::new(
                crate::dataset::builder::DatasetBuilder::from_uri(dir.as_str())
                    .with_session(Arc::new(crate::session::Session::new(
                        0,
                        0,
                        Default::default(),
                    )))
                    .load()
                    .await
                    .unwrap(),
            );
            let segments = ds_zero.load_indices_by_name("text_fts").await.unwrap();
            assert!(segments.len() >= 2, "expected multi-segment FTS index");
            let reversed_uuids: Vec<Uuid> = segments.iter().rev().map(|s| s.uuid).collect();

            for (terms, op, limit) in [
                ("alpha", Operator::Or, 1usize),
                ("alpha", Operator::Or, 10usize),
                ("alpha gamma", Operator::Or, 10usize),
                ("alpha beta", Operator::And, 10usize),
            ] {
                let query = MatchQuery::new(terms.to_string())
                    .with_column(Some("text".to_string()))
                    .with_operator(op)
                    .with_document_granularity(DocumentGranularity::Row);

                // Exhaustive oracle (`limit = None`, sorted by `(score DESC, _rowaddr ASC)`).
                let oracle_plan = MatchQueryExec::new_with_segment_uuids(
                    ds_zero.clone(),
                    query.clone(),
                    FtsSearchParams::default().with_limit(None),
                    PreFilterSource::None,
                    reversed_uuids.clone(),
                )
                .unwrap();
                let mut oracle = execute_results(&oracle_plan).await.unwrap();
                oracle.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                oracle.truncate(limit);

                // Bounded query in reversed segment order (`seg 0 > seg 1`).
                let bounded_plan = MatchQueryExec::new_with_segment_uuids(
                    ds_zero.clone(),
                    query.clone(),
                    FtsSearchParams::default().with_limit(Some(limit)),
                    PreFilterSource::None,
                    reversed_uuids.clone(),
                )
                .unwrap();
                let got = execute_results(&bounded_plan).await.unwrap();
                assert_eq!(
                    got, oracle,
                    "mismatch for phase={phase} terms={terms:?} op={op:?} k={limit}"
                );

                // Deterministic finite-pool fallback: refuse ONLY `FtsSearchAfterAddressProjection`
                // while leaving ample capacity for the fallback replay + final reranking.
                // Must trigger refusal AND produce exact oracle parity (never erroring out).
                let pool = Arc::new(RejectingProjectionPool::new());
                let runtime = RuntimeEnvBuilder::new()
                    .with_memory_pool(pool.clone())
                    .build_arc()
                    .unwrap();
                let ctx = Arc::new(TaskContext::default().with_runtime(runtime));
                let fallback_plan = MatchQueryExec::new_with_segment_uuids(
                    ds_zero.clone(),
                    query.clone(),
                    FtsSearchParams::default().with_limit(Some(limit)),
                    PreFilterSource::None,
                    reversed_uuids.clone(),
                )
                .unwrap();
                let batches = collect(Arc::new(fallback_plan), ctx).await.unwrap();
                assert!(
                    pool.rejected.load(Ordering::SeqCst) >= 1,
                    "expected deterministic FtsSearchAfterAddressProjection refusal for phase={phase} terms={terms:?} k={limit}"
                );
                let rows = extract_rows(batches);
                assert_eq!(
                    rows, oracle,
                    "finite-pool fallback mismatch for phase={phase} terms={terms:?} op={op:?} k={limit}"
                );
            }
        }
    }
}
