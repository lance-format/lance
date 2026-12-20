// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cross-field BM25F (`combined_fields`) execution node.

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use arrow_array::{Float32Array, RecordBatch, UInt64Array};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning, PhysicalExpr};
use futures::stream::{self};
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::utils::tracing::StreamTracingExt;
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use crate::Dataset;
use crate::index::frag_reuse::resolve_query_segment_coverages;
use crate::index::scalar::inverted::{
    load_segment_details, load_segment_params, load_segments_with_index_name,
};
use crate::index::segment_coverage::SegmentCoverage;
use crate::io::exec::PreFilterSource;
use crate::io::exec::utils::{
    PreFilterMasks, build_prefilter, build_prefilter_restricted_to_fragments,
};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::ScalarIndex;
use lance_index::scalar::inverted::document_tokenizer::LanceTokenizer;
use lance_index::scalar::inverted::query::{
    CombinedFieldsQuery, FtsSearchParams, Tokens, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    CombinedCorpusStats, CombinedFieldColumn, CombinedFieldsBM25Scorer, DocumentGranularity,
    FTS_SCHEMA, FtsSearchMemory, InvertedIndex, InvertedIndexParams, build_combined_bm25_scorer,
    combined_fields_search, combined_fields_search_with_stable_row_ids,
};
use lance_select::{RowAddrTreeMap, RowSetOps};
use tracing::instrument;

use super::corpus::SharedFtsScorer;
use super::matches::native_search_error;
use super::query_tokens::{TokenizedQuery, fmt_tokenized_query, record_tokenized_query};
use super::segments::{
    combined_columns_the_prefilter_may_match, cutoff_tie_unresolved, finalize_row_addrs_and_scores,
    fts_completes_cutoff_ties, fts_segments_are_address_domain, indexed_stable_row_id_resolver,
    open_fts_segment, resolve_fts_segment_coverage, translate_legacy_row_ids_and_scores,
    widen_limit_for_tie_rerank,
};
use super::selection::{FtsIndexMetrics, FtsSegmentSelection, validate_index_name};

/// Cross-field BM25F full-text search (`combined_fields`).
///
/// Unlike a `MultiMatch` plan (one [`super::MatchQueryExec`] per column fused by a
/// `max` aggregate, i.e. `best_fields`), this is a single node: it opens every
/// target column's segments, blends their corpus statistics, and runs one merged
/// scan so term statistics are shared across fields. Per-column weights shape
/// the blend and the query boost scales its final score. Emits `(ROW_ID, SCORE)` in [`FTS_SCHEMA`].
///
/// Reconstruct the leaf with its complete candidate scope and scorer override.
/// A shared scorer must be reconnected by the enclosing corpus owner; it is not
/// an independently executable leaf after decoding.
///
/// ```
/// # use lance::{io::exec::fts::CombinedFieldsQueryExec, Error, Result};
/// # fn rebuild(exec: &CombinedFieldsQueryExec) -> Result<CombinedFieldsQueryExec> {
/// if exec.has_shared_scorer() {
///     return Err(Error::invalid_input("reconstruct the enclosing corpus owner"));
/// }
/// let mut rebuilt = CombinedFieldsQueryExec::new(
///     exec.dataset().clone(), exec.query().clone(), exec.params().clone(),
///     exec.prefilter_source().clone(),
/// ).with_external_mask(exec.external_mask().cloned());
/// if let Some(index_name) = exec.index_name() {
///     rebuilt = rebuilt.with_index_name(index_name)?;
/// }
/// if let Some(fragments) = exec.covered_fragments() {
///     rebuilt = rebuilt.with_covered_fragments(fragments.clone());
/// }
/// if let Some(mask) = exec.overlay_block() {
///     rebuilt = rebuilt.with_overlay_block(mask.clone());
/// }
/// if let Some(scorer) = exec.base_scorer() {
///     rebuilt = rebuilt.with_base_scorer(scorer.clone());
/// }
/// # Ok(rebuilt)
/// # }
/// ```
#[derive(Debug, Clone)]

pub struct CombinedFieldsQueryExec {
    dataset: Arc<Dataset>,
    query: CombinedFieldsQuery,
    index_name: Option<String>,
    /// Tokens `execute()` actually produced, for `analyze_plan`. One snapshot
    /// covers every target column because `validate_combined_tokenizers`
    /// requires them to share a tokenizer, so the scan tokenizes once.
    tokenized_query: Arc<OnceLock<TokenizedQuery>>,
    params: FtsSearchParams,
    stable_row_id_tiebreak: bool,
    prefilter_source: PreFilterSource,
    /// When set, `execute()` skips `build_combined_bm25_scorer` and threads this
    /// blended scorer down to the merged scan (distributed corpus-global stats).
    base_scorer: Option<Arc<CombinedFieldsBM25Scorer>>,
    /// Waits for the flat sibling's blended scorer; see
    /// [`Self::with_shared_scorer`].
    shared_scorer: Option<Arc<SharedFtsScorer<CombinedFieldsBM25Scorer>>>,
    /// When set, restrict this scan to exactly these fragments: the ones every
    /// target column's index covers. See [`Self::with_covered_fragments`].
    covered_fragments: Option<roaring::RoaringBitmap>,
    /// See [`Self::with_overlay_block`].
    overlay_block: Option<RowAddrMask>,
    /// Optional external row-address mask ANDead into the prefilter so only
    /// masked rows are scored (see [`super::MatchQueryExec::with_external_mask`]).
    external_mask: Option<Arc<RowAddrMask>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl CombinedFieldsQueryExec {
    /// Select one logical index for a single-field BM25F query.
    ///
    /// A name cannot select indices for multiple fields. See [`Self`] for a
    /// reconstruction example that preserves this selection.
    pub fn with_index_name(mut self, index_name: impl Into<String>) -> DataFusionResult<Self> {
        let index_name = index_name.into();
        validate_index_name(&index_name, None)?;
        if self.query.column_names().len() != 1 {
            return Err(DataFusionError::Plan(format!(
                "FTS index_name '{index_name}' requires exactly one field, got {}",
                self.query.column_names().len()
            )));
        }
        self.index_name = Some(index_name);
        self.tokenized_query = Arc::new(OnceLock::new());
        Ok(self)
    }

    /// Explicit logical index name, or `None` for per-field default selection.
    /// Preserve it during reconstruction; see [`Self`].
    pub fn index_name(&self) -> Option<&str> {
        self.index_name.as_deref()
    }

    pub fn new(
        dataset: Arc<Dataset>,
        query: CombinedFieldsQuery,
        params: FtsSearchParams,
        prefilter_source: PreFilterSource,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(FTS_SCHEMA.clone()),
            Partitioning::RoundRobinBatch(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            dataset,
            query,
            index_name: None,
            tokenized_query: Arc::new(OnceLock::new()),
            params,
            stable_row_id_tiebreak: false,
            prefilter_source,
            base_scorer: None,
            shared_scorer: None,
            covered_fragments: None,
            overlay_block: None,
            external_mask: None,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Break score ties by stable row ID before applying the limit.
    /// See [`super::MatchQueryExec::with_stable_row_id_tiebreak`].
    pub fn with_stable_row_id_tiebreak(mut self) -> Self {
        self.stable_row_id_tiebreak = self.dataset.manifest.uses_stable_row_ids();
        self
    }

    /// See [`super::MatchQueryExec::with_external_mask`].
    pub fn with_external_mask(mut self, mask: Option<Arc<RowAddrMask>>) -> Self {
        self.external_mask = mask;
        self
    }

    /// Restrict this scan to `fragments`, the ones every target column's index
    /// covers.
    ///
    /// A BM25F score is only complete when every target column's index covers the
    /// row's fragment: `dl'` sums each column's document length, and the per-column
    /// lookup returns 0 for a row that column's index holds no document for, so a
    /// fragment indexed for some target columns but not others would score with a
    /// partial `tf'`/`dl'`. The planner routes those fragments to the flat scan and
    /// passes the remainder here.
    ///
    /// This has to be an allow list rather than a fragment block list: the inverted
    /// index trains with `_rowid`, which is a logical stable row id when the dataset
    /// uses stable row ids, so a fragment-address block list would match nothing and
    /// both sides of the union would emit the same row.
    pub fn with_covered_fragments(mut self, fragments: roaring::RoaringBitmap) -> Self {
        self.covered_fragments = Some(fragments);
        self
    }

    /// Exclude the rows whose indexed text a newer data overlay superseded in any
    /// target column. The flat sibling scores them from their current values.
    /// The mask uses the index's row-id domain, including stable row IDs when
    /// enabled. See [`Self`] for an example preserving it during reconstruction.
    pub fn with_overlay_block(mut self, overlay_block: RowAddrMask) -> Self {
        self.overlay_block = Some(overlay_block);
        self
    }

    /// Override the blended BM25F scorer used by `execute()`. When set, the
    /// local `build_combined_bm25_scorer` call is skipped. Mirrors
    /// [`super::MatchQueryExec::with_base_scorer`] for distributed queries that
    /// aggregate cross-column corpus statistics out-of-band.
    pub fn with_base_scorer(mut self, scorer: Arc<CombinedFieldsBM25Scorer>) -> Self {
        self.base_scorer = Some(scorer);
        self
    }

    /// Score against the blended scorer the flat sibling publishes instead of
    /// building one from this side's index statistics alone.
    ///
    /// Only the flat scan sees the rows no index covers, so only it can produce
    /// the statistics that describe the whole scanned corpus. Without this the two
    /// children of a mixed plan score against different `docCount'`/`docFreq'`/
    /// `avgdl'`, which makes their scores incomparable and the union's sort wrong.
    pub(crate) fn with_shared_scorer(
        mut self,
        scorer: Arc<SharedFtsScorer<CombinedFieldsBM25Scorer>>,
    ) -> Self {
        self.shared_scorer = Some(scorer);
        self
    }

    pub(super) fn uses_shared_scorer(
        &self,
        scorer: &Arc<SharedFtsScorer<CombinedFieldsBM25Scorer>>,
    ) -> bool {
        self.shared_scorer
            .as_ref()
            .is_some_and(|shared| Arc::ptr_eq(shared, scorer))
    }

    pub fn query(&self) -> &CombinedFieldsQuery {
        &self.query
    }

    pub fn params(&self) -> &FtsSearchParams {
        &self.params
    }

    pub fn prefilter_source(&self) -> &PreFilterSource {
        &self.prefilter_source
    }

    /// The opened snapshot that supplies the schema and committed indices.
    /// See [`Self`] for a reconstruction example.
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    /// Candidate fragments covered by every target column, or `None` for the
    /// normal index-derived scope. `Some(empty)` selects no candidates.
    pub fn covered_fragments(&self) -> Option<&roaring::RoaringBitmap> {
        self.covered_fragments.as_ref()
    }

    /// Overlay-stale rows excluded from indexed results, in the index's row-id
    /// domain. `None` means no additional overlay exclusion.
    pub fn overlay_block(&self) -> Option<&RowAddrMask> {
        self.overlay_block.as_ref()
    }

    /// Additional candidate mask, or `None` for no external restriction.
    /// It uses the index's row-id domain and does not narrow the statistics corpus.
    pub fn external_mask(&self) -> Option<&Arc<RowAddrMask>> {
        self.external_mask.as_ref()
    }

    /// Scorer override, or `None` to use shared or locally built statistics.
    /// An override takes precedence over the enclosing owner's shared scorer.
    pub fn base_scorer(&self) -> Option<&Arc<CombinedFieldsBM25Scorer>> {
        self.base_scorer.as_ref()
    }

    /// Whether reconstruction must reconnect this leaf to its corpus owner.
    /// The process-local coordination object is deliberately not exported.
    pub fn has_shared_scorer(&self) -> bool {
        self.shared_scorer.is_some()
    }

    fn clone_with_prefilter_source(&self, prefilter_source: PreFilterSource) -> Self {
        Self {
            dataset: self.dataset.clone(),
            query: self.query.clone(),
            index_name: self.index_name.clone(),
            tokenized_query: self.tokenized_query.clone(),
            params: self.params.clone(),
            stable_row_id_tiebreak: self.stable_row_id_tiebreak,
            prefilter_source,
            base_scorer: self.base_scorer.clone(),
            shared_scorer: self.shared_scorer.clone(),
            covered_fragments: self.covered_fragments.clone(),
            overlay_block: self.overlay_block.clone(),
            external_mask: self.external_mask.clone(),
            properties: self.properties.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for CombinedFieldsQueryExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        fmt_combined_fields(
            "CombinedFieldsQuery",
            &self.query,
            &self.tokenized_query,
            t,
            f,
        )
    }
}

/// The plan display every `combined_fields` exec uses: the label, the target
/// columns and the query text, plus the tokens `execute()` produced once it has
/// run.
pub(super) fn fmt_combined_fields(
    label: &str,
    query: &CombinedFieldsQuery,
    tokenized_query: &OnceLock<TokenizedQuery>,
    t: DisplayFormatType,
    f: &mut std::fmt::Formatter,
) -> std::fmt::Result {
    let columns = query.column_names().collect::<Vec<_>>().join(", ");
    // The one-line forms label with `: ` and separate fields with `, `; the tree
    // render puts every field on its own line.
    let (after_label, separator) = match t {
        DisplayFormatType::TreeRender => ("\n", "\n"),
        DisplayFormatType::Default | DisplayFormatType::Verbose => (": ", ", "),
    };
    write!(
        f,
        "{label}{after_label}columns=[{columns}]{separator}query={}",
        query.terms()
    )?;
    fmt_tokenized_query(tokenized_query, separator, f)
}

/// Which target columns of a `combined_fields` scan need an inverted index.
#[derive(Debug, Clone, Copy)]
pub(super) enum CombinedFieldsIndexRequirement {
    /// Every column, because the indexed side scores each of them from its
    /// index.
    EveryColumn,
    /// At least one column, for the tokenizer. The flat side reads the document
    /// text from the scan, so a column without an index only misses out on
    /// contributing corpus statistics.
    AtLeastOneColumn,
}

/// The logical index constraint and presence requirement for a BM25F scan.
pub(super) struct CombinedFieldsIndexSelection<'a> {
    pub(super) requirement: CombinedFieldsIndexRequirement,
    pub(super) index_name: Option<&'a str>,
}

/// What [`open_combined_fields_scan`] hands back to either `combined_fields` exec.
pub(super) struct CombinedFieldsScan {
    pub(super) columns: Vec<CombinedFieldColumn>,
    /// Every segment opened across all target columns, for the indexed side's
    /// prefilter.
    segments: Vec<IndexMetadata>,
    pub(super) tokens: Tokens,
    pub(super) tokenizer: Box<dyn LanceTokenizer>,
}

struct ColumnPlanInput<'a> {
    slot: usize,
    column: &'a str,
    weight: f32,
    selection: FtsSegmentSelection,
}

struct ColumnPlan<'a> {
    slot: usize,
    column: &'a str,
    weight: f32,
    selected: Vec<IndexMetadata>,
    omitted: Vec<IndexMetadata>,
}

enum OpenWork<'a> {
    Segment {
        slot: usize,
        column: &'a str,
        segment: &'a IndexMetadata,
        coverage: Option<(Arc<SegmentCoverage>, usize)>,
    },
    OmittedParams {
        slot: usize,
        segment: &'a IndexMetadata,
    },
}

enum OpenOutput {
    Segment {
        slot: usize,
        index: Arc<InvertedIndex>,
    },
    OmittedParams {
        slot: usize,
        params: InvertedIndexParams,
    },
}

async fn resolve_column_plan<'a>(
    dataset: &Dataset,
    input: ColumnPlanInput<'a>,
    index_selection: &CombinedFieldsIndexSelection<'_>,
    selected_fragments: Option<&RoaringBitmap>,
    metrics: &FtsIndexMetrics,
) -> DataFusionResult<ColumnPlan<'a>> {
    let ColumnPlanInput {
        slot,
        column,
        weight,
        selection,
    } = input;
    let segments = match index_selection.requirement {
        CombinedFieldsIndexRequirement::EveryColumn => Some(
            selection
                .resolve(
                    dataset,
                    column,
                    DocumentGranularity::Row,
                    &metrics.segment_bind_duration,
                )
                .await?,
        ),
        CombinedFieldsIndexRequirement::AtLeastOneColumn => load_segments_with_index_name(
            dataset,
            column,
            DocumentGranularity::Row,
            index_selection.index_name,
        )
        .await?
        .map(Arc::from),
    };
    let (selected, omitted) = match segments {
        Some(segments) => match selected_fragments {
            None => (segments.iter().cloned().collect(), Vec::new()),
            Some(fragments) if fragments.is_empty() => {
                (Vec::new(), segments.iter().cloned().collect())
            }
            Some(fragments) => {
                let refs: Vec<&IndexMetadata> = segments.iter().collect();
                match resolve_query_segment_coverages(dataset, &refs).await {
                    Ok(coverages) => {
                        let mut selected = Vec::new();
                        let mut omitted = Vec::new();
                        for (segment, coverage) in segments.iter().zip(coverages) {
                            if coverage.is_disjoint(fragments) {
                                omitted.push(segment.clone());
                            } else {
                                selected.push(segment.clone());
                            }
                        }
                        (selected, omitted)
                    }
                    Err(_) => (segments.iter().cloned().collect(), Vec::new()),
                }
            }
        },
        None => (Vec::new(), Vec::new()),
    };
    Ok(ColumnPlan {
        slot,
        column,
        weight,
        selected,
        omitted,
    })
}

async fn resolve_column_coverage(
    dataset: &Dataset,
    plan: &ColumnPlan<'_>,
) -> DataFusionResult<Option<Arc<SegmentCoverage>>> {
    if plan.selected.is_empty() {
        return Ok(None);
    }
    let _details = load_segment_details(dataset, plan.column, &plan.selected).await?;
    let coverage = resolve_fts_segment_coverage(dataset, &plan.selected).await?;
    Ok(coverage.map(Arc::new))
}

async fn run_open_work(
    dataset: &Dataset,
    item: OpenWork<'_>,
    metrics: &FtsIndexMetrics,
) -> DataFusionResult<OpenOutput> {
    match item {
        OpenWork::Segment {
            slot,
            column,
            segment,
            coverage,
        } => {
            let coverage_ref = coverage
                .as_ref()
                .map(|(cov, seg_idx)| (cov.as_ref(), *seg_idx));
            let index = open_fts_segment(
                dataset,
                column,
                segment,
                coverage_ref,
                &metrics.index_metrics,
            )
            .await?;
            Ok(OpenOutput::Segment { slot, index })
        }
        OpenWork::OmittedParams { slot, segment } => {
            let params = load_segment_params(dataset, segment).await?;
            Ok(OpenOutput::OmittedParams { slot, params })
        }
    }
}

/// Open target columns' segments, pair each with its boost, validate tokenizer
/// consistency across every committed segment, and tokenize the query once.
///
/// When `selected_fragments` is `None`, every committed row-granularity segment
/// is opened (required whenever local corpus statistics must be computed from
/// the opened indexes). When `selected_fragments` is `Some(fragments)`, only
/// segments whose resolved query-time fragment coverage overlaps `fragments`
/// (or whose coverage cannot be resolved) are opened; omitted segments still
/// participate in full tokenizer validation through bounded concurrent cached
/// parameter loads (`load_segment_params`).
///
/// `stale_rows` is empty, or one entry per target column in query column order,
/// by row address. See [`CombinedFieldColumn::stale_rows`].
pub(super) async fn open_combined_fields_scan(
    dataset: &Dataset,
    query: &CombinedFieldsQuery,
    selected_fragments: Option<&RoaringBitmap>,
    index_selection: CombinedFieldsIndexSelection<'_>,
    stale_rows: &[Arc<RowAddrTreeMap>],
    tokenized_query: &OnceLock<TokenizedQuery>,
    metrics: &FtsIndexMetrics,
) -> DataFusionResult<CombinedFieldsScan> {
    let weighted_columns: Vec<(&str, f32)> = query.weighted_columns().collect();
    let num_columns = weighted_columns.len();
    let mut selections = Vec::with_capacity(num_columns);
    for _ in 0..num_columns {
        let mut selection = FtsSegmentSelection::all_committed();
        if let Some(index_name) = index_selection.index_name {
            selection = selection.with_index_name(index_name.to_owned())?;
        }
        selections.push(selection);
    }

    // Phase 1: resolve per-column segment metadata in slot order and compute
    // the tightest store io_parallelism across the primary and registered bases.
    let primary_cap = dataset.table_state.object_store.io_parallelism().max(1);
    let mut column_plan_futs = Vec::with_capacity(num_columns);
    for (slot, ((column, weight), selection)) in
        weighted_columns.into_iter().zip(selections).enumerate()
    {
        column_plan_futs.push(resolve_column_plan(
            dataset,
            ColumnPlanInput {
                slot,
                column,
                weight,
                selection,
            },
            &index_selection,
            selected_fragments,
            metrics,
        ));
    }

    let column_plans: Vec<ColumnPlan<'_>> = stream::iter(column_plan_futs)
        .buffered(primary_cap)
        .try_collect()
        .await?;

    let mut cap = dataset.table_state.object_store.io_parallelism();
    let mut seen_bases = HashSet::new();
    for plan in &column_plans {
        for meta in plan.selected.iter().chain(plan.omitted.iter()) {
            if let Some(base_id) = meta.base_id
                && seen_bases.insert(base_id)
            {
                let store = dataset.object_store_for_index(meta).await?;
                cap = cap.min(store.io_parallelism());
            }
        }
    }
    let cap = cap.max(1);

    // Phase 2: validate details and resolve coverage in slot order, then run all
    // segment opens and omitted param loads through one bounded flat stream.
    let mut coverage_futs = Vec::with_capacity(column_plans.len());
    for plan in &column_plans {
        coverage_futs.push(resolve_column_coverage(dataset, plan));
    }
    let coverages: Vec<Option<Arc<SegmentCoverage>>> = stream::iter(coverage_futs)
        .buffered(cap)
        .try_collect()
        .await?;

    let mut open_futs = Vec::new();
    for (plan, coverage) in column_plans.iter().zip(coverages.iter()) {
        for (seg_idx, segment) in plan.selected.iter().enumerate() {
            let seg_coverage = coverage.as_ref().map(|cov| (Arc::clone(cov), seg_idx));
            open_futs.push(run_open_work(
                dataset,
                OpenWork::Segment {
                    slot: plan.slot,
                    column: plan.column,
                    segment,
                    coverage: seg_coverage,
                },
                metrics,
            ));
        }
        for segment in &plan.omitted {
            open_futs.push(run_open_work(
                dataset,
                OpenWork::OmittedParams {
                    slot: plan.slot,
                    segment,
                },
                metrics,
            ));
        }
    }

    let outputs: Vec<OpenOutput> = stream::iter(open_futs).buffered(cap).try_collect().await?;

    // Phase 3: reassemble in canonical query column order, validate tokenizers,
    // and translate legacy stale_rows when needed.
    let mut slot_indices: Vec<Vec<Arc<InvertedIndex>>> = column_plans
        .iter()
        .map(|plan| Vec::with_capacity(plan.selected.len()))
        .collect();
    let mut slot_omitted_params: Vec<Vec<InvertedIndexParams>> = column_plans
        .iter()
        .map(|plan| Vec::with_capacity(plan.omitted.len()))
        .collect();
    for output in outputs {
        match output {
            OpenOutput::Segment { slot, index } => slot_indices[slot].push(index),
            OpenOutput::OmittedParams { slot, params } => slot_omitted_params[slot].push(params),
        }
    }

    let mut all_segments = Vec::new();
    let mut reference_tokenizer: Option<(&str, InvertedIndexParams)> = None;
    for (plan, (indices, omitted_params)) in column_plans
        .iter()
        .zip(slot_indices.iter().zip(slot_omitted_params))
    {
        let column = plan.column;
        let params_iter = indices
            .iter()
            .map(|index| index.params().clone())
            .chain(omitted_params);
        for params in params_iter {
            if let Some((reference, expected)) = &reference_tokenizer {
                if !expected.same_tokenization(&params) {
                    return Err(DataFusionError::Execution(format!(
                        "combined_fields requires every target column to share the same tokenizer/index configuration; column '{column}' differs from column '{reference}'"
                    )));
                }
            } else {
                reference_tokenizer = Some((column, params));
            }
        }
        all_segments.extend(plan.selected.iter().cloned());
    }

    // The scanner builds `stale_rows` by row address, which is the domain
    // the flat sibling's own stats mask is read in, so that side takes the
    // set unchanged. This side does not: `bm25_row_stats_for_terms` looks
    // each row up in *this column's* `docs` to subtract its pre-overlay
    // statistics, and `docs` is keyed by whatever that index stores (see
    // `CombinedFieldColumn::stale_rows`).
    //
    // That is the address for anything built since
    // `INVERTED_ROW_ADDR_DOMAIN_VERSION`, and the row id for an index
    // written before it. Handing a legacy index addresses would subtract
    // nothing -- every lookup misses -- while the flat arm folds the
    // overlaid row in again, so an overlay that changed no searchable value
    // would still move every BM25F score. The domain is this column's own;
    // a query whose columns disagree is rejected where their segments are
    // resolved together.
    let uses_stable_row_ids = dataset.manifest.uses_stable_row_ids();
    let legacy_translate_slots: Vec<usize> = (0..num_columns)
        .filter(|&slot| {
            let has_stale = stale_rows.get(slot).is_some_and(|rows| !rows.is_empty());
            let is_legacy = slot_indices[slot]
                .first()
                .is_some_and(|index| !index.results_are_row_addresses());
            has_stale && uses_stable_row_ids && is_legacy
        })
        .collect();

    let mut column_stale_rows: Vec<Option<Arc<RowAddrTreeMap>>> = (0..num_columns)
        .map(|slot| {
            stale_rows
                .get(slot)
                .filter(|rows| !rows.is_empty())
                .cloned()
        })
        .collect();
    if legacy_translate_slots.len() == 1 {
        let slot = legacy_translate_slots[0];
        let rows = stale_rows[slot].as_ref();
        column_stale_rows[slot] = Some(Arc::new(
            crate::dataset::rowids::translate_addr_treemap_to_row_ids(dataset, rows).await?,
        ));
    } else if legacy_translate_slots.len() > 1 {
        let translated: Vec<(usize, Arc<RowAddrTreeMap>)> = stream::iter(legacy_translate_slots)
            .map(|slot| {
                let rows = stale_rows[slot].clone();
                async move {
                    let translated =
                        crate::dataset::rowids::translate_addr_treemap_to_row_ids(dataset, &rows)
                            .await?;
                    Ok::<_, DataFusionError>((slot, Arc::new(translated)))
                }
            })
            .buffered(cap)
            .try_collect()
            .await?;
        for (slot, rows) in translated {
            column_stale_rows[slot] = Some(rows);
        }
    }

    let columns: Vec<CombinedFieldColumn> = column_plans
        .into_iter()
        .zip(slot_indices)
        .zip(column_stale_rows)
        .map(|((plan, indices), stale_rows)| CombinedFieldColumn {
            column: plan.column.to_string(),
            weight: plan.weight,
            indices,
            stale_rows,
        })
        .collect();
    metrics.record_parts_searched(
        columns
            .iter()
            .flat_map(|column| &column.indices)
            .map(|index| index.partition_count())
            .sum(),
    );

    // Fields share a tokenizer (validated above), so tokenize once.
    let (_, params) = reference_tokenizer.ok_or_else(|| match index_selection.requirement {
        // Not a user error: `EveryColumn` resolution already failed for any
        // column without an index, and `CombinedFieldsQuery::try_new` rejects
        // an empty column list, so reaching this means one of those two
        // guarantees broke.
        CombinedFieldsIndexRequirement::EveryColumn => DataFusionError::Internal(
            "combined_fields query reached execution with no target columns".to_string(),
        ),
        CombinedFieldsIndexRequirement::AtLeastOneColumn => DataFusionError::Execution(format!(
            "combined_fields requires an inverted index on at least one of {:?}",
            query.column_names().collect::<Vec<_>>()
        )),
    })?;
    let mut tokenizer = tokenizer_for_scan(&columns, &params)?;
    let tokens = try_collect_query_tokens(query.terms(), &mut tokenizer)?;
    record_tokenized_query(tokenized_query, &tokens);

    Ok(CombinedFieldsScan {
        columns,
        segments: all_segments,
        tokens,
        tokenizer,
    })
}

/// Reuse a cached tokenizer from an already-opened index whenever one is
/// available (preserving dictionary sharing for heavy tokenizers such as Jieba
/// on warm queries); only construct from persisted parameters when scoped
/// execution opened zero segments.
fn tokenizer_for_scan(
    columns: &[CombinedFieldColumn],
    fallback_params: &InvertedIndexParams,
) -> DataFusionResult<Box<dyn LanceTokenizer>> {
    if let Some(index) = columns.iter().find_map(|column| column.indices.first()) {
        Ok(index.tokenizer())
    } else {
        fallback_params.build().map_err(Into::into)
    }
}

impl ExecutionPlan for CombinedFieldsQueryExec {
    fn name(&self) -> &str {
        "CombinedFieldsQueryExec"
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.prefilter_source.execution_plan().into_iter().collect()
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
        let expected = self.children().len();
        if children.len() != expected {
            return Err(DataFusionError::Internal(format!(
                "CombinedFieldsQueryExec expected {expected} children, got {}",
                children.len()
            )));
        }
        let prefilter_source = match children.pop() {
            Some(source) => self.prefilter_source.with_execution_plan(source)?,
            None => PreFilterSource::None,
        };
        Ok(Arc::new(self.clone_with_prefilter_source(prefilter_source)))
    }

    #[instrument(name = "combined_fields_query_exec", level = "debug", skip_all)]
    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let query = self.query.clone();
        let index_name = self.index_name.clone();
        let tokenized_query = self.tokenized_query.clone();
        let params = self.params.clone();
        let stable_row_id_tiebreak = self.stable_row_id_tiebreak;
        let ds = self.dataset.clone();
        let prefilter_source = self.prefilter_source.clone();
        let preset_base_scorer = self.base_scorer.clone();
        let shared_scorer = self.shared_scorer.clone();
        let covered_fragments = self.covered_fragments.clone();
        let masks = PreFilterMasks::row_ids(self.overlay_block.clone(), self.external_mask.clone());
        let exec_metrics = self.metrics.clone();
        let metrics = Arc::new(
            FtsIndexMetrics::new(&self.metrics, partition)
                .with_read_budget(&self.dataset.session, &context),
        );
        let stream = stream::once(async move {
            let _timer = metrics.baseline_metrics.elapsed_compute().timer();
            let ds_for_scope = ds.clone();

            let selected_fragments = if preset_base_scorer.is_some() {
                covered_fragments.as_ref()
            } else {
                None
            };
            let CombinedFieldsScan {
                columns,
                segments: all_segments,
                tokens,
                ..
            } = open_combined_fields_scan(
                &ds,
                &query,
                selected_fragments,
                CombinedFieldsIndexSelection {
                    requirement: CombinedFieldsIndexRequirement::EveryColumn,
                    index_name: index_name.as_deref(),
                },
                // Nothing to subtract: this side either scores against index
                // statistics alone or against the scorer the flat sibling built,
                // and only that sibling folds a stale row in.
                &[],
                &tokenized_query,
                metrics.as_ref(),
            )
            .await?;
            // `all_segments` spans every target column, so this is also what
            // rejects two columns' indexes that disagree on the domain: their
            // postings are merged on the stored identifier alone.
            let address_domain = fts_segments_are_address_domain(&ds_for_scope, &all_segments)?;
            let completing_ties = fts_completes_cutoff_ties(&ds_for_scope);

            if preset_base_scorer.is_some()
                && covered_fragments
                    .as_ref()
                    .is_some_and(RoaringBitmap::is_empty)
            {
                return Ok::<_, DataFusionError>(RecordBatch::new_empty(FTS_SCHEMA.clone()));
            }

            // With mixed coverage the planner supplies the fragments every target
            // column indexes, and the scan is restricted to exactly those: the
            // rest go to the flat sibling. Otherwise the prefilter spans the union
            // of the target columns' segments.
            let mut pre_filter = match covered_fragments {
                Some(covered) => build_prefilter_restricted_to_fragments(
                    context.clone(),
                    partition,
                    &prefilter_source,
                    ds,
                    covered,
                    masks,
                    &exec_metrics,
                    // The whole FTS path is address domain
                    // (`fts_segments_are_address_domain`), so the masks pushed
                    // into the index's own search are read in that domain.
                    address_domain,
                )?,
                None => build_prefilter(
                    context.clone(),
                    partition,
                    &prefilter_source,
                    ds,
                    &all_segments,
                    masks,
                    &exec_metrics,
                    address_domain,
                )?,
            };
            let deleted_fragments = columns.iter().flat_map(|column| &column.indices).fold(
                roaring::RoaringBitmap::new(),
                |mut deleted, index| {
                    deleted |= index.deleted_fragments().clone();
                    deleted
                },
            );
            if !deleted_fragments.is_empty() {
                Arc::get_mut(&mut pre_filter)
                    .expect("prefilter just created")
                    .set_deleted_fragments(deleted_fragments);
            }
            let scorer = match (preset_base_scorer, shared_scorer) {
                (Some(scorer), _) => scorer,
                // A mixed plan routes the rows no index covers to a flat sibling,
                // so folding only this side's index statistics here would score the
                // two children against different `docCount'`/`docFreq'`/`avgdl'`.
                // Wait for the blend that describes the whole scanned corpus.
                (None, Some(shared_scorer)) => shared_scorer.wait().await?,
                (None, None) => {
                    let scorer_start = std::time::Instant::now();
                    let scorer = Arc::new(
                        build_combined_bm25_scorer(
                            &columns,
                            &tokens,
                            CombinedCorpusStats::IndexOnly,
                            Some(metrics.as_ref()),
                        )
                        .boxed()
                        .await?,
                    );
                    metrics.record_scorer_build(scorer_start.elapsed());
                    scorer
                }
            };

            pre_filter.wait_for_ready().await?;
            let columns = combined_columns_the_prefilter_may_match(
                &ds_for_scope,
                columns,
                &all_segments,
                pre_filter.as_ref(),
                address_domain,
                &metrics,
            )
            .await;
            // Hold a tie group at the cutoff whole so the survivors can be
            // ordered on the `_rowaddr` the plan sorts by; see
            // `fts_completes_cutoff_ties`.
            let stable_bounded = stable_row_id_tiebreak && params.limit.is_some();
            let search_params = match widen_limit_for_tie_rerank(
                params.limit,
                completing_ties && !stable_bounded,
            ) {
                widened if widened != params.limit => {
                    let mut widened_params = params.clone();
                    widened_params.limit = widened;
                    widened_params
                }
                _ => params.clone(),
            };
            let memory = stable_row_id_tiebreak
                .then(|| FtsSearchMemory::for_pool(context.memory_pool()))
                .flatten();
            let (doc_ids, scores) = if stable_bounded {
                let rank_key = indexed_stable_row_id_resolver(
                    ds_for_scope.clone(),
                    address_domain,
                    memory.clone(),
                );
                combined_fields_search_with_stable_row_ids(
                    &columns,
                    &tokens,
                    &search_params,
                    &query,
                    scorer.as_ref(),
                    pre_filter.clone(),
                    metrics.as_ref(),
                    rank_key,
                )
                .await
                .map_err(native_search_error)?
            } else {
                combined_fields_search(
                    &columns,
                    &tokens,
                    &search_params,
                    &query,
                    scorer.as_ref(),
                    pre_filter.clone(),
                    metrics.as_ref(),
                )
                .await?
            };
            // A tie larger than the widened cap cannot be ordered from what
            // came back, so complete it exactly rather than truncating it at an
            // arbitrary address.
            let (doc_ids, scores) = if !stable_bounded
                && cutoff_tie_unresolved(&scores, params.limit, search_params.limit)
            {
                let mut exact_params = params.clone();
                exact_params.limit = None;
                combined_fields_search(
                    &columns,
                    &tokens,
                    &exact_params,
                    &query,
                    scorer.as_ref(),
                    pre_filter,
                    metrics.as_ref(),
                )
                .await?
            } else {
                (doc_ids, scores)
            };
            // The one conversion boundary for this node: legacy segments
            // searched and merged in the row ids they store, and everything
            // above here -- the re-rank, the emitted `_rowaddr` column, the
            // take -- is in the address domain.
            let (doc_ids, scores) = if address_domain {
                (doc_ids, scores)
            } else {
                translate_legacy_row_ids_and_scores(&ds_for_scope, doc_ids, scores).await?
            };
            let (doc_ids, scores) = finalize_row_addrs_and_scores(
                doc_ids,
                scores,
                completing_ties && !stable_bounded,
                params.limit,
                (stable_row_id_tiebreak && !stable_bounded).then_some(ds_for_scope.as_ref()),
                memory.as_deref(),
            )
            .await
            .map_err(native_search_error)?;
            metrics.baseline_metrics.record_output(doc_ids.len());

            let batch = RecordBatch::try_new(
                FTS_SCHEMA.clone(),
                vec![
                    Arc::new(UInt64Array::from(doc_ids)),
                    Arc::new(Float32Array::from(scores)),
                ],
            )?;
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
    use crate::index::DatasetIndexExt;
    use arrow_array::{RecordBatchIterator, record_batch};
    use lance_index::IndexType;

    #[tokio::test]
    async fn tokenizer_for_scan_reuses_opened_index_and_falls_back_when_empty() {
        let batch = record_batch!(
            ("title", Utf8, ["alpha beta"]),
            ("body", Utf8, ["gamma delta"])
        )
        .unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let valid_params = InvertedIndexParams::default();
        for column in ["title", "body"] {
            dataset
                .create_index(&[column], IndexType::Inverted, None, &valid_params, true)
                .await
                .unwrap();
        }
        let query = CombinedFieldsQuery::try_new(
            "alpha".to_string(),
            vec!["title".to_string(), "body".to_string()],
        )
        .unwrap();
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = FtsIndexMetrics::new(&metrics_set, 0);
        let scan = open_combined_fields_scan(
            &dataset,
            &query,
            None,
            CombinedFieldsIndexSelection {
                requirement: CombinedFieldsIndexRequirement::EveryColumn,
                index_name: None,
            },
            &[],
            &OnceLock::new(),
            &metrics,
        )
        .await
        .unwrap();
        assert!(!scan.columns[0].indices.is_empty());

        // Passing invalid fallback params proves an opened index's cached
        // tokenizer is cloned rather than rebuilt from InvertedIndexParams.
        let invalid_params =
            InvertedIndexParams::default().base_tokenizer("nonexistent_tokenizer".to_string());
        let mut reused = tokenizer_for_scan(&scan.columns, &invalid_params)
            .expect("opened index tokenizer should be cloned without calling params.build()");
        let tokens = try_collect_query_tokens("alpha", &mut reused).unwrap();
        assert_eq!(tokens.len(), 1);

        // When scoped execution opens zero segments, parameter-based
        // construction is used.
        let empty_columns = vec![CombinedFieldColumn {
            column: "title".to_string(),
            weight: 1.0,
            indices: Vec::new(),
            stale_rows: None,
        }];
        let mut built = tokenizer_for_scan(&empty_columns, &valid_params)
            .expect("zero-segment scan should build tokenizer from params");
        assert_eq!(
            try_collect_query_tokens("alpha", &mut built).unwrap().len(),
            1
        );
        assert!(tokenizer_for_scan(&empty_columns, &invalid_params).is_err());
    }
}
