// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Connects plugins to top-k searches: nearest vectors and full text search.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::SchemaRef;
use bytes::Bytes;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning, PhysicalExpr};
use futures::future::try_join_all;
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::query::{FtsSearchParams, MatchQuery, Operator};
use lance_index::scalar::inverted::{
    DocumentGranularity, FtsIdentityDomain, MemBM25Scorer, fts_schema,
};
use lance_index::vector::{ApproxMode, Query, VECTOR_RESULT_SCHEMA};
use lance_index_api::{
    Clause, Hints, IndexSegment, Literal, ROW, RankPlan, RankRequest, RowMask, SCORE, bm25,
    function, hint,
};
use lance_linalg::distance::DistanceType;
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;

use super::{PluginIndex, plugin_error, to_row_mask};
use crate::Dataset;
use crate::index::segment_coverage::{SegmentCoverage, SegmentRowDomain};
use crate::index::vector::vector_segments_are_address_domain;
use crate::io::exec::PreFilterSource;
use crate::io::exec::fts::SharedFtsScorer;
use crate::io::exec::fts::segments::fts_segments_are_address_domain;
use crate::io::exec::utils::{PreFilterMasks, build_prefilter};

/// A top-k search that a plugin agreed to run over some segments of an index.
///
/// Emits at most k rows, best first. Rows no segment covers, and rows changed
/// since, are for other nodes to find.
#[derive(Clone)]
pub struct PluginRankExec {
    dataset: Arc<Dataset>,
    index: PluginIndex,
    /// One for each segment, which can differ in format version.
    plans: Vec<RankPlan>,
    clause: Clause,
    k: Option<usize>,
    boost: f32,
    /// Whether the segments identify rows by address rather than by stable ID.
    address_domain: bool,
    prefilter_source: PreFilterSource,
    masks: PreFilterMasks,
    shared_scorer: Option<Arc<SharedFtsScorer>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl PluginRankExec {
    /// Offer a vector search over `segments`, which all belong to one index.
    pub async fn try_vector(
        dataset: &Arc<Dataset>,
        segments: &[IndexMetadata],
        query: &Query,
    ) -> Result<Option<Self>> {
        // These ask for more than the nearest k, or for another algorithm.
        if query.lower_bound.is_some() || query.upper_bound.is_some() || query.ef.is_some() {
            return Ok(None);
        }
        let function = match query.metric_type {
            Some(DistanceType::L2) => function::L2,
            Some(DistanceType::Cosine) => function::COSINE,
            Some(DistanceType::Dot) => function::DOT,
            _ => return Ok(None),
        };
        let address_domain = vector_segments_are_address_domain(segments)?;
        if address_domain && dataset.manifest.uses_stable_row_ids() {
            return Ok(None);
        }
        let clause = Clause {
            function: function.to_string(),
            key_arg: 0,
            args: vec![Literal::new(query.key.clone())],
        };
        let approx_mode = match query.approx_mode {
            ApproxMode::Fast => "fast",
            ApproxMode::Normal => "normal",
            ApproxMode::Accurate => "accurate",
        };
        let mut hints = Hints::from([
            (
                hint::MIN_PARTITIONS.to_string(),
                query.minimum_nprobes.to_string(),
            ),
            (
                hint::SEARCH_EFFORT.to_string(),
                query.search_effort.to_string(),
            ),
            (hint::APPROX_MODE.to_string(), approx_mode.to_string()),
        ]);
        if let Some(max) = query.maximum_nprobes {
            hints.insert(hint::MAX_PARTITIONS.to_string(), max.to_string());
        }
        let k = query.k * query.refine_factor.unwrap_or(1) as usize;
        let schema = VECTOR_RESULT_SCHEMA.clone();
        Self::try_new(dataset, &query.column, segments, clause, &hints, schema)
            .await
            .map(|exec| {
                exec.map(|exec| Self {
                    k: Some(k),
                    address_domain,
                    ..exec
                })
            })
    }

    /// Offer a match query over `segments`, which all belong to one index.
    pub async fn try_match(
        dataset: &Arc<Dataset>,
        segments: &[IndexMetadata],
        query: &MatchQuery,
        params: &FtsSearchParams,
    ) -> Result<Option<Self>> {
        let Some(column) = query.column.as_deref() else {
            return Ok(None);
        };
        if dataset.session.index_plugins().is_none()
            || params.phrase_slop.is_some()
            || query
                .document_granularity
                .is_some_and(|granularity| granularity.is_list_element())
        {
            return Ok(None);
        }
        if query.expands_vocabulary() || !fts_segments_are_address_domain(dataset, segments)? {
            return Ok(None);
        }
        let operator = match query.operator {
            Operator::And => "and",
            Operator::Or => "or",
        };
        let text = |value: &str| {
            Literal::new(Arc::new(StringArray::from(vec![value.to_string()])) as ArrayRef)
        };
        let clause = Clause {
            function: function::BM25.to_string(),
            key_arg: 0,
            args: vec![text(&query.terms), text(operator)],
        };
        let schema = fts_schema(DocumentGranularity::Row, FtsIdentityDomain::RowAddr);
        let hints = Hints::default();
        Self::try_new(dataset, column, segments, clause, &hints, schema)
            .await
            .map(|exec| {
                exec.map(|exec| Self {
                    k: params.limit,
                    boost: query.boost,
                    address_domain: true,
                    ..exec
                })
            })
    }

    async fn try_new(
        dataset: &Arc<Dataset>,
        column: &str,
        segments: &[IndexMetadata],
        clause: Clause,
        hints: &Hints,
        schema: SchemaRef,
    ) -> Result<Option<Self>> {
        let Some(first) = segments.first() else {
            return Ok(None);
        };
        let Some(mut index) = PluginIndex::resolve(dataset, column, &first.name).await? else {
            return Ok(None);
        };
        index
            .segments
            .retain(|(index, _)| segments.iter().any(|segment| segment.uuid == index.uuid));
        let query = index.query()?;
        let mut plans = Vec::with_capacity(index.segments.len());
        for (_, meta) in &index.segments {
            let plan = query
                .plan_rank(meta, &clause, hints)
                .map_err(plugin_error)?;
            let Some(plan) = plan else {
                return Ok(None);
            };
            if plan.needs_state && clause.function != function::BM25 {
                return Err(Error::not_supported(format!(
                    "index plugin '{}' asked for table-wide counts for '{}', which has none",
                    index.plugin.descriptor().name,
                    clause.function
                )));
            }
            plans.push(plan);
        }
        Ok(Some(Self {
            dataset: dataset.clone(),
            index,
            plans,
            clause,
            k: None,
            boost: 1.0,
            address_domain: false,
            prefilter_source: PreFilterSource::None,
            masks: PreFilterMasks::default(),
            shared_scorer: None,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }

    /// Restrict the search to rows that pass the filter and are up to date.
    pub(crate) fn with_prefilter(self, source: PreFilterSource, masks: PreFilterMasks) -> Self {
        Self {
            prefilter_source: source,
            masks,
            ..self
        }
    }

    /// Take the table-wide counts from the node that scores unindexed rows.
    pub(crate) fn with_shared_scorer(self, scorer: Option<Arc<SharedFtsScorer>>) -> Self {
        Self {
            shared_scorer: scorer,
            metrics: ExecutionPlanMetricsSet::new(),
            ..self
        }
    }

    pub(crate) fn shared_scorer(&self) -> Option<&Arc<SharedFtsScorer>> {
        self.shared_scorer.as_ref()
    }

    /// The counts that scores depend on, over indexed and unindexed rows.
    async fn state(&self, segments: &[Arc<dyn IndexSegment>]) -> Result<Option<Bytes>> {
        if !self.plans.iter().any(|plan| plan.needs_state) {
            return Ok(None);
        }
        let statistics = match &self.shared_scorer {
            // The node that scores unindexed rows counted the indexed ones too.
            Some(scorer) => {
                let (scorer, _) = scorer.wait_with_prepared().await?;
                to_statistics(&scorer)
            }
            None => self.indexed_statistics(segments).await?,
        };
        statistics.encode().map(Some).map_err(plugin_error)
    }

    async fn indexed_statistics(
        &self,
        segments: &[Arc<dyn IndexSegment>],
    ) -> Result<bm25::Statistics> {
        let states = segments
            .iter()
            .zip(&self.plans)
            .map(|(segment, plan)| segment.rank_state(plan.query.clone()));
        let mut total = bm25::Statistics::default();
        for state in try_join_all(states).await.map_err(plugin_error)? {
            total.merge(&bm25::Statistics::decode(&state).map_err(plugin_error)?);
        }
        Ok(total)
    }

    async fn open_segments(&self) -> Result<Vec<Arc<dyn IndexSegment>>> {
        let segments = self.index.segments.iter();
        try_join_all(segments.map(|(index, meta)| self.index.open(&self.dataset, index, meta)))
            .await
    }

    /// The counts of the indexed rows, for the node that scores the others.
    pub(crate) async fn indexed_scorer(&self) -> Result<MemBM25Scorer> {
        let segments = self.open_segments().await?;
        let statistics = self.indexed_statistics(&segments).await?;
        let documents_with_term = statistics.documents_with_term.into_iter();
        Ok(MemBM25Scorer::new(
            statistics.total_terms,
            statistics.documents as usize,
            documents_with_term
                .map(|(term, documents)| (term, documents as usize))
                .collect(),
        ))
    }

    /// The rows each segment may return.
    ///
    /// The prefilter spans every segment. An update can move a row out of the
    /// fragments of one segment and into those of another, and only the second
    /// may then return it.
    async fn segment_masks(
        &self,
        indices: &[IndexMetadata],
        prefilter: &RowAddrMask,
    ) -> Result<Vec<RowMask>> {
        let domain = if self.address_domain {
            SegmentRowDomain::RowAddress
        } else {
            SegmentRowDomain::RowId
        };
        let refs = indices.iter().collect::<Vec<_>>();
        let Some(coverage) = SegmentCoverage::resolve(&self.dataset, &refs, domain).await? else {
            return Ok(vec![to_row_mask(prefilter); indices.len()]);
        };
        try_join_all((0..indices.len()).map(|segment| {
            let coverage = &coverage;
            async move {
                let covered = coverage.allowed_row_mask(segment).await?;
                Ok(to_row_mask(&(prefilter.clone() & covered.as_ref().clone())))
            }
        }))
        .await
    }

    fn hits(&self, batches: &[RecordBatch], mask: &RowMask) -> Result<Vec<(f32, u64)>> {
        let mut hits = Vec::new();
        for batch in batches {
            let (rows, scores) = rows_and_scores(batch)?;
            for (row, score) in rows.values().iter().zip(scores.values()) {
                // Lance alone answers for deleted and changed rows, so a plugin
                // that ignores the mask must not go unnoticed.
                if !mask.selects(*row) {
                    return Err(Error::internal(format!(
                        "index plugin '{}' returned row {row}, which its search excluded",
                        self.index.plugin.descriptor().name
                    )));
                }
                hits.push((*score, *row));
            }
        }
        Ok(hits)
    }

    async fn search(&self, partition: usize, context: Arc<TaskContext>) -> Result<RecordBatch> {
        let (metas, plans) = (&self.index.segments, &self.plans);
        let indices = metas
            .iter()
            .map(|(index, _)| index.clone())
            .collect::<Vec<_>>();
        let prefilter = build_prefilter(
            context,
            partition,
            &self.prefilter_source,
            self.dataset.clone(),
            &indices,
            self.masks.clone(),
            &self.metrics,
            self.address_domain,
        )?;
        let segments = self.open_segments().await?;
        let state = self.state(&segments).await?;
        prefilter.wait_for_ready().await?;
        let masks = self
            .segment_masks(&indices, prefilter.mask().as_ref())
            .await?;

        let mut searches = Vec::with_capacity(segments.len());
        for ((segment, plan), mask) in segments.iter().zip(plans).zip(masks) {
            let request = RankRequest {
                query: plan.query.clone(),
                k: self.k,
                mask: mask.clone(),
                state: state.clone().filter(|_| plan.needs_state),
            };
            let search = async move {
                let batches = segment.rank(request).await.map_err(plugin_error)?;
                let batches: Vec<_> = batches.try_collect().await.map_err(plugin_error)?;
                self.hits(&batches, &mask)
            };
            searches.push(search.boxed());
        }
        let mut hits = stream::iter(searches)
            .buffer_unordered(get_num_compute_intensive_cpus())
            .try_concat()
            .await?;
        let highest_first = self.clause.function == function::BM25;
        hits.sort_unstable_by(|(a, a_row), (b, b_row)| {
            let by_score = if highest_first {
                b.total_cmp(a)
            } else {
                a.total_cmp(b)
            };
            by_score.then(a_row.cmp(b_row))
        });
        hits.truncate(self.k.unwrap_or(usize::MAX));

        let scores = hits.iter().map(|(score, _)| score * self.boost);
        let scores = Arc::new(Float32Array::from_iter_values(scores)) as ArrayRef;
        let rows = Arc::new(UInt64Array::from_iter_values(
            hits.iter().map(|(_, row)| *row),
        ));
        let schema = self.schema();
        let columns = schema
            .fields()
            .iter()
            .map(|field| match field.data_type() {
                arrow_schema::DataType::Float32 => scores.clone(),
                _ => rows.clone() as ArrayRef,
            })
            .collect();
        Ok(RecordBatch::try_new(schema, columns)?)
    }
}

fn to_statistics(scorer: &MemBM25Scorer) -> bm25::Statistics {
    bm25::Statistics {
        documents: scorer.num_docs as u64,
        total_terms: scorer.total_tokens,
        documents_with_term: scorer
            .token_docs
            .iter()
            .map(|(term, documents)| (term.clone(), *documents as u64))
            .collect(),
    }
}

fn rows_and_scores(batch: &RecordBatch) -> Result<(&UInt64Array, &Float32Array)> {
    let column = |name: &str| {
        batch
            .column_by_name(name)
            .filter(|column| column.null_count() == 0)
            .ok_or_else(|| {
                Error::internal(format!(
                    "an index plugin's search must return '{name}' without NULLs, got {:?}",
                    batch.schema()
                ))
            })
    };
    let wrong_type = || Error::internal("an index plugin's search returned a wrong column type");
    Ok((
        column(ROW)?
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(wrong_type)?,
        column(SCORE)?
            .as_primitive_opt::<Float32Type>()
            .ok_or_else(wrong_type)?,
    ))
}

impl std::fmt::Debug for PluginRankExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.fmt_as(DisplayFormatType::Verbose, f)
    }
}

impl DisplayAs for PluginRankExec {
    fn fmt_as(
        &self,
        _format: DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        write!(
            f,
            "PluginRank: plugin={}, function={}, segments={}, k={:?}",
            self.index.plugin.descriptor().name,
            self.clause.function,
            self.index.segments.len(),
            self.k
        )
    }
}

impl ExecutionPlan for PluginRankExec {
    fn name(&self) -> &str {
        "PluginRankExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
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
        if children.len() != self.children().len() {
            return Err(DataFusionError::Internal(format!(
                "PluginRankExec has {} children, got {}",
                self.children().len(),
                children.len()
            )));
        }
        let prefilter_source = match children.pop() {
            Some(child) => self.prefilter_source.with_execution_plan(child)?,
            None => PreFilterSource::None,
        };
        Ok(Arc::new(Self {
            prefilter_source,
            metrics: ExecutionPlanMetricsSet::new(),
            ..self.as_ref().clone()
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let node = self.clone();
        let stream = stream::once(async move {
            let batch = node.search(partition, context).await?;
            metrics.record_output(batch.num_rows());
            Ok(batch)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream.boxed(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}
