// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Connects plugins to top-k searches: nearest vectors and full text search.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt64Array};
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
use lance_index::scalar::inverted::query::{FtsQuery, FtsSearchParams, MatchQuery};
use lance_index::scalar::inverted::{
    DocumentGranularity, FtsIdentityDomain, MemBM25Scorer, fts_schema,
};
use lance_index::vector::{ApproxMode, Query, VECTOR_RESULT_SCHEMA};
use lance_index_api::{
    Arg, Call, ColumnSegment, Hints, IndexPlugin, IndexSegment, Literal, ROW, RankPlan, RankQuery,
    RankRequest, RowMask, SCORE, Score, bm25, function, hint,
};
use lance_linalg::distance::DistanceType;
use lance_select::RowAddrMask;
use lance_table::format::IndexMetadata;

use super::fts::rank_query;
use super::{PluginIndex, open_context, plugin_error, to_row_mask};
use crate::Dataset;
use crate::index::segment_coverage::{SegmentCoverage, SegmentRowDomain};
use crate::index::vector::vector_segments_are_address_domain;
use crate::io::exec::PreFilterSource;
use crate::io::exec::fts::SharedFtsScorer;
use crate::io::exec::fts::segments::fts_segments_are_address_domain;
use crate::io::exec::utils::{PreFilterMasks, build_prefilter};

/// What one search covers, and the plugin's plan for it.
///
/// One segment, unless the score spans several columns. Then no segment can tell
/// which rows are best, and the plugin ranks those of all columns as one.
#[derive(Clone)]
struct Search {
    segments: Vec<(IndexMetadata, ColumnSegment)>,
    plan: RankPlan,
}

/// A top-k search that a plugin agreed to run over some segments of an index,
/// or of several indices.
///
/// Emits at most k rows, best first. Rows no segment covers, and rows changed
/// since, are for other nodes to find.
#[derive(Clone)]
pub struct PluginRankExec {
    dataset: Arc<Dataset>,
    /// The index on each column of the query, all of one plugin.
    columns: Vec<PluginIndex>,
    searches: Vec<Search>,
    query: RankQuery,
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
        let vector = Arg::Literal(Literal::new(query.key.clone()));
        let nearest = RankQuery {
            score: Score::Call(Call::new(function, [Arg::Column(0), vector])),
            highest_first: false,
            filter: None,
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
        let columns = [(query.column.as_str(), segments)];
        Self::try_new(dataset, &columns, nearest, &hints, schema)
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
        let Some(column) = query.column.clone() else {
            return Ok(None);
        };
        // Lance applies the boost, so that a plugin only needs plain calls.
        let boost = query.boost;
        let query = FtsQuery::Match(query.clone().with_boost(1.0));
        Self::try_fts(dataset, &[(column, segments.to_vec())], &query, params)
            .await
            .map(|exec| exec.map(|exec| Self { boost, ..exec }))
    }

    /// Offer the whole of a full text query, with the segments of each column.
    pub async fn try_fts(
        dataset: &Arc<Dataset>,
        columns: &[(String, Vec<IndexMetadata>)],
        query: &FtsQuery,
        params: &FtsSearchParams,
    ) -> Result<Option<Self>> {
        if dataset.session.index_plugins().is_none() || params.phrase_slop.is_some() {
            return Ok(None);
        }
        for (_, segments) in columns {
            if !fts_segments_are_address_domain(dataset, segments)? {
                return Ok(None);
            }
        }
        let names = columns
            .iter()
            .map(|(column, _)| column.as_str())
            .collect::<Vec<_>>();
        let Some(query) = rank_query(query, &names) else {
            return Ok(None);
        };
        let columns = columns
            .iter()
            .map(|(column, segments)| (column.as_str(), segments.as_slice()))
            .collect::<Vec<_>>();
        let schema = fts_schema(DocumentGranularity::Row, FtsIdentityDomain::RowAddr);
        Self::try_new(dataset, &columns, query, &Hints::default(), schema)
            .await
            .map(|exec| {
                exec.map(|exec| Self {
                    k: params.limit,
                    address_domain: true,
                    ..exec
                })
            })
    }

    async fn try_new(
        dataset: &Arc<Dataset>,
        columns: &[(&str, &[IndexMetadata])],
        query: RankQuery,
        hints: &Hints,
        schema: SchemaRef,
    ) -> Result<Option<Self>> {
        let mut indices: Vec<PluginIndex> = Vec::with_capacity(columns.len());
        let mut all_segments = Vec::new();
        for (column, (name, selected)) in columns.iter().enumerate() {
            let Some(first) = selected.first() else {
                return Ok(None);
            };
            let Some(index) = PluginIndex::resolve(dataset, name, &first.name).await? else {
                return Ok(None);
            };
            if !indices
                .iter()
                .all(|other| Arc::ptr_eq(&other.plugin, &index.plugin))
            {
                return Ok(None);
            }
            for (metadata, segment) in &index.segments {
                if selected.iter().any(|other| other.uuid == metadata.uuid) {
                    let segment = segment.clone();
                    all_segments.push((metadata.clone(), ColumnSegment { column, segment }));
                }
            }
            indices.push(index);
        }
        let Some(index) = indices.first() else {
            return Ok(None);
        };
        let functions = |segment: &ColumnSegment| {
            let functions = index.query()?.functions(&segment.segment);
            functions.map_err(plugin_error)
        };
        for (_, segment) in &all_segments {
            let functions = functions(segment)?;
            if !query.all_calls(&mut |call| functions.contains(&call.function)) {
                return Ok(None);
            }
        }

        let groups = if columns.len() > 1 {
            vec![all_segments]
        } else {
            all_segments.into_iter().map(|one| vec![one]).collect()
        };
        let has_counts = query.all_calls(&mut |call| {
            [function::BM25, function::MATCHES].contains(&call.function.as_str())
        });
        let mut searches = Vec::with_capacity(groups.len());
        for segments in groups {
            let offered = segments
                .iter()
                .map(|(_, segment)| segment.clone())
                .collect::<Vec<_>>();
            let plan = index.query()?.plan_rank(&offered, &query, hints);
            let Some(plan) = plan.map_err(plugin_error)? else {
                return Ok(None);
            };
            if plan.needs_state && !has_counts {
                return Err(Error::not_supported(format!(
                    "index plugin '{}' asked for table-wide counts for a search that has none",
                    index.plugin.descriptor().name,
                )));
            }
            searches.push(Search { segments, plan });
        }
        Ok(Some(Self {
            dataset: dataset.clone(),
            columns: indices,
            searches,
            query,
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

    /// The plugin that every column's index belongs to.
    fn plugin(&self) -> &dyn IndexPlugin {
        // `try_new` rejects a query without columns.
        self.columns[0].plugin.as_ref()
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
    async fn state(&self, opened: &[Arc<dyn IndexSegment>]) -> Result<Option<Bytes>> {
        if !self.searches.iter().any(|search| search.plan.needs_state) {
            return Ok(None);
        }
        let statistics = match &self.shared_scorer {
            // The node that scores unindexed rows counted the indexed ones too.
            Some(scorer) => {
                let (scorer, _) = scorer.wait_with_prepared().await?;
                vec![to_statistics(&scorer)]
            }
            None => self.indexed_statistics(opened).await?,
        };
        bm25::encode(&statistics).map(Some).map_err(plugin_error)
    }

    /// The counts of the indexed rows, for each column.
    async fn indexed_statistics(
        &self,
        opened: &[Arc<dyn IndexSegment>],
    ) -> Result<Vec<bm25::Statistics>> {
        let states = opened
            .iter()
            .zip(&self.searches)
            .map(|(segment, search)| segment.rank_state(search.plan.query.clone()));
        let mut total = vec![bm25::Statistics::default(); self.columns.len()];
        for state in try_join_all(states).await.map_err(plugin_error)? {
            let columns = bm25::decode(&state).map_err(plugin_error)?;
            if columns.len() != total.len() {
                return Err(Error::internal(format!(
                    "index plugin '{}' returned counts for {} columns of {}",
                    self.plugin().descriptor().name,
                    columns.len(),
                    total.len()
                )));
            }
            for (total, column) in total.iter_mut().zip(&columns) {
                total.merge(column);
            }
        }
        Ok(total)
    }

    async fn open(&self, search: &Search) -> Result<Arc<dyn IndexSegment>> {
        if let [(metadata, segment)] = search.segments.as_slice() {
            let index = &self.columns[segment.column];
            return index.open(&self.dataset, metadata, &segment.segment).await;
        }
        // Not cached as a group. What is worth keeping is in the cache of each
        // of its segments.
        let contexts = search
            .segments
            .iter()
            .map(|(metadata, _)| open_context(&self.dataset, metadata));
        let contexts = try_join_all(contexts).await?;
        let segments = search
            .segments
            .iter()
            .map(|(_, segment)| segment.clone())
            .collect::<Vec<_>>();
        let query = self.columns[0].query()?;
        let opened = query.open_group(&segments, contexts).await;
        opened.map_err(plugin_error)
    }

    async fn open_all(&self) -> Result<Vec<Arc<dyn IndexSegment>>> {
        try_join_all(self.searches.iter().map(|search| self.open(search))).await
    }

    /// The counts of the indexed rows, for the node that scores the others.
    pub(crate) async fn indexed_scorer(&self) -> Result<MemBM25Scorer> {
        let mut statistics = self.indexed_statistics(&self.open_all().await?).await?;
        let (Some(statistics), true) = (statistics.pop(), statistics.is_empty()) else {
            return Err(Error::internal(
                "rows outside an index are only scored for one column at a time",
            ));
        };
        let documents_with_term = statistics.documents_with_term.into_iter();
        Ok(MemBM25Scorer::new(
            statistics.total_terms,
            statistics.documents as usize,
            documents_with_term
                .map(|(term, documents)| (term, documents as usize))
                .collect(),
        ))
    }

    /// The rows each segment may return, by search.
    ///
    /// The prefilter spans every segment. An update can move a row out of the
    /// fragments of one segment and into those of another, and only the second
    /// may then return it.
    async fn segment_masks(&self, prefilter: &RowAddrMask) -> Result<Vec<Vec<RowMask>>> {
        // Without stable row IDs, a row's ID is its address.
        let domain = if self.address_domain || !self.dataset.manifest.uses_stable_row_ids() {
            SegmentRowDomain::RowAddress
        } else {
            SegmentRowDomain::RowId
        };
        let mut by_segment = HashMap::new();
        for column in 0..self.columns.len() {
            let segments = self.searches.iter().flat_map(|search| &search.segments);
            let indices = segments
                .filter(|(_, segment)| segment.column == column)
                .map(|(metadata, _)| metadata)
                .collect::<Vec<_>>();
            let coverage = SegmentCoverage::resolve(&self.dataset, &indices, domain).await?;
            for (position, metadata) in indices.iter().enumerate() {
                let mask = match &coverage {
                    None => to_row_mask(prefilter),
                    Some(coverage) => {
                        let covered = coverage.allowed_row_mask(position).await?;
                        to_row_mask(&(prefilter.clone() & covered.as_ref().clone()))
                    }
                };
                by_segment.insert(metadata.uuid, mask);
            }
        }
        let masks = |search: &Search| {
            let segments = search.segments.iter();
            segments
                .map(|(metadata, _)| by_segment[&metadata.uuid].clone())
                .collect()
        };
        Ok(self.searches.iter().map(masks).collect())
    }

    fn hits(&self, batches: &[RecordBatch], masks: &[RowMask]) -> Result<Vec<(f32, u64)>> {
        let mut hits = Vec::new();
        for batch in batches {
            let (rows, scores) = rows_and_scores(batch)?;
            for (row, score) in rows.values().iter().zip(scores.values()) {
                // Lance alone answers for deleted and changed rows, so a plugin
                // that ignores the mask must not go unnoticed.
                if !masks.iter().any(|mask| mask.selects(*row)) {
                    return Err(Error::internal(format!(
                        "index plugin '{}' returned row {row}, which its search excluded",
                        self.plugin().descriptor().name
                    )));
                }
                hits.push((*score, *row));
            }
        }
        Ok(hits)
    }

    async fn search(&self, partition: usize, context: Arc<TaskContext>) -> Result<RecordBatch> {
        let indices = self
            .searches
            .iter()
            .flat_map(|search| &search.segments)
            .map(|(metadata, _)| metadata.clone())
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
        let opened = self.open_all().await?;
        let state = self.state(&opened).await?;
        prefilter.wait_for_ready().await?;
        let masks = self.segment_masks(prefilter.mask().as_ref()).await?;

        let mut searches = Vec::with_capacity(opened.len());
        for ((segment, search), masks) in opened.iter().zip(&self.searches).zip(masks) {
            let request = RankRequest {
                query: search.plan.query.clone(),
                k: self.k,
                masks: masks.clone(),
                state: state.clone().filter(|_| search.plan.needs_state),
            };
            let search = async move {
                let batches = segment.rank(request).await.map_err(plugin_error)?;
                let batches: Vec<_> = batches.try_collect().await.map_err(plugin_error)?;
                self.hits(&batches, &masks)
            };
            searches.push(search.boxed());
        }
        let mut hits = stream::iter(searches)
            .buffer_unordered(get_num_compute_intensive_cpus())
            .try_concat()
            .await?;
        hits.sort_unstable_by(|(a, a_row), (b, b_row)| {
            let by_score = if self.query.highest_first {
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
        let mut functions = Vec::new();
        self.query.all_calls(&mut |call| {
            if !functions.contains(&call.function) {
                functions.push(call.function.clone());
            }
            true
        });
        let segments = self.searches.iter().map(|search| search.segments.len());
        write!(
            f,
            "PluginRank: plugin={}, functions=[{}], columns={}, segments={}, k={:?}",
            self.plugin().descriptor().name,
            functions.join(", "),
            self.columns.len(),
            segments.sum::<usize>(),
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
