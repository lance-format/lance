// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact FTS segment selection and execution metrics.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, Gauge, Time,
};
use lance_datafusion::utils::{
    ExecutionPlanMetricsSetExt, INDEX_SEGMENTS_SKIPPED_METRIC, PARTITIONS_SEARCHED_METRIC,
};
use lance_index::metrics::MetricsCollector;
use lance_index::scalar::inverted::{DocumentGranularity, is_inverted_details_type};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use crate::Dataset;
use crate::index::DatasetIndexExt;
use crate::index::scalar::fetch_index_details;
use crate::index::scalar::inverted::{load_segment_details, load_segments, resolve_fts_field};
use crate::io::exec::utils::IndexMetrics;

/// Time spent resolving an exact ordered UUID selection to committed FTS segments.
pub const FTS_SEGMENT_BIND_DURATION_METRIC: &str = "fts_segment_bind_duration";

#[derive(Debug, Clone)]
pub(super) enum FtsSegmentSelection {
    AllCommitted,
    ExactResolved(Arc<[IndexMetadata]>),
    ExactUuids(Arc<[Uuid]>),
}

impl FtsSegmentSelection {
    pub(super) fn exact_uuids(mut uuids: Vec<Uuid>) -> Self {
        let mut seen = HashSet::with_capacity(uuids.len());
        uuids.retain(|uuid| seen.insert(*uuid));
        Self::ExactUuids(Arc::from(uuids))
    }

    pub(super) fn preset_segments(&self) -> Option<&[IndexMetadata]> {
        match self {
            Self::ExactResolved(segments) => Some(segments),
            Self::AllCommitted | Self::ExactUuids(_) => None,
        }
    }

    pub(super) fn searches_all_committed(&self) -> bool {
        matches!(self, Self::AllCommitted)
    }

    pub(super) async fn covers_all_committed(
        &self,
        dataset: &Dataset,
        resolved: &[IndexMetadata],
    ) -> DataFusionResult<bool> {
        if self.searches_all_committed() {
            return Ok(true);
        }
        let Some(first) = resolved.first() else {
            return Ok(false);
        };
        if resolved.iter().any(|segment| segment.name != first.name) {
            return Ok(false);
        }
        let committed = dataset.load_indices_by_name(&first.name).await?;
        let selected = resolved
            .iter()
            .map(|segment| segment.uuid)
            .collect::<HashSet<_>>();
        let committed = committed
            .iter()
            .map(|segment| segment.uuid)
            .collect::<HashSet<_>>();
        Ok(selected == committed)
    }

    pub(super) fn explicit_segment_uuids(&self) -> Option<Vec<Uuid>> {
        match self {
            Self::AllCommitted => None,
            Self::ExactResolved(segments) => {
                Some(segments.iter().map(|segment| segment.uuid).collect())
            }
            Self::ExactUuids(uuids) => Some(uuids.to_vec()),
        }
    }

    pub(super) async fn resolve(
        &self,
        dataset: &Dataset,
        column: &str,
        document_granularity: DocumentGranularity,
        segment_bind_duration: &Time,
    ) -> DataFusionResult<Arc<[IndexMetadata]>> {
        let segments = match self {
            Self::AllCommitted => load_segments(dataset, column, document_granularity)
                .await?
                .map(Arc::from)
                .ok_or_else(|| {
                    DataFusionError::Execution(format!(
                        "No Inverted index found for column {}",
                        column,
                    ))
                }),
            Self::ExactResolved(segments) => Ok(segments.clone()),
            Self::ExactUuids(uuids) => {
                let _timer = segment_bind_duration.timer();
                let dataset_version = dataset.version_id();
                if uuids.is_empty() {
                    return Err(DataFusionError::Execution(format!(
                        "Exact FTS segment selection for column {} at dataset version {} \
                         requires at least one segment UUID",
                        column, dataset_version
                    )));
                }

                // Bind UUIDs before choosing a logical index: a column can have
                // several FTS indices with different analyzers or granularities.
                let committed_segments = dataset.load_indices().await?;
                let mut segments_by_uuid = uuids
                    .iter()
                    .map(|uuid| (*uuid, None))
                    .collect::<HashMap<_, _>>();
                for segment in committed_segments.iter() {
                    if let Some(entry) = segments_by_uuid.get_mut(&segment.uuid)
                        && entry.replace(segment).is_some()
                    {
                        return Err(DataFusionError::Execution(format!(
                            "FTS metadata for column {} at dataset version {} contains duplicate \
                             segment UUID {}",
                            column, dataset_version, segment.uuid
                        )));
                    }
                }

                let field = resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
                let mut resolved: Vec<IndexMetadata> = Vec::with_capacity(uuids.len());
                for uuid in uuids.iter() {
                    let segment = segments_by_uuid.get(uuid).copied().flatten().ok_or_else(
                        || {
                            DataFusionError::Execution(format!(
                                "Requested FTS segment UUID {} for column {} is not committed in \
                             dataset version {}",
                                uuid, column, dataset_version
                            ))
                        },
                    )?;
                    if segment.keyed_field() != Some(field.final_field_id) {
                        return Err(DataFusionError::Execution(format!(
                            "Requested FTS segment UUID {uuid} at dataset version {dataset_version} \
                             does not index column {column} (field id {})",
                            field.final_field_id
                        )));
                    }
                    if let Some(first) = resolved.first() {
                        if segment.name != first.name {
                            return Err(DataFusionError::Execution(format!(
                                "Exact FTS segment selection for column {column} at dataset version \
                                 {dataset_version} must use one logical FTS index, but UUIDs {} \
                                 and {uuid} belong to indices '{}' and '{}'",
                                first.uuid, first.name, segment.name
                            )));
                        }
                        if !segment.declares_same_fields(first) {
                            return Err(DataFusionError::Execution(format!(
                                "FTS index '{}' has inconsistent fields across selected segments \
                                 {} and {uuid} at dataset version {dataset_version}",
                                first.name, first.uuid
                            )));
                        }
                    }
                    let details = fetch_index_details(dataset, column, segment).await?;
                    if !is_inverted_details_type(&details.type_url) {
                        return Err(DataFusionError::Execution(format!(
                            "Requested FTS segment UUID {uuid} for column {column} at dataset \
                             version {dataset_version} is not an inverted index (type '{}')",
                            details.type_url
                        )));
                    }
                    resolved.push(segment.clone());
                }
                Ok(Arc::from(resolved))
            }
        }?;
        let details = load_segment_details(dataset, column, &segments).await?;
        let indexed_granularity = DocumentGranularity::try_from(details.document_granularity)?;
        if indexed_granularity != document_granularity {
            return Err(DataFusionError::Execution(format!(
                "FTS segments selected for column {column} use {indexed_granularity:?} document \
                 granularity, but the query was resolved as {document_granularity:?}"
            )));
        }
        Ok(segments)
    }
}

pub struct FtsIndexMetrics {
    pub(super) index_metrics: IndexMetrics,
    partitions_searched: Count,
    segments_skipped: Count,
    /// Wall time (ms) of the exec-local `build_global_bm25_scorer`
    /// fallback; zero when a preset base scorer was injected.
    scorer_build_ms: Gauge,
    pub(super) segment_bind_duration: Time,
    pub(super) baseline_metrics: BaselineMetrics,
}

impl FtsIndexMetrics {
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            index_metrics: IndexMetrics::new(metrics, partition),
            partitions_searched: metrics.new_count(PARTITIONS_SEARCHED_METRIC, partition),
            segments_skipped: metrics.new_count(INDEX_SEGMENTS_SKIPPED_METRIC, partition),
            scorer_build_ms: metrics.new_gauge("scorer_build_ms", partition),
            segment_bind_duration: metrics.new_time(FTS_SEGMENT_BIND_DURATION_METRIC, partition),
            baseline_metrics: BaselineMetrics::new(metrics, partition),
        }
    }

    pub fn record_parts_searched(&self, num_parts: usize) {
        self.partitions_searched.add(num_parts);
    }

    pub fn record_segments_skipped(&self, num_segments: usize) {
        self.segments_skipped.add(num_segments);
    }

    pub fn record_scorer_build(&self, elapsed: std::time::Duration) {
        self.scorer_build_ms.set(elapsed.as_millis() as usize);
    }
}

impl MetricsCollector for FtsIndexMetrics {
    fn record_parts_loaded(&self, num_parts: usize) {
        self.index_metrics.record_parts_loaded(num_parts);
    }

    fn record_index_loads(&self, num_indexes: usize) {
        self.index_metrics.record_index_loads(num_indexes);
    }

    fn record_comparisons(&self, num_comparisons: usize) {
        self.index_metrics.record_comparisons(num_comparisons);
    }

    fn record_index_cache_hits(&self, num_hits: usize) {
        self.index_metrics.record_index_cache_hits(num_hits);
    }

    fn record_index_cache_misses(&self, num_misses: usize) {
        self.index_metrics.record_index_cache_misses(num_misses);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{RecordBatchIterator, record_batch};
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::ExecutionPlan;
    use lance_index::IndexType;
    use lance_index::scalar::inverted::InvertedIndexParams;
    use lance_index::scalar::inverted::query::{
        BooleanQuery, FtsQuery, FtsSearchParams, MatchQuery, Occur, PhraseQuery,
    };
    use rstest::rstest;

    use crate::dataset::WriteParams;
    use crate::index::DatasetIndexExt;
    use crate::io::exec::PreFilterSource;
    use crate::io::exec::fts::tests::{assert_execution_error, execute_results, metric_value};
    use crate::io::exec::fts::{CompoundQueryExec, MatchQueryExec, PhraseQueryExec};

    #[cfg_attr(coverage, coverage(off))]
    async fn named_indices() -> (Dataset, Vec<IndexMetadata>, Vec<IndexMetadata>) {
        let batch = record_batch!(
            (
                "text",
                Utf8,
                vec![
                    Some("HELLO WORLD"),
                    Some("hello"),
                    Some("hello world"),
                    None,
                    Some(""),
                    None
                ]
            ),
            ("other", Utf8, vec!["other"; 6])
        )
        .unwrap();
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
        let mut indices = Vec::with_capacity(2);
        for (name, is_lower_case) in [("sensitive", false), ("folded", true)] {
            let params = InvertedIndexParams::default()
                .with_position(true)
                .lower_case(is_lower_case)
                .stem(false)
                .remove_stop_words(false);
            let mut segments = Vec::with_capacity(3);
            for fragment in dataset.get_fragments() {
                segments.push(
                    dataset
                        .create_index_builder(&["text"], IndexType::Inverted, &params)
                        .name(name.to_string())
                        .fragments(vec![fragment.id() as u32])
                        .execute_uncommitted()
                        .await
                        .unwrap(),
                );
            }
            dataset
                .commit_existing_index_segments(name, "text", segments.clone())
                .await
                .unwrap();
            indices.push(segments);
        }
        let folded = indices.pop().unwrap();
        let sensitive = indices.pop().unwrap();
        (dataset, sensitive, folded)
    }

    #[rstest]
    #[case::match_query(false)]
    #[case::phrase_query(true)]
    #[tokio::test]
    async fn non_default_index_uuids(#[case] is_phrase: bool) {
        let (dataset, sensitive, folded) = named_indices().await;
        let dataset = Arc::new(dataset);
        assert_eq!(
            load_segments(&dataset, "text", DocumentGranularity::Row)
                .await
                .unwrap()
                .unwrap()[0]
                .name,
            "sensitive"
        );
        let plan =
            |segments: Vec<IndexMetadata>, is_uuid_selection: bool| -> Arc<dyn ExecutionPlan> {
                let uuids = segments.iter().map(|segment| segment.uuid).collect();
                let params = FtsSearchParams::default().with_fuzziness(Some(0));
                macro_rules! leaf {
                    ($exec:ty, $query:expr) => {{
                        let query = $query
                            .with_column(Some("text".into()))
                            .with_document_granularity(DocumentGranularity::Row);
                        if is_uuid_selection {
                            Arc::new(
                                <$exec>::new_with_segment_uuids(
                                    dataset.clone(),
                                    query,
                                    params,
                                    PreFilterSource::None,
                                    uuids,
                                )
                                .unwrap(),
                            )
                        } else {
                            Arc::new(
                                <$exec>::new_with_segments(
                                    dataset.clone(),
                                    query,
                                    params,
                                    PreFilterSource::None,
                                    segments,
                                )
                                .unwrap(),
                            )
                        }
                    }};
                }
                if is_phrase {
                    leaf!(PhraseQueryExec, PhraseQuery::new("hello world".into()))
                } else {
                    leaf!(
                        MatchQueryExec,
                        MatchQuery::new("hello".into()).with_fuzziness(Some(0))
                    )
                }
            };
        let default = execute_results(plan(sensitive, false).as_ref())
            .await
            .unwrap();
        let expected = execute_results(plan(folded.clone(), false).as_ref())
            .await
            .unwrap();
        assert_eq!(expected.len(), if is_phrase { 2 } else { 3 });
        assert_eq!(default.len() + 1, expected.len());
        let uuids = plan(folded.clone(), true);
        drop(uuids.execute(0, Arc::new(TaskContext::default())).unwrap());
        assert_eq!(
            metric_value(uuids.as_ref(), FTS_SEGMENT_BIND_DURATION_METRIC),
            0
        );
        assert_eq!(execute_results(uuids.as_ref()).await.unwrap(), expected);

        // A reversed subset still uses its own local BM25 statistics.
        let selected = vec![folded[1].clone(), folded[0].clone(), folded[1].clone()];
        let expected = execute_results(plan(selected[..2].to_vec(), false).as_ref())
            .await
            .unwrap();
        assert_eq!(
            execute_results(plan(selected, true).as_ref())
                .await
                .unwrap(),
            expected
        );
    }

    #[tokio::test]
    async fn non_default_compound_index_uuids() {
        let (dataset, sensitive, folded) = named_indices().await;
        let dataset = Arc::new(dataset);
        let query: FtsQuery = BooleanQuery::new(["hello", "world"].map(|term| {
            (
                Occur::Must,
                MatchQuery::new(term.into())
                    .with_column(Some("text".into()))
                    .with_fuzziness(Some(0))
                    .into(),
            )
        }))
        .into();
        let params = FtsSearchParams::default().with_fuzziness(Some(0));
        let resolved = |segments| {
            CompoundQueryExec::new_with_segments(
                dataset.clone(),
                query.clone(),
                params.clone(),
                PreFilterSource::None,
                segments,
            )
        };
        let default = execute_results(&resolved(sensitive)).await.unwrap();
        let expected = execute_results(&resolved(folded.clone())).await.unwrap();
        assert_eq!(default.len(), 1);
        assert_eq!(expected.len(), 2);
        let plan = CompoundQueryExec::new_with_segment_uuids(
            dataset,
            query,
            params,
            PreFilterSource::None,
            folded.iter().map(|segment| segment.uuid).collect(),
        );
        assert_eq!(execute_results(&plan).await.unwrap(), expected);
    }

    #[tokio::test]
    async fn exact_selection_uses_its_logical_index_for_coverage() {
        let (dataset, sensitive, folded) = named_indices().await;
        let pre_resolved = FtsSegmentSelection::ExactResolved(Arc::from(folded.clone()));
        assert!(
            pre_resolved
                .covers_all_committed(&dataset, &folded)
                .await
                .unwrap()
        );
        let selection = FtsSegmentSelection::exact_uuids(vec![
            folded[1].uuid,
            folded[0].uuid,
            folded[1].uuid,
            folded[2].uuid,
        ]);
        let metrics = FtsIndexMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let resolved = selection
            .resolve(
                &dataset,
                "text",
                DocumentGranularity::Row,
                &metrics.segment_bind_duration,
            )
            .await
            .unwrap();
        assert_eq!(
            resolved
                .iter()
                .map(|segment| segment.uuid)
                .collect::<Vec<_>>(),
            vec![folded[1].uuid, folded[0].uuid, folded[2].uuid]
        );
        assert!(
            selection
                .covers_all_committed(&dataset, &resolved)
                .await
                .unwrap()
        );
        assert!(
            !selection
                .covers_all_committed(&dataset, &folded[..1])
                .await
                .unwrap()
        );
        assert!(
            !selection
                .covers_all_committed(&dataset, &[folded[0].clone(), sensitive[1].clone()])
                .await
                .unwrap()
        );
    }

    #[derive(Debug)]
    enum InvalidSelection {
        MixedNames,
        WrongColumn,
        WrongGranularity,
        NotInverted,
    }

    #[rstest]
    #[case::mixed_names(InvalidSelection::MixedNames)]
    #[case::wrong_column(InvalidSelection::WrongColumn)]
    #[case::wrong_granularity(InvalidSelection::WrongGranularity)]
    #[case::not_inverted(InvalidSelection::NotInverted)]
    #[tokio::test]
    async fn incompatible_exact_uuids(#[case] invalid: InvalidSelection) {
        let (mut dataset, sensitive, folded) = named_indices().await;
        let mut uuids = vec![folded[0].uuid];
        let mut column = "text";
        let mut granularity = DocumentGranularity::Row;
        let expected = match invalid {
            InvalidSelection::MixedNames => {
                uuids.push(sensitive[1].uuid);
                "one logical FTS index"
            }
            InvalidSelection::WrongColumn => {
                column = "other";
                "does not index column other"
            }
            InvalidSelection::WrongGranularity => {
                granularity = DocumentGranularity::ListElement;
                "use Row document granularity"
            }
            InvalidSelection::NotInverted => {
                dataset
                    .create_index(
                        &["text"],
                        IndexType::BTree,
                        Some("btree".into()),
                        &lance_index::scalar::ScalarIndexParams::default(),
                        false,
                    )
                    .await
                    .unwrap();
                uuids = vec![dataset.load_indices_by_name("btree").await.unwrap()[0].uuid];
                "is not an inverted index"
            }
        };
        let metrics = FtsIndexMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let error = FtsSegmentSelection::exact_uuids(uuids)
            .resolve(
                &dataset,
                column,
                granularity,
                &metrics.segment_bind_duration,
            )
            .await
            .unwrap_err();
        assert_execution_error(error, expected);
    }

    #[tokio::test]
    async fn exact_uuids_use_execution_snapshot() {
        let (mut dataset, _, folded) = named_indices().await;
        let snapshot = dataset.clone();
        let selection = FtsSegmentSelection::exact_uuids(vec![folded[0].uuid]);
        dataset.drop_index("folded").await.unwrap();
        let metrics = FtsIndexMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
        let resolved = selection
            .resolve(
                &snapshot,
                "text",
                DocumentGranularity::Row,
                &metrics.segment_bind_duration,
            )
            .await
            .unwrap();
        assert_eq!(resolved[0].uuid, folded[0].uuid);
        let error = selection
            .resolve(
                &dataset,
                "text",
                DocumentGranularity::Row,
                &metrics.segment_bind_duration,
            )
            .await
            .unwrap_err();
        assert_execution_error(
            error,
            &format!("not committed in dataset version {}", dataset.version_id()),
        );
    }
}
