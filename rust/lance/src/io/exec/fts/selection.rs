// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exact FTS segment selection and execution metrics.

use std::collections::{BTreeMap, HashMap, HashSet};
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
use lance_io::read_budget::BudgetReader;
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use crate::Dataset;
use crate::index::DatasetIndexExt;
use crate::index::field_dependencies::input_field_ids;
use crate::index::scalar::fetch_index_details;
use crate::index::scalar::inverted::{
    load_segment_details, load_segments_with_index_name, resolve_fts_field,
};
use crate::io::exec::utils::IndexMetrics;
use crate::session::Session;

/// Time spent resolving an exact ordered UUID selection to committed FTS segments.
pub const FTS_SEGMENT_BIND_DURATION_METRIC: &str = "fts_segment_bind_duration";

#[derive(Debug, Clone)]
pub(super) struct FtsSegmentSelection {
    mode: FtsSegmentSelectionMode,
    index_name: Option<String>,
    partition_scopes: Option<BTreeMap<Uuid, Vec<u64>>>,
}

#[derive(Debug, Clone)]
enum FtsSegmentSelectionMode {
    AllCommitted,
    ExactResolved(Arc<[IndexMetadata]>),
    ExactUuids(Arc<[Uuid]>),
}

impl FtsSegmentSelection {
    pub(super) fn all_committed() -> Self {
        Self {
            mode: FtsSegmentSelectionMode::AllCommitted,
            index_name: None,
            partition_scopes: None,
        }
    }

    pub(super) fn exact_resolved(segments: Arc<[IndexMetadata]>) -> Self {
        Self {
            mode: FtsSegmentSelectionMode::ExactResolved(segments),
            index_name: None,
            partition_scopes: None,
        }
    }

    pub(super) fn with_index_name(mut self, index_name: String) -> DataFusionResult<Self> {
        validate_index_name(&index_name, self.preset_segments())?;
        self.index_name = Some(index_name);
        Ok(self)
    }

    pub(super) fn index_name(&self) -> Option<&str> {
        self.index_name.as_deref()
    }

    pub(super) fn exact_uuids(mut uuids: Vec<Uuid>) -> Self {
        let mut seen = HashSet::with_capacity(uuids.len());
        uuids.retain(|uuid| seen.insert(*uuid));
        Self {
            mode: FtsSegmentSelectionMode::ExactUuids(Arc::from(uuids)),
            index_name: None,
            partition_scopes: None,
        }
    }

    pub(super) fn with_partition_scopes(
        mut self,
        scopes: BTreeMap<Uuid, Vec<u64>>,
    ) -> DataFusionResult<Self> {
        if scopes.is_empty() {
            self.partition_scopes = None;
            return Ok(self);
        }
        let Some(selected_uuids) = self.explicit_segment_uuids() else {
            return Err(DataFusionError::Plan(
                "FTS segment_partition_scopes requires an explicit segment selection".to_string(),
            ));
        };
        let selected_set: HashSet<Uuid> = selected_uuids.into_iter().collect();
        let mut normalized = BTreeMap::new();
        for (uuid, mut ids) in scopes {
            if !selected_set.contains(&uuid) {
                return Err(DataFusionError::Plan(format!(
                    "FTS segment_partition_scopes references unselected segment {uuid}"
                )));
            }
            if ids.is_empty() {
                return Err(DataFusionError::Plan(format!(
                    "FTS segment_partition_scopes for segment {uuid} must not be empty"
                )));
            }
            ids.sort_unstable();
            ids.dedup();
            normalized.insert(uuid, ids);
        }
        self.partition_scopes = Some(normalized);
        Ok(self)
    }

    pub(super) fn partition_scopes(&self) -> Option<&BTreeMap<Uuid, Vec<u64>>> {
        self.partition_scopes.as_ref()
    }

    pub(super) fn preset_segments(&self) -> Option<&[IndexMetadata]> {
        match &self.mode {
            FtsSegmentSelectionMode::ExactResolved(segments) => Some(segments),
            FtsSegmentSelectionMode::AllCommitted | FtsSegmentSelectionMode::ExactUuids(_) => None,
        }
    }

    pub(super) fn searches_all_committed(&self) -> bool {
        matches!(self.mode, FtsSegmentSelectionMode::AllCommitted)
    }

    pub(super) async fn covers_all_committed(
        &self,
        dataset: &Dataset,
        resolved: &[IndexMetadata],
    ) -> DataFusionResult<bool> {
        // Any intra-segment partition scope narrows the search to a subset of
        // physical postings partitions, so local vocabulary/scorer expansion
        // cannot represent the full committed corpus.
        if self.partition_scopes.is_some() {
            return Ok(false);
        }
        if self.searches_all_committed() {
            return Ok(true);
        }
        let Some(first) = resolved.first() else {
            return Ok(false);
        };
        // Exact selections can belong to a different logical index than the
        // unnamed query default. Only that selected index defines completeness.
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
        match &self.mode {
            FtsSegmentSelectionMode::AllCommitted => None,
            FtsSegmentSelectionMode::ExactResolved(segments) => {
                Some(segments.iter().map(|segment| segment.uuid).collect())
            }
            FtsSegmentSelectionMode::ExactUuids(uuids) => Some(uuids.to_vec()),
        }
    }

    pub(super) async fn resolve(
        &self,
        dataset: &Dataset,
        column: &str,
        document_granularity: DocumentGranularity,
        segment_bind_duration: &Time,
    ) -> DataFusionResult<Arc<[IndexMetadata]>> {
        let segments = match &self.mode {
            FtsSegmentSelectionMode::AllCommitted => load_segments_with_index_name(
                dataset,
                column,
                document_granularity,
                self.index_name(),
            )
            .await?
            .map(Arc::from)
            .ok_or_else(|| {
                DataFusionError::Execution(
                    format!("No Inverted index found for column {}", column,),
                )
            }),
            FtsSegmentSelectionMode::ExactResolved(segments) => {
                if self.partition_scopes.is_some() {
                    let uuids: Vec<Uuid> = segments.iter().map(|segment| segment.uuid).collect();
                    resolve_exact_uuids(dataset, column, &uuids, segment_bind_duration).await
                } else {
                    Ok(segments.clone())
                }
            }
            FtsSegmentSelectionMode::ExactUuids(uuids) => {
                resolve_exact_uuids(dataset, column, uuids, segment_bind_duration).await
            }
        }?;
        if let Some(index_name) = self.index_name() {
            validate_index_name(index_name, Some(&segments))?;
        }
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

async fn resolve_exact_uuids(
    dataset: &Dataset,
    column: &str,
    uuids: &[Uuid],
    segment_bind_duration: &Time,
) -> DataFusionResult<Arc<[IndexMetadata]>> {
    let _timer = segment_bind_duration.timer();
    let dataset_version = dataset.version_id();
    if uuids.is_empty() {
        return Err(DataFusionError::Execution(format!(
            "Exact FTS segment selection for column {} at dataset version {} \
             requires at least one segment UUID",
            column, dataset_version
        )));
    }

    let field = resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
    let requested = uuids.iter().copied().collect::<HashSet<_>>();
    if requested.len() != uuids.len() {
        return Err(DataFusionError::Execution(format!(
            "Exact FTS segment selection for column {} at dataset version {} \
             contains duplicate segment UUIDs",
            column, dataset_version
        )));
    }
    let committed_segments = dataset.load_indices().await?;
    let mut segments_by_uuid = HashMap::with_capacity(uuids.len());
    for segment in committed_segments
        .iter()
        .filter(|segment| requested.contains(&segment.uuid))
    {
        let uuid = segment.uuid;
        if segments_by_uuid.insert(uuid, segment).is_some() {
            return Err(DataFusionError::Execution(format!(
                "FTS metadata for column {} at dataset version {} contains duplicate \
                 segment UUID {}",
                column, dataset_version, uuid
            )));
        }
    }

    let mut resolved: Vec<IndexMetadata> = Vec::with_capacity(uuids.len());
    for uuid in uuids.iter() {
        let segment = segments_by_uuid.get(uuid).ok_or_else(|| {
            DataFusionError::Execution(format!(
                "Requested FTS segment UUID {} for column {} is not committed in \
                 dataset version {}",
                uuid, column, dataset_version
            ))
        })?;
        let details = fetch_index_details(dataset, &field.canonical_path, segment).await?;
        if !is_inverted_details_type(&details.type_url) {
            return Err(DataFusionError::Execution(format!(
                "Requested FTS segment UUID {uuid} from index {} for column {column} \
                 at dataset version {dataset_version} is not an Inverted index \
                 (details type {})",
                segment.name, details.type_url
            )));
        }
        let inputs = input_field_ids(segment)?;
        if inputs.as_ref() != [field.final_field_id] {
            return Err(DataFusionError::Execution(format!(
                "Requested FTS segment UUID {uuid} from index {} at dataset version \
                 {dataset_version} does not index column {column} (field {}); \
                 indexed input fields are {inputs:?}",
                segment.name, field.final_field_id
            )));
        }
        if let Some(first) = resolved.first() {
            if segment.name != first.name {
                return Err(DataFusionError::Execution(format!(
                    "Exact FTS segments for column {column} at dataset version \
                     {dataset_version} must belong to a single logical index; \
                     segment {} belongs to {} but segment {uuid} belongs to {}",
                    first.uuid, first.name, segment.name
                )));
            }
            if !segment.declares_same_fields(first) {
                return Err(DataFusionError::Execution(format!(
                    "FTS index {} for column {column} at dataset version \
                     {dataset_version} has inconsistent fields across segments \
                     {} and {uuid}",
                    segment.name, first.uuid
                )));
            }
        }
        resolved.push((*segment).clone());
    }
    dataset.verify_fts_coverage(&mut resolved).await?;
    Ok(Arc::from(resolved))
}

/// Validate the explicit name without imposing snapshot membership on supplied metadata.
pub(super) fn validate_index_name(
    index_name: &str,
    segments: Option<&[IndexMetadata]>,
) -> DataFusionResult<()> {
    if index_name.is_empty() {
        return Err(DataFusionError::Plan(
            "FTS index_name must not be empty".to_string(),
        ));
    }
    if let Some(segment) = segments
        .into_iter()
        .flatten()
        .find(|segment| segment.name != index_name)
    {
        return Err(DataFusionError::Execution(format!(
            "FTS segment {} belongs to index '{}', not requested index_name '{}'",
            segment.uuid, segment.name, index_name
        )));
    }
    Ok(())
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

    /// Loads index data under the session's read memory budget; see
    /// [`IndexMetrics::with_read_budget`].
    pub fn with_read_budget(
        mut self,
        session: &Session,
        context: &Arc<datafusion::execution::TaskContext>,
    ) -> Self {
        self.index_metrics = self.index_metrics.with_read_budget(session, context);
        self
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

    fn read_budget(&self) -> Option<BudgetReader> {
        self.index_metrics.read_budget()
    }
}
