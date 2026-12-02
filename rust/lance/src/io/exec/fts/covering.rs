// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Private coordinates of ranked indexed documents used by covering projections.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::{Array, FixedSizeBinaryArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::ScalarValue;
use datafusion::physical_expr::{
    PhysicalExpr,
    expressions::{Column, Literal},
};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions, limit::GlobalLimitExec,
    projection::ProjectionExec, repartition::RepartitionExec, sorts::sort::SortExec,
    union::UnionExec,
};
use futures::stream::{self, StreamExt};
use lance_core::{Error, Result, utils::tokio::get_num_compute_intensive_cpus};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::{
    DocumentGranularity, InvertedIndex, builder::ScoredDoc, fts_schema,
};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use super::{
    FlatMatchQueryExec, MatchQueryExec, SharedFtsScorerExec,
    matches::{PreparedMatch, finalize_scored_documents, scored_documents_batch},
    segments::{RowAddrToRowId, merge_ranked_segments},
    selection::FtsIndexMetrics,
};

pub const FTS_DOC_LOCATION: &str = "__lance_fts_doc_location";
const WIDTH: usize = 28;

pub(super) fn location_schema() -> SchemaRef {
    let mut fields = fts_schema(DocumentGranularity::Row).fields().to_vec();
    fields.push(Arc::new(Field::new(
        FTS_DOC_LOCATION,
        DataType::FixedSizeBinary(WIDTH as i32),
        true,
    )));
    Arc::new(Schema::new(fields))
}

pub fn fts_doc_location(batch: &RecordBatch, row: usize) -> Result<Option<(Uuid, u64, u32)>> {
    let locations = batch
        .column_by_name(FTS_DOC_LOCATION)
        .and_then(|values| values.as_any().downcast_ref::<FixedSizeBinaryArray>())
        .ok_or_else(|| Error::internal("missing FTS document locations"))?;
    if row >= locations.len() || locations.value_length() != WIDTH as i32 {
        return Err(Error::internal("invalid FTS document locations"));
    }
    if locations.is_null(row) {
        return Ok(None);
    }
    let bytes = locations.value(row);
    Ok(Some((
        Uuid::from_bytes(bytes[..16].try_into().unwrap()),
        u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        u32::from_le_bytes(bytes[24..].try_into().unwrap()),
    )))
}

/// Rebuild only known row-preserving operators above an indexed root Match.
/// A residual branch emits null locations and stays bound to its shared scorer.
pub fn with_fts_doc_locations(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    if let Some(m) = plan.downcast_ref::<MatchQueryExec>() {
        if m.document_granularity() != DocumentGranularity::Row
            || m.dataset().schema().field(FTS_DOC_LOCATION).is_some()
        {
            return Ok(None);
        }
        return Ok(Some(Arc::new(m.with_doc_locations())));
    }
    if plan.is::<UnionExec>() {
        let mut children = Vec::new();
        let mut has_index = false;
        for child in plan.children() {
            let residual = child.is::<FlatMatchQueryExec>()
                || (child.is::<crate::io::exec::RowAddrMaskFilterExec>()
                    && child
                        .children()
                        .first()
                        .is_some_and(|input| input.is::<FlatMatchQueryExec>()));
            if residual {
                let schema = child.schema();
                let mut expressions = schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        (
                            Arc::new(Column::new(f.name(), i)) as Arc<dyn PhysicalExpr>,
                            f.name().clone(),
                        )
                    })
                    .collect::<Vec<_>>();
                expressions.push((
                    Arc::new(Literal::new(ScalarValue::FixedSizeBinary(
                        WIDTH as i32,
                        None,
                    ))),
                    FTS_DOC_LOCATION.into(),
                ));
                children.push(
                    Arc::new(ProjectionExec::try_new(expressions, child.clone())?)
                        as Arc<dyn ExecutionPlan>,
                );
            } else if let Some(rebuilt) = with_fts_doc_locations(child.clone())? {
                has_index = true;
                children.push(rebuilt);
            } else {
                return Ok(None);
            }
        }
        return if has_index {
            Ok(Some(plan.replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?))
        } else {
            Ok(None)
        };
    }
    if plan.is::<GlobalLimitExec>()
        || plan.is::<SortExec>()
        || plan.is::<RepartitionExec>()
        || plan.is::<SharedFtsScorerExec>()
    {
        let children = plan.children();
        if let [child] = children.as_slice()
            && let Some(child) = with_fts_doc_locations((*child).clone())?
        {
            return Ok(Some(plan.replace_children(
                vec![child],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?));
        }
    }
    Ok(None)
}

pub(super) struct LocatedMatch {
    pub(super) document: ScoredDoc,
    location: Option<[u8; WIDTH]>,
}

// Keep the same tie behavior as the ordinary segment heap. Physical coordinates
// identify winners but must never influence ranking.
impl Ord for LocatedMatch {
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.document.cmp(&rhs.document)
    }
}
impl PartialOrd for LocatedMatch {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl PartialEq for LocatedMatch {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl Eq for LocatedMatch {}

pub(super) async fn search_with_locations(
    indices: &[Arc<InvertedIndex>],
    segments: &[IndexMetadata],
    positions: &[usize],
    prepared: Arc<PreparedMatch>,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<FtsIndexMetrics>,
    unordered_results: bool,
) -> Result<Vec<LocatedMatch>> {
    let limit = prepared.params.limit.unwrap_or(usize::MAX);
    if indices.len() != segments.len() {
        return Err(Error::internal(
            "FTS segment inventory does not match the opened indexes",
        ));
    }
    let searches = stream::iter(positions.iter().copied())
        .map(|i| {
            let index = &indices[i];
            let segment = segments[i].uuid;
            let prepared = prepared.clone();
            let prefilter = prefilter.clone();
            let metrics = metrics.clone();
            async move {
                let (documents, locations) = index
                    .bm25_search_prepared_with_locations(
                        prepared.query.clone(),
                        prepared.params.clone(),
                        prepared.operator,
                        prefilter,
                        metrics,
                    )
                    .await?;
                if !index.is_legacy() && documents.len() != locations.len() {
                    return Err(Error::internal(
                        "ranked documents and FTS locations have different lengths",
                    ));
                }
                Ok(documents
                    .into_iter()
                    .enumerate()
                    .map(|(i, document)| {
                        let location = locations.get(i).map(|(partition, ordinal)| {
                            let mut bytes = [0; WIDTH];
                            bytes[..16].copy_from_slice(segment.as_bytes());
                            bytes[16..24].copy_from_slice(&partition.to_le_bytes());
                            bytes[24..].copy_from_slice(&ordinal.to_le_bytes());
                            bytes
                        });
                        LocatedMatch { document, location }
                    })
                    .collect())
            }
        })
        .buffer_unordered(get_num_compute_intensive_cpus());
    merge_ranked_segments(searches, limit, unordered_results).await
}

pub(super) fn located_documents_batch(
    mut hits: Vec<LocatedMatch>,
    boost: f32,
    row_addr_to_row_id: Option<&RowAddrToRowId>,
    limit: Option<usize>,
) -> Result<RecordBatch> {
    for hit in &mut hits {
        hit.document.score.0 *= boost;
    }
    // Keep the file ordinal attached while the stored address is replaced
    // with its live row ID and results are reordered and truncated.
    finalize_scored_documents(
        &mut hits,
        row_addr_to_row_id,
        limit,
        |hit| &hit.document,
        |hit| &mut hit.document,
    );
    let (docs, locations): (Vec<_>, Vec<_>) = hits
        .into_iter()
        .map(|hit| (hit.document, hit.location))
        .unzip();
    let batch = scored_documents_batch(fts_schema(DocumentGranularity::Row), docs, None, None)?;
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(locations.into_iter(), WIDTH as i32)?,
    ));
    Ok(RecordBatch::try_new(location_schema(), columns)?)
}
