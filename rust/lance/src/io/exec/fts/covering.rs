// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Private coordinates of ranked indexed documents used by covering projections.

use std::sync::Arc;

use arrow_array::{Array, FixedSizeBinaryArray, RecordBatch};
use arrow_buffer::{BooleanBuffer, NullBuffer};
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
use futures::FutureExt;
use lance_core::{Error, Result};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::{
    DocumentGranularity, FtsIdentityDomain, FtsSearchMemory, FtsSearchResults, InvertedIndex,
    builder::ScoredDoc, fts_schema, normalize_fts_score,
};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use crate::Dataset;

use super::{
    FlatMatchQueryExec, MatchQueryExec, SharedFtsScorerExec,
    matches::{
        PreparedMatch, build_reserved_documents_batch, build_scored_documents_batch,
        finalize_scored_documents, reserved_rank_order, reserved_scalar_buffer,
        stable_row_id_rank_order,
    },
    segments::{SegmentSearch, merge_segment_results},
    selection::FtsIndexMetrics,
};

pub const FTS_DOC_LOCATION: &str = "__lance_fts_doc_location";
const WIDTH: usize = 28;

pub(super) fn location_schema() -> SchemaRef {
    let mut fields = fts_schema(DocumentGranularity::Row, FtsIdentityDomain::RowAddr)
        .fields()
        .to_vec();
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
        return Ok(m
            .with_doc_locations()
            .map(|exec| Arc::new(exec) as Arc<dyn ExecutionPlan>));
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

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_with_locations(
    indices: &[Arc<InvertedIndex>],
    segments: &[IndexMetadata],
    positions: &[usize],
    prepared: Arc<PreparedMatch>,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<FtsIndexMetrics>,
    unordered_results: bool,
    memory: Option<Arc<FtsSearchMemory>>,
) -> Result<FtsSearchResults<LocatedMatch>> {
    let limit = prepared.params.limit.unwrap_or(usize::MAX);
    if indices.len() != segments.len() {
        return Err(Error::internal(
            "FTS segment inventory does not match the opened indexes",
        ));
    }
    let searches = positions
        .iter()
        .map(|&i| -> SegmentSearch<LocatedMatch> {
            let index = indices[i].clone();
            let segment = segments[i].uuid;
            let prepared = prepared.clone();
            let prefilter = prefilter.clone();
            let metrics = metrics.clone();
            let memory = memory.clone();
            async move {
                let (documents, locations) = index
                    .bm25_search_prepared_with_locations(
                        prepared.query.clone(),
                        prepared.params.clone(),
                        prepared.operator,
                        prefilter,
                        metrics,
                        memory.clone(),
                    )
                    .await?;
                if !index.is_legacy() && documents.len() != locations.len() {
                    return Err(Error::internal(
                        "ranked documents and FTS locations have different lengths",
                    ));
                }
                // Covering is row-only. The larger located hit stores its own row and
                // score inline, without retaining element-coordinate allocations.
                let hits = FtsSearchResults::collect(
                    documents.iter().enumerate().map(|(rank, doc)| {
                        let location = locations.get(rank).map(|(partition, ordinal)| {
                            let mut bytes = [0; WIDTH];
                            bytes[..16].copy_from_slice(segment.as_bytes());
                            bytes[16..24].copy_from_slice(&partition.to_le_bytes());
                            bytes[24..].copy_from_slice(&ordinal.to_le_bytes());
                            bytes
                        });
                        LocatedMatch {
                            document: ScoredDoc::new(doc.row_id, doc.score.0),
                            location,
                        }
                    }),
                    memory.as_deref(),
                )?;
                Ok((i, hits))
            }
            .boxed()
        })
        .collect::<Vec<_>>();
    merge_segment_results(
        searches.into_iter(),
        limit,
        unordered_results,
        memory.as_deref(),
        None,
        |hit| &hit.document,
    )
    .await
}

pub(super) async fn located_documents_batch(
    mut hits: FtsSearchResults<LocatedMatch>,
    boost: f32,
    completing_ties: bool,
    limit: Option<usize>,
    memory: Option<&FtsSearchMemory>,
    stable_row_id_dataset: Option<&Dataset>,
) -> Result<RecordBatch> {
    if boost != 1.0 {
        for hit in &mut hits.rows {
            let score = hit.document.score.0 * boost;
            if !score.is_finite() {
                return Err(Error::invalid_input(format!(
                    "MatchQuery boost produced a non-finite FTS score: {score}"
                )));
            }
            hit.document.score.0 = score;
        }
    }
    if let Some(dataset) = stable_row_id_dataset {
        let order = stable_row_id_rank_order(dataset, &hits.rows, limit, memory, |hit| {
            let doc = &hit.document;
            (doc.row_id, normalize_fts_score(doc.score.0), &doc.doc_index)
        })
        .await?;
        return build_located_batch(order.iter().map(|&(index, _)| &hits[index]), memory);
    }
    if let Some(memory) = memory
        && completing_ties
    {
        let order = reserved_rank_order(&hits.rows, limit, memory, |hit| &hit.document)?;
        return build_located_batch(order.iter().map(|&i| &hits[i]), Some(memory));
    }
    finalize_scored_documents(&mut hits.rows, completing_ties, limit, |hit| &hit.document);
    build_located_batch(hits.iter(), memory)
}

fn build_located_batch<'a>(
    hits: impl ExactSizeIterator<Item = &'a LocatedMatch> + Clone,
    memory: Option<&FtsSearchMemory>,
) -> Result<RecordBatch> {
    let schema = fts_schema(DocumentGranularity::Row, FtsIdentityDomain::RowAddr);
    let docs = hits.clone().map(|hit| &hit.document);
    let batch = match memory {
        Some(memory) => build_reserved_documents_batch(schema, docs, memory)?,
        None => build_scored_documents_batch(schema, docs)?,
    };
    let locations = match memory {
        Some(memory) => reserved_locations(hits, memory)?,
        None => FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            hits.map(|hit| hit.location),
            WIDTH as i32,
        )?,
    };
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(locations));
    Ok(RecordBatch::try_new(location_schema(), columns)?)
}

fn reserved_locations<'a>(
    hits: impl ExactSizeIterator<Item = &'a LocatedMatch> + Clone,
    memory: &FtsSearchMemory,
) -> Result<FixedSizeBinaryArray> {
    let count = hits.len();
    let mut values = FtsSearchResults::with_capacity(count * WIDTH, Some(memory))?;
    let mut valid = if hits.clone().any(|hit| hit.location.is_none()) {
        let bytes = count.div_ceil(8);
        let mut valid = FtsSearchResults::with_capacity(bytes, Some(memory))?;
        valid.rows.resize(bytes, 0_u8);
        Some(valid)
    } else {
        None
    };
    for (i, hit) in hits.enumerate() {
        if hit.location.is_some()
            && let Some(valid) = &mut valid
        {
            arrow_buffer::bit_util::set_bit(&mut valid.rows, i);
        }
        values
            .rows
            .extend_from_slice(hit.location.as_ref().unwrap_or(&[0; WIDTH]));
    }
    let nulls = valid.map(|valid| {
        NullBuffer::new(BooleanBuffer::new(
            reserved_scalar_buffer(valid).into_inner(),
            0,
            count,
        ))
    });
    Ok(FixedSizeBinaryArray::try_new(
        WIDTH as i32,
        reserved_scalar_buffer(values).into_inner(),
        nulls,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    #[test]
    fn nullable_locations_keep_the_validity_bitmap_charged() {
        // Mixed legacy and modern hits cross a byte boundary in the validity bitmap.
        let hits = (0_u8..10)
            .map(|i| LocatedMatch {
                document: ScoredDoc::new(i.into(), 1.0),
                location: (i % 3 != 0).then_some([i; WIDTH]),
            })
            .collect::<Vec<_>>();
        let value_bytes = hits.len() * WIDTH;
        let bitmap_bytes = hits.len().div_ceil(8);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(value_bytes + bitmap_bytes));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let array = reserved_locations(hits.iter(), &memory).unwrap();
        for i in 0..hits.len() {
            assert_eq!(array.is_null(i), i % 3 == 0);
            if array.is_valid(i) {
                assert_eq!(array.value(i), [i as u8; WIDTH]);
            }
        }
        let nulls = array.nulls().unwrap().clone();
        drop(array);
        assert_eq!(pool.reserved(), bitmap_bytes);
        drop(nulls);
        assert_eq!(pool.reserved(), 0);
    }
}
