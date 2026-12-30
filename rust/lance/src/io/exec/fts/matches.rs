// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared match preparation and scored-document batch representations.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow::array::{AsArray, ListBuilder, UInt32Builder};
use arrow::datatypes::{Float32Type, UInt32Type, UInt64Type};
use arrow_array::{Array, Float32Array, ListArray, PrimitiveArray, RecordBatch, UInt64Array};
use arrow_buffer::{ArrowNativeType, Buffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, SchemaRef};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::MemoryReservation;
use futures::{StreamExt, TryStreamExt, stream};
use itertools::Itertools;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result};
use lance_index::scalar::inverted::builder::ScoredDoc;
use lance_index::scalar::inverted::query::{
    FtsQuery, FtsSearchParams, FtsStableRowIdFn, Operator, Tokens,
};
use lance_index::scalar::inverted::{
    DOC_INDEX_COL, FtsSearchMemory, FtsSearchResultMemory, FtsSearchResults, InvertedIndex,
    MemBM25Scorer, PreparedBm25Query, SCORE_COL, normalize_fts_score,
    prepare_bm25_query_with_operator, reserve_bytes,
};

use super::segments::{cutoff_may_be_tied, cutoff_tie_unresolved, widen_limit_for_tie_rerank};
use super::selection::FtsIndexMetrics;
use crate::Dataset;
use crate::dataset::rowids::{FragmentRowIdLookup, load_row_id_sequence};

#[derive(Clone)]
pub struct PreparedMatch {
    pub query: Arc<PreparedBm25Query>,
    pub params: Arc<FtsSearchParams>,
    pub operator: Operator,
}

impl PreparedMatch {
    pub(super) async fn new(
        indices: &[Arc<InvertedIndex>],
        tokens: Tokens,
        params: FtsSearchParams,
        operator: Operator,
        metrics: &FtsIndexMetrics,
        base_scorer: Option<Arc<MemBM25Scorer>>,
    ) -> Result<Self> {
        let query = Arc::new(
            prepare_bm25_query_with_operator(
                indices,
                tokens,
                &params,
                operator,
                Some(metrics),
                base_scorer,
            )
            .await?,
        );
        Ok(Self {
            query,
            params: Arc::new(params),
            operator,
        })
    }
}

pub(super) fn apply_match_boost<'a>(
    documents: impl IntoIterator<Item = &'a mut ScoredDoc>,
    boost: f32,
) -> Result<()> {
    if boost == 1.0 {
        return Ok(());
    }
    for document in documents {
        let score = document.score.0 * boost;
        if !score.is_finite() {
            return Err(Error::invalid_input(format!(
                "MatchQuery boost produced a non-finite FTS score: {score}"
            )));
        }
        document.score.0 = score;
    }
    Ok(())
}

pub(super) async fn search_with_tie_completion<D, SearchFuture>(
    prepared: Arc<PreparedMatch>,
    completing_ties: bool,
    boost: f32,
    memory: Option<&FtsSearchMemory>,
    search: impl Fn(Arc<PreparedMatch>) -> SearchFuture,
    document: impl Fn(&D) -> &ScoredDoc,
) -> Result<FtsSearchResults<D>>
where
    SearchFuture: Future<Output = Result<FtsSearchResults<D>>>,
{
    let requested_limit = prepared.params.limit;
    let searched_limit = widen_limit_for_tie_rerank(requested_limit, completing_ties);
    let with_limit = |limit| {
        let mut params = prepared.params.as_ref().clone();
        params.limit = limit;
        Arc::new(PreparedMatch {
            params: Arc::new(params),
            ..prepared.as_ref().clone()
        })
    };
    let search_params = if requested_limit == searched_limit {
        prepared.clone()
    } else {
        with_limit(searched_limit)
    };
    let documents = search(search_params).await?;
    // An unbounded search has no cutoff, so avoid allocating scores for it.
    if cutoff_may_be_tied(documents.len(), requested_limit, searched_limit) {
        let mut scores = FtsSearchResults::collect(
            documents.iter().map(|hit| document(hit).score.0 * boost),
            memory,
        )?;
        // The search may have skipped its final sort. If a tie still reaches
        // the widened cutoff, search without a bound before applying the plan's tie order.
        scores
            .rows
            .sort_unstable_by(|left, right| right.total_cmp(left));
        if cutoff_tie_unresolved(&scores, requested_limit, searched_limit) {
            drop(documents);
            drop(scores);
            return search(with_limit(None)).await;
        }
    }
    Ok(documents)
}

/// Sort `items` in-place under a strict total order `cmp` and retain at most `limit` items.
///
/// When `limit` is small relative to `items.len()`, partition with
/// `select_nth_unstable_by` before sorting only the retained prefix, producing the
/// same output as a full sort followed by `truncate(limit)`.
fn sort_and_truncate_unstable_by<T>(
    items: &mut Vec<T>,
    limit: Option<usize>,
    mut cmp: impl FnMut(&T, &T) -> Ordering,
) {
    let Some(limit) = limit else {
        items.sort_unstable_by(cmp);
        return;
    };
    if limit == 0 {
        items.clear();
        return;
    }
    if limit < items.len() / 2 {
        items.select_nth_unstable_by(limit, &mut cmp);
        items.truncate(limit);
        items.sort_unstable_by(cmp);
    } else {
        items.sort_unstable_by(cmp);
        items.truncate(limit);
    }
}

/// Keep each hit's optional payload location attached while ranking in address order.
pub(super) fn finalize_scored_documents<D>(
    documents: &mut Vec<D>,
    rerank: bool,
    limit: Option<usize>,
    document: impl Fn(&D) -> &ScoredDoc,
) {
    if rerank {
        documents.sort_by(|left, right| compare_ranked_documents(document(left), document(right)));
        if let Some(limit) = limit {
            documents.truncate(limit);
        }
    }
}

/// Complete cutoff ties in `(score DESC, _rowaddr ASC)` order before applying
/// the requested limit. Equal hits within one row keep their input order,
/// including distinct `ListElement` hits.
pub fn rerank_scored_documents(documents: &mut Vec<ScoredDoc>, rerank: bool, limit: Option<usize>) {
    finalize_scored_documents(documents, rerank, limit, |doc| doc);
}

/// The `(identity, score)` batch an FTS node emits, in
/// [`FTS_SCHEMA`](lance_index::scalar::inverted::FTS_SCHEMA)'s `_rowaddr`
/// domain.
///
/// `rerank` is [`fts_completes_cutoff_ties`](super::segments::fts_completes_cutoff_ties)'
/// answer for the query: when it is set the search ran wide enough to hold a
/// tie group at the cutoff whole, and the survivors are put into the plan's own
/// `(score DESC, _rowaddr ASC)` order before `limit` is applied. Otherwise the
/// documents are emitted in the order selection ranked them.
pub(super) fn scored_documents_batch(
    schema: SchemaRef,
    mut documents: Vec<ScoredDoc>,
    rerank: bool,
    limit: Option<usize>,
) -> Result<RecordBatch> {
    rerank_scored_documents(&mut documents, rerank, limit);
    build_scored_documents_batch(schema, documents.iter())
}

fn compare_ranked_documents(left: &ScoredDoc, right: &ScoredDoc) -> Ordering {
    right
        .score
        .0
        .partial_cmp(&left.score.0)
        .unwrap_or(Ordering::Equal)
        .then_with(|| left.row_id.cmp(&right.row_id))
}

pub(super) fn build_scored_documents_batch<'a>(
    schema: SchemaRef,
    documents: impl Iterator<Item = &'a ScoredDoc> + Clone,
) -> Result<RecordBatch> {
    let row_ids = UInt64Array::from_iter_values(documents.clone().map(|document| document.row_id));
    let scores = Float32Array::from_iter_values(documents.clone().map(|document| document.score.0));
    let mut columns = vec![Arc::new(row_ids) as Arc<dyn Array>];
    if schema.field_with_name(DOC_INDEX_COL).is_ok() {
        let mut builder = ListBuilder::new(UInt32Builder::new()).with_field(Field::new(
            "item",
            DataType::UInt32,
            false,
        ));
        for document in documents {
            builder.values().append_slice(&document.doc_index);
            builder.append(true);
        }
        columns.push(Arc::new(builder.finish()));
    }
    columns.push(Arc::new(scores));
    Ok(RecordBatch::try_new(schema, columns)?)
}

pub(super) async fn native_scored_documents_batch(
    schema: SchemaRef,
    documents: FtsSearchResults<ScoredDoc>,
    rerank: bool,
    limit: Option<usize>,
    memory: Option<&FtsSearchMemory>,
    stable_row_id_dataset: Option<&Dataset>,
) -> Result<RecordBatch> {
    if let Some(dataset) = stable_row_id_dataset {
        let order = stable_row_id_rank_order(dataset, &documents.rows, limit, memory, |doc| {
            (doc.row_id, normalize_fts_score(doc.score.0), &doc.doc_index)
        })
        .await?;
        let selected = order.iter().map(|&(index, _)| &documents[index]);
        return match memory {
            Some(memory) => build_reserved_documents_batch(schema, selected, memory),
            None => build_scored_documents_batch(schema, selected),
        };
    }
    let Some(memory) = memory else {
        return scored_documents_batch(schema, documents.rows, rerank, limit);
    };
    let documents = &documents.rows;
    if rerank {
        let order = reserved_rank_order(documents, limit, memory, |doc| doc)?;
        build_reserved_documents_batch(schema, order.iter().map(|&index| &documents[index]), memory)
    } else {
        build_reserved_documents_batch(schema, documents.iter(), memory)
    }
}

struct RetainedFragmentRowIds {
    lookup: FragmentRowIdLookup,
    _sequence: Option<Arc<MemoryReservation>>,
    _deletions: Option<Arc<MemoryReservation>>,
    _segment_index: Option<MemoryReservation>,
}

/// Only pin row-ID metadata for fragments that may produce candidates.
pub(super) async fn stable_row_id_lookup_for_fragments(
    dataset: &Dataset,
    fragments: roaring::RoaringBitmap,
    memory: Option<&FtsSearchMemory>,
) -> Result<FtsStableRowIdFn> {
    let mut lookups = FtsSearchResults::with_capacity(fragments.len() as usize, memory)?;
    // The metadata cache handles fetch and decode as usual. Each query admits
    // the decoded backing immediately after acquisition, before retaining it
    // across another read or sharing it with a scorer.
    let loads = stream::iter(fragments)
        .map(|id| async move {
            let Some(fragment) = dataset.get_fragment(id as usize) else {
                return Result::Ok(None);
            };
            let sequence = load_row_id_sequence(dataset, fragment.metadata()).await?;
            let sequence_pin = memory
                .map(|memory| memory.pin_cached_metadata(&sequence))
                .transpose()?;
            let deletions = fragment.get_deletion_vector().await?;
            let deletion_pin = memory
                .zip(deletions.as_ref())
                .map(|(memory, deletions)| memory.pin_cached_metadata(deletions))
                .transpose()?;
            let lookup = FragmentRowIdLookup::new(sequence, deletions);
            // Reserve before the lookup is shared. Its search index is built
            // lazily by the first scorer that needs it.
            let index_bytes = lookup.segment_index_bytes();
            let segment_index = memory
                .filter(|_| index_bytes > 0)
                .map(FtsSearchMemory::reservation);
            reserve_bytes(segment_index.as_ref(), index_bytes)?;
            Ok(Some((
                id,
                RetainedFragmentRowIds {
                    lookup,
                    _sequence: sequence_pin,
                    _deletions: deletion_pin,
                    _segment_index: segment_index,
                },
            )))
        })
        .buffer_unordered(dataset.table_state.storage.io_parallelism());
    futures::pin_mut!(loads);
    while let Some(entry) = loads.try_next().await? {
        if let Some(entry) = entry {
            lookups.rows.push(entry);
        }
    }
    lookups.rows.sort_unstable_by_key(|(id, _)| *id);
    Ok(Arc::new(move |addr| {
        let address = RowAddress::from(addr);
        let Ok(index) = lookups.binary_search_by_key(&address.fragment_id(), |(id, _)| *id) else {
            return Ok(None);
        };
        Ok(lookups[index].1.lookup.get(address.row_offset()))
    }))
}

pub(super) async fn stable_row_id_lookup(
    dataset: &Dataset,
    row_addrs: impl Iterator<Item = u64> + Send,
    memory: Option<&FtsSearchMemory>,
) -> Result<FtsStableRowIdFn> {
    let fragments = row_addrs
        .map(|addr| RowAddress::from(addr).fragment_id())
        .collect();
    stable_row_id_lookup_for_fragments(dataset, fragments, memory).await
}

/// Rank the completed candidates without changing the addresses in the output.
/// The legacy merge orders tied list elements of one row by coordinate.
pub(super) async fn stable_row_id_rank_order<D: Sync>(
    dataset: &Dataset,
    hits: &[D],
    limit: Option<usize>,
    memory: Option<&FtsSearchMemory>,
    key: impl Fn(&D) -> (u64, f32, &[u32]) + Send + Sync,
) -> Result<FtsSearchResults<(usize, u64)>> {
    if hits.is_empty() || limit == Some(0) {
        return Ok(FtsSearchResults::unaccounted(Vec::new()));
    }
    let lookup = stable_row_id_lookup(dataset, hits.iter().map(|hit| key(hit).0), memory).await?;
    let mut order = FtsSearchResults::with_capacity(hits.len(), memory)?;
    // An address with no live ID denotes a stale hit, as in legacy FTS reads.
    for (index, hit) in hits.iter().enumerate() {
        if let Some(row_id) = lookup(key(hit).0)? {
            order.rows.push((index, row_id));
        }
    }
    sort_and_truncate_unstable_by(
        &mut order.rows,
        limit,
        |&(left, left_id), &(right, right_id)| {
            let (_, left_score, left_coord) = key(&hits[left]);
            let (_, right_score, right_coord) = key(&hits[right]);
            right_score
                .total_cmp(&left_score)
                .then_with(|| left_id.cmp(&right_id))
                .then_with(|| left_coord.cmp(right_coord))
                .then_with(|| left.cmp(&right))
        },
    );
    Ok(order)
}

/// Keep the input in place and charge the tie-breaking sort order to the query pool.
pub(super) fn reserved_rank_order<D>(
    hits: &[D],
    limit: Option<usize>,
    memory: &FtsSearchMemory,
    document: impl Fn(&D) -> &ScoredDoc,
) -> Result<FtsSearchResults<usize>> {
    let mut order = FtsSearchResults::collect(0..hits.len(), Some(memory))?;
    let cmp = |&left: &usize, &right: &usize| {
        compare_ranked_documents(document(&hits[left]), document(&hits[right]))
            .then_with(|| left.cmp(&right))
    };
    let use_partial = limit.is_some_and(|k| k > 0 && k < hits.len() / 2)
        && !hits.iter().any(|hit| document(hit).score.0.is_nan());
    if use_partial {
        sort_and_truncate_unstable_by(&mut order.rows, limit, cmp);
    } else {
        order.rows.sort_unstable_by(cmp);
        if let Some(limit) = limit {
            order.rows.truncate(limit);
        }
    }
    Ok(order)
}

pub(super) fn build_reserved_documents_batch<'a>(
    schema: SchemaRef,
    documents: impl ExactSizeIterator<Item = &'a ScoredDoc> + Clone,
    memory: &FtsSearchMemory,
) -> Result<RecordBatch> {
    let addresses =
        FtsSearchResults::collect(documents.clone().map(|doc| doc.row_id), Some(memory))?;
    let scores = FtsSearchResults::collect(documents.clone().map(|doc| doc.score.0), Some(memory))?;
    let mut columns =
        vec![Arc::new(UInt64Array::new(reserved_scalar_buffer(addresses), None)) as Arc<dyn Array>];
    if let Ok(field) = schema.field_with_name(DOC_INDEX_COL) {
        let DataType::List(item) = field.data_type() else {
            return Err(Error::internal(format!(
                "FTS {DOC_INDEX_COL} field must contain a List of UInt32 coordinates"
            )));
        };
        let mut offsets = FtsSearchResults::with_capacity(documents.len() + 1, Some(memory))?;
        offsets.rows.push(0_i32);
        let mut offset = 0_i32;
        for doc in documents.clone() {
            offset = i32::try_from(doc.doc_index.len())
                .ok()
                .and_then(|len| offset.checked_add(len))
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "FTS {DOC_INDEX_COL} coordinate count exceeds the Arrow List offset range"
                    ))
                })?;
            offsets.rows.push(offset);
        }
        let mut coordinates = FtsSearchResults::with_capacity(offset as usize, Some(memory))?;
        for doc in documents {
            coordinates.rows.extend_from_slice(&doc.doc_index);
        }
        let values = Arc::new(PrimitiveArray::<UInt32Type>::new(
            reserved_scalar_buffer(coordinates),
            None,
        ));
        columns.push(Arc::new(ListArray::try_new(
            item.clone(),
            OffsetBuffer::new(reserved_scalar_buffer(offsets)),
            values,
            None,
        )?));
    }
    columns.push(Arc::new(Float32Array::new(
        reserved_scalar_buffer(scores),
        None,
    )));
    Ok(RecordBatch::try_new(schema, columns)?)
}

struct ReservedOutputBuffer {
    buffer: Buffer,
    _memory: FtsSearchResultMemory,
}

impl AsRef<[u8]> for ReservedOutputBuffer {
    fn as_ref(&self) -> &[u8] {
        self.buffer.as_slice()
    }
}

// Each output allocation was reserved before materializing the values. Arrow
// slices and clones keep that individual reservation with the same backing.
pub(super) fn reserved_scalar_buffer<T: ArrowNativeType>(
    values: FtsSearchResults<T>,
) -> ScalarBuffer<T> {
    let (values, memory) = values.into_parts();
    if values.capacity() == 0 {
        return ScalarBuffer::from(values);
    }
    let len = values.len();
    let buffer = Buffer::from_vec(values);
    let buffer = Buffer::from(bytes::Bytes::from_owner(ReservedOutputBuffer {
        buffer,
        _memory: memory,
    }));
    ScalarBuffer::new(buffer, 0, len)
}

pub(super) fn native_search_error(error: Error) -> DataFusionError {
    match error {
        Error::External { source } => match source.downcast::<DataFusionError>() {
            Ok(error) if matches!(*error, DataFusionError::ResourcesExhausted(_)) => *error,
            Ok(error) => Error::External { source: error }.into(),
            Err(source) => Error::External { source }.into(),
        },
        other => other.into(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct DocumentKey {
    row_id: u64,
    doc_index: Vec<u32>,
}

pub(super) fn batch_document_keys(batch: &RecordBatch) -> Result<Vec<DocumentKey>> {
    let row_ids = batch[ROW_ADDR].as_primitive::<UInt64Type>();
    let doc_indices = batch
        .column_by_name(DOC_INDEX_COL)
        .map(|column| column.as_list::<i32>());
    (0..batch.num_rows())
        .map(|row| {
            let doc_index = if let Some(doc_indices) = doc_indices {
                if doc_indices.is_null(row) {
                    return Err(Error::internal(
                        "element-document FTS produced a null document coordinate".to_string(),
                    ));
                }
                doc_indices
                    .value(row)
                    .as_primitive::<arrow::datatypes::UInt32Type>()
                    .values()
                    .to_vec()
            } else {
                Vec::new()
            };
            Ok(DocumentKey {
                row_id: row_ids.value(row),
                doc_index,
            })
        })
        .collect()
}

pub(super) fn batch_scored_document_keys(batch: &RecordBatch) -> Result<Vec<(DocumentKey, f32)>> {
    let keys = batch_document_keys(batch)?;
    let scores = batch[SCORE_COL].as_primitive::<Float32Type>();
    Ok(keys
        .into_iter()
        .enumerate()
        .map(|(index, key)| (key, scores.value(index)))
        .collect())
}

pub(super) fn batch_scored_document_keys_sum_scores(
    batch: &RecordBatch,
) -> Result<Vec<(DocumentKey, f32)>> {
    let keys = batch_document_keys(batch)?;
    let schema = batch.schema();
    let score_columns = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| field.name() == SCORE_COL)
        .map(|(index, _)| batch.column(index).as_primitive::<Float32Type>())
        .collect::<Vec<_>>();
    if score_columns.is_empty() {
        return Err(Error::internal(format!(
            "Boolean MUST result is missing required {SCORE_COL} columns"
        )));
    }
    keys.into_iter()
        .enumerate()
        .map(|(row, key)| {
            let score: f32 = score_columns.iter().map(|scores| scores.value(row)).sum();
            if !score.is_finite() {
                return Err(Error::internal(format!(
                    "Boolean MUST score sum must be finite, got {score} for row_id={}",
                    key.row_id
                )));
            }
            Ok((key, score))
        })
        .collect()
}

/// `values` are already in the caller's chosen order and already cut to its
/// limit (the boolean and multi-match fusers sort and truncate themselves), so
/// this neither re-ranks nor truncates.
fn document_key_scores_batch(
    schema: SchemaRef,
    values: impl IntoIterator<Item = (DocumentKey, f32)>,
) -> Result<RecordBatch> {
    scored_documents_batch(
        schema,
        values
            .into_iter()
            .map(|(key, score)| ScoredDoc::with_doc_index(key.row_id, key.doc_index, score))
            .collect(),
        /*rerank=*/ false,
        /*limit=*/ None,
    )
}

pub(super) async fn fused_documents_batch(
    schema: SchemaRef,
    documents: impl Iterator<Item = (DocumentKey, f32)> + Send,
    limit: Option<usize>,
    stable_row_id_dataset: Option<&Dataset>,
    memory: Option<&FtsSearchMemory>,
) -> Result<RecordBatch> {
    if let Some(dataset) = stable_row_id_dataset {
        let mut documents = documents.collect::<Vec<_>>();
        let order = stable_row_id_rank_order(dataset, &documents, limit, memory, |(doc, score)| {
            (doc.row_id, *score, &doc.doc_index)
        })
        .await?;
        return document_key_scores_batch(
            schema,
            order.iter().map(|&(index, _)| {
                let (key, score) = &mut documents[index];
                let selected = DocumentKey {
                    row_id: key.row_id,
                    doc_index: std::mem::take(&mut key.doc_index),
                };
                (selected, *score)
            }),
        );
    }
    let documents = documents
        .sorted_unstable_by(|(left_key, left_score), (right_key, right_score)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| left_key.cmp(right_key))
        })
        .take(limit.unwrap_or(usize::MAX));
    document_key_scores_batch(schema, documents)
}

pub(super) fn count_fts_leaves(query: &FtsQuery) -> usize {
    match query {
        FtsQuery::Match(_) | FtsQuery::Phrase(_) => 1,
        FtsQuery::Boost(query) => {
            count_fts_leaves(&query.positive) + count_fts_leaves(&query.negative)
        }
        FtsQuery::MultiMatch(query) => query.match_queries.len(),
        // Unreachable while `supports_compound_scorer` rejects BM25F. Counted as
        // the per-column posting scans anyway, so the arm stays honest if that
        // changes.
        FtsQuery::CombinedFields(query) => query.column_names().count(),
        FtsQuery::Boolean(query) => query
            .should
            .iter()
            .chain(&query.must)
            .chain(&query.must_not)
            .map(count_fts_leaves)
            .sum(),
    }
}

/// Return every leaf column, including prohibited Boolean leaves.
///
/// The repeated, ordered list is useful beyond the distinct set returned by
/// `FtsQueryNode::columns`: each leaf contributes its own posting-partition
/// work and must use the tokenizer and statistics of its field.
pub(super) fn compound_leaf_columns(query: &FtsQuery) -> Result<Vec<&str>> {
    fn visit<'a>(query: &'a FtsQuery, columns: &mut Vec<&'a str>) -> Result<()> {
        let required_column = |column: &'a Option<String>, kind: &str| {
            column.as_deref().ok_or_else(|| {
                Error::invalid_input(format!(
                    "cross-column compound FTS {kind} leaf is missing its resolved column"
                ))
            })
        };

        match query {
            FtsQuery::Match(query) => columns.push(required_column(&query.column, "Match")?),
            FtsQuery::Phrase(query) => columns.push(required_column(&query.column, "Phrase")?),
            FtsQuery::Boost(query) => {
                visit(&query.positive, columns)?;
                visit(&query.negative, columns)?;
            }
            FtsQuery::MultiMatch(query) => {
                for query in &query.match_queries {
                    columns.push(required_column(&query.column, "MultiMatch")?);
                }
            }
            FtsQuery::Boolean(query) => {
                for query in query
                    .should
                    .iter()
                    .chain(&query.must)
                    .chain(&query.must_not)
                {
                    visit(query, columns)?;
                }
            }
            // Unreachable while `supports_compound_scorer` rejects BM25F: a
            // combined_fields leaf blends statistics across its columns, so it
            // cannot name one column per leaf the way this list requires.
            FtsQuery::CombinedFields(_) => {
                return Err(Error::invalid_input(
                    "cross-column compound FTS cannot take a combined_fields leaf".to_string(),
                ));
            }
        }
        Ok(())
    }

    let mut columns = Vec::with_capacity(count_fts_leaves(query));
    visit(query, &mut columns)?;
    Ok(columns)
}

pub(super) fn compound_query_uses_fuzzy_expansion(query: &FtsQuery) -> bool {
    match query {
        FtsQuery::Match(query) => query.expands_vocabulary(),
        // combined_fields matches terms exactly; it has no fuzziness setting.
        FtsQuery::Phrase(_) | FtsQuery::CombinedFields(_) => false,
        FtsQuery::Boost(query) => {
            compound_query_uses_fuzzy_expansion(&query.positive)
                || compound_query_uses_fuzzy_expansion(&query.negative)
        }
        FtsQuery::MultiMatch(query) => query
            .match_queries
            .iter()
            .any(|query| query.expands_vocabulary()),
        FtsQuery::Boolean(query) => query
            .should
            .iter()
            .chain(&query.must)
            .chain(&query.must_not)
            .any(compound_query_uses_fuzzy_expansion),
    }
}

#[cfg(test)]
mod memory_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    fn oracle_reserved_order(hits: &[ScoredDoc], limit: Option<usize>) -> Vec<usize> {
        let mut order: Vec<usize> = (0..hits.len()).collect();
        order.sort_unstable_by(|&left, &right| {
            compare_ranked_documents(&hits[left], &hits[right]).then_with(|| left.cmp(&right))
        });
        if let Some(limit) = limit {
            order.truncate(limit);
        }
        order
    }

    fn make_tie_heavy_docs(n: usize) -> Vec<ScoredDoc> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        (0..n)
            .map(|i| {
                let score = match i % 10 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => 1.5,
                    3 => 1.5,
                    4 => f32::INFINITY,
                    5 => f32::NEG_INFINITY,
                    _ => ((next() % 5) as f32) * 0.5,
                };
                let row_id = (next() % 12) + 1;
                ScoredDoc::with_doc_index(row_id, vec![(i % 7) as u32, i as u32], score)
            })
            .collect()
    }

    #[test]
    fn partial_sort_stable_row_id_matches_oracle() {
        let mut docs = make_tie_heavy_docs(256);
        docs[13].score.0 = f32::NAN;
        docs[199].score.0 = f32::from_bits(0x7fc0_0001);
        let row_ids: Vec<u64> = (0..docs.len()).map(|i| (i % 19) as u64).collect();
        let cmp = |&(left, left_id): &(usize, u64), &(right, right_id): &(usize, u64)| {
            let l = &docs[left];
            let r = &docs[right];
            r.score
                .0
                .total_cmp(&l.score.0)
                .then_with(|| left_id.cmp(&right_id))
                .then_with(|| l.doc_index.cmp(&r.doc_index))
                .then_with(|| left.cmp(&right))
        };

        for limit in [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(17),
            Some(127),
            Some(128),
            Some(255),
            Some(256),
            Some(500),
        ] {
            let mut expected: Vec<(usize, u64)> = row_ids.iter().copied().enumerate().collect();
            expected.sort_unstable_by(cmp);
            if let Some(limit) = limit {
                expected.truncate(limit);
            }
            let mut actual: Vec<(usize, u64)> = row_ids.iter().copied().enumerate().collect();
            sort_and_truncate_unstable_by(&mut actual, limit, cmp);
            assert_eq!(actual, expected, "mismatch for limit={limit:?}");
        }
    }

    #[test]
    fn reserved_rank_order_matches_oracle() {
        let base = make_tie_heavy_docs(256);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        for limit in [
            None,
            Some(0),
            Some(1),
            Some(10),
            Some(127),
            Some(128),
            Some(256),
            Some(500),
        ] {
            let expected = oracle_reserved_order(&base, limit);
            let actual = reserved_rank_order(&base, limit, &memory, |doc| doc).unwrap();
            assert_eq!(actual.rows, expected, "mismatch for limit={limit:?}");
        }

        let mut with_nan = base;
        with_nan[7].score.0 = f32::NAN;
        for limit in [Some(1), Some(10), Some(100), None] {
            let expected = oracle_reserved_order(&with_nan, limit);
            let actual = reserved_rank_order(&with_nan, limit, &memory, |doc| doc).unwrap();
            assert_eq!(actual.rows, expected, "NaN mismatch for limit={limit:?}");
        }
    }
}
