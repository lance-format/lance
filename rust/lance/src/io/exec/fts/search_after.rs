// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Indexed FTS search-after execution for exact `(score DESC, _rowaddr ASC)` cursor pagination.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use datafusion::execution::TaskContext;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::stream::{self, StreamExt, TryStreamExt};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::query::{
    FtsSearchAfter, FtsSearchParams, MatchQuery, Operator, PhraseQuery, RowIdToAddrFn,
    normalize_fts_score, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    InvertedIndex, PreparedBm25Query, prepare_bm25_query_with_operator,
};
use lance_index::vector::graph::OrderedFloat;
use lance_table::format::IndexMetadata;

use crate::Dataset;
use crate::dataset::rowids::get_row_id_index;
use crate::io::exec::PreFilterSource;
use crate::io::exec::utils::{PreFilterMasks, build_prefilter_in_domain};

use super::MatchQueryExec;
use super::query_tokens::tokenizer_for_match_query;
use super::segments::{
    fts_segments_are_address_domain, open_fts_segments, segments_the_prefilter_may_match,
};
use super::selection::FtsIndexMetrics;

/// Leaf indexed FTS query eligible for direct `bm25_search_prepared_after` execution.
pub enum IndexedFtsLeaf<'a> {
    Match(&'a MatchQuery),
    Phrase(&'a PhraseQuery),
}

/// Execute a single-column fully-indexed `Match(boost == 1.0)` or `Phrase` query
/// with an optional exclusive [`FtsSearchAfter`] cursor, returning up to `limit`
/// `(row_addr, score)` pairs strictly ordered by `(score DESC, _rowaddr ASC)`.
#[allow(clippy::too_many_arguments)]
pub async fn execute_indexed_fts_search_after(
    dataset: Arc<Dataset>,
    column: &str,
    leaf: IndexedFtsLeaf<'_>,
    segments: &[IndexMetadata],
    prefilter_source: &PreFilterSource,
    limit: usize,
    after: Option<FtsSearchAfter>,
    context: Arc<TaskContext>,
) -> Result<Vec<(u64, f32)>> {
    if limit == 0 || segments.is_empty() {
        return Ok(Vec::new());
    }

    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = Arc::new(FtsIndexMetrics::new(&metrics_set, 0));

    let address_domain = fts_segments_are_address_domain(&dataset, segments)?;
    let indices = open_fts_segments(&dataset, column, segments, &metrics.index_metrics).await?;
    let Some(first_index) = indices.first() else {
        return Ok(Vec::new());
    };

    let memory_pool = Some(Arc::clone(context.memory_pool()));
    let mut pre_filter = build_prefilter_in_domain(
        context,
        0,
        prefilter_source,
        dataset.clone(),
        segments,
        PreFilterMasks::default(),
        &metrics_set,
        address_domain,
    )
    .await?;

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

    let (tokens, params, operator) = match leaf {
        IndexedFtsLeaf::Match(query) => {
            let params = MatchQueryExec::effective_params(
                query,
                FtsSearchParams::new().with_limit(Some(limit)),
            );
            let mut tokenizer = tokenizer_for_match_query(first_index, query.fuzziness);
            let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer)?;
            (tokens, params, query.operator)
        }
        IndexedFtsLeaf::Phrase(query) => {
            let params = FtsSearchParams::new()
                .with_limit(Some(limit))
                .with_phrase_slop(Some(query.slop));
            let mut tokenizer = first_index.tokenizer();
            let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer)?;
            (tokens, params, Operator::And)
        }
    };

    if tokens.is_empty() {
        return Ok(Vec::new());
    }

    // Build global vocabulary + BM25 scorer across ALL committed segments BEFORE
    // prefilter segment pruning so IDF and avgdl remain exact for the whole index.
    let prepared = Arc::new(
        prepare_bm25_query_with_operator(
            &indices,
            tokens,
            &params,
            operator,
            Some(metrics.as_ref()),
            None,
        )
        .await?,
    );

    pre_filter.wait_for_ready().await?;
    let surviving_indices = segments_the_prefilter_may_match(
        &dataset,
        &indices,
        segments,
        pre_filter.as_ref(),
        address_domain,
        &metrics,
    )
    .await;

    if surviving_indices.is_empty() {
        return Ok(Vec::new());
    }

    // Legacy `_rowid`-domain segments on a `stable_row_ids` dataset store logical
    // row IDs instead of physical `_rowaddr`s. Translate to snapshot `_rowaddr`
    // inside `bm25_search_prepared_after` so every segment's local collector orders
    // and prunes in the canonical `(score DESC, _rowaddr ASC)` domain.
    let row_id_to_addr: Option<RowIdToAddrFn> = if !address_domain
        && dataset.manifest.uses_stable_row_ids()
    {
        let row_id_index = get_row_id_index(&dataset).await?.ok_or_else(|| {
            Error::internal("stable_row_ids dataset is missing row_id_index for FTS search-after")
        })?;
        Some(Arc::new(move |row_id: u64| {
            row_id_index.get(row_id).map(|addr| addr.map(u64::from))
        }))
    } else {
        None
    };

    search_segments_after(
        &surviving_indices,
        prepared,
        Arc::new(params),
        operator,
        pre_filter,
        metrics,
        limit,
        after,
        row_id_to_addr,
        memory_pool,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn search_segments_after(
    indices: &[Arc<InvertedIndex>],
    prepared: Arc<PreparedBm25Query>,
    params: Arc<FtsSearchParams>,
    operator: Operator,
    pre_filter: Arc<dyn PreFilter>,
    metrics: Arc<FtsIndexMetrics>,
    limit: usize,
    after: Option<FtsSearchAfter>,
    row_id_to_addr: Option<RowIdToAddrFn>,
    memory_pool: Option<Arc<dyn datafusion::execution::memory_pool::MemoryPool>>,
) -> Result<Vec<(u64, f32)>> {
    if indices.len() == 1 {
        let mut results = indices[0]
            .bm25_search_prepared_after(
                prepared,
                params,
                operator,
                pre_filter,
                metrics,
                after,
                row_id_to_addr,
                memory_pool,
            )
            .await?;
        results.truncate(limit);
        return Ok(results);
    }

    let searches = indices.iter().map(|index| {
        let index = Arc::clone(index);
        let prepared = Arc::clone(&prepared);
        let params = Arc::clone(&params);
        let pre_filter = Arc::clone(&pre_filter);
        let metrics = Arc::clone(&metrics);
        let row_id_to_addr = row_id_to_addr.clone();
        let memory_pool = memory_pool.clone();
        async move {
            index
                .bm25_search_prepared_after(
                    prepared,
                    params,
                    operator,
                    pre_filter,
                    metrics,
                    after,
                    row_id_to_addr,
                    memory_pool,
                )
                .await
        }
    });

    let mut result_stream =
        stream::iter(searches).buffer_unordered(get_num_compute_intensive_cpus());

    // Bounded min-heap on `(OrderedFloat(score), Reverse(row_addr))` wrapped in `Reverse`
    // so `peek()` is the worst retained entry (lowest score, or highest `_rowaddr` on tie).
    let mut heap: BinaryHeap<Reverse<(OrderedFloat, Reverse<u64>)>> =
        BinaryHeap::with_capacity(limit.min(4096));

    while let Some(segment_hits) = result_stream.try_next().await? {
        for (row_addr, score) in segment_hits {
            let norm = normalize_fts_score(score);
            if let Some(after_cursor) = after
                && !after_cursor.accepts(norm, row_addr)
            {
                continue;
            }
            let key = (OrderedFloat(norm), Reverse(row_addr));
            if heap.len() < limit {
                heap.push(Reverse(key));
            } else if heap.peek().is_some_and(|worst| worst.0 < key) {
                heap.pop();
                heap.push(Reverse(key));
            }
        }
    }

    let mut out: Vec<(u64, f32)> = heap
        .into_iter()
        .map(|Reverse((score, Reverse(row_addr)))| (row_addr, score.0))
        .collect();
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(out)
}
