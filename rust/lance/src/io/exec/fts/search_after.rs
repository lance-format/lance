// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Indexed FTS search-after execution for exact `(score DESC, _rowaddr ASC)` cursor pagination.

#[cfg(test)]
use std::collections::HashMap;
use std::sync::Arc;
#[cfg(test)]
use std::sync::{LazyLock, Mutex};

use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryPool;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::stream::{self, StreamExt, TryStreamExt};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, Result};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::query::{
    FtsSearchAfter, FtsSearchParams, MatchQuery, Operator, PhraseQuery, RowIdToAddrFn,
    try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    FtsSearchMemory, FtsSearchResults, InvertedIndex, MemBM25Scorer, PreparedBm25Query,
    prepare_bm25_query_with_operator,
};
use lance_select::RowAddrMask;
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

mod cursor_heap;
pub use cursor_heap::FtsCursorHeap;

#[cfg(test)]
static LAST_INDEXED_SEARCH_AFTER_STATS: LazyLock<Mutex<HashMap<String, (usize, usize)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(test)]
pub fn last_indexed_search_after_stats_for_column(column: &str) -> (usize, usize) {
    LAST_INDEXED_SEARCH_AFTER_STATS
        .lock()
        .unwrap()
        .get(column)
        .copied()
        .unwrap_or((0, 0))
}

#[cfg(test)]
pub fn reset_indexed_search_after_stats_for_column(column: &str) {
    LAST_INDEXED_SEARCH_AFTER_STATS
        .lock()
        .unwrap()
        .remove(column);
}

/// Optional global scorer / prepared query published by a mixed FTS flat arm.
pub type SharedScorerOverride = (Arc<MemBM25Scorer>, Option<Arc<PreparedBm25Query>>);

/// Leaf indexed FTS query eligible for direct `bm25_search_prepared_after` execution.
pub enum IndexedFtsLeaf<'a> {
    Match(&'a MatchQuery),
    Phrase(&'a PhraseQuery),
}

/// Execute a single-column indexed `Match(boost > 0, finite)` or `Phrase` query
/// (standalone or as the bounded indexed arm of a mixed indexed+unindexed query)
/// with an optional exclusive [`FtsSearchAfter`] cursor, returning up to `limit`
/// `(row_addr, score)` pairs strictly ordered by `(score DESC, _rowaddr ASC)`.
///
/// Returns `Ok(None)` if any target segment uses the frozen legacy inverted
/// index format so the caller falls back to the scanner's shared general FTS
/// pagination path without extending legacy readers.
#[allow(clippy::too_many_arguments)]
pub async fn execute_indexed_fts_search_after(
    dataset: Arc<Dataset>,
    column: &str,
    leaf: IndexedFtsLeaf<'_>,
    segments: &[IndexMetadata],
    prefilter_source: &PreFilterSource,
    limit: usize,
    after: Option<FtsSearchAfter>,
    shared_scorer_override: Option<SharedScorerOverride>,
    external_mask: Option<Arc<RowAddrMask>>,
    context: Arc<TaskContext>,
) -> Result<Option<FtsSearchResults<(u64, f32)>>> {
    if limit == 0 || segments.is_empty() {
        return Ok(Some(FtsSearchResults::unaccounted(Vec::new())));
    }

    let Some(search) = IndexedFtsSearch::open(&dataset, column, segments, context).await? else {
        return Ok(None);
    };
    search
        .execute(
            leaf,
            prefilter_source,
            limit,
            after,
            shared_scorer_override,
            external_mask,
        )
        .await
        .map(Some)
}

/// The opened indexed arm of a direct cursor page. Legacy segments decline
/// this path before a mixed page starts retaining hits from the flat arm.
pub struct IndexedFtsSearch<'a> {
    dataset: &'a Arc<Dataset>,
    #[cfg(test)]
    column: &'a str,
    segments: &'a [IndexMetadata],
    context: Arc<TaskContext>,
    indices: Vec<Arc<InvertedIndex>>,
    address_domain: bool,
    metrics_set: ExecutionPlanMetricsSet,
    metrics: Arc<FtsIndexMetrics>,
    memory: Option<Arc<FtsSearchMemory>>,
}

impl<'a> IndexedFtsSearch<'a> {
    pub async fn open(
        dataset: &'a Arc<Dataset>,
        column: &'a str,
        segments: &'a [IndexMetadata],
        context: Arc<TaskContext>,
    ) -> Result<Option<Self>> {
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = Arc::new(FtsIndexMetrics::new(&metrics_set, 0));
        let address_domain = fts_segments_are_address_domain(dataset, segments)?;
        let indices = open_fts_segments(dataset, column, segments, &metrics.index_metrics).await?;
        if indices.iter().any(|index| index.is_legacy()) {
            return Ok(None);
        }
        let memory = FtsSearchMemory::for_pool(context.memory_pool());
        Ok(Some(Self {
            dataset,
            #[cfg(test)]
            column,
            segments,
            context,
            indices,
            address_domain,
            metrics_set,
            metrics,
            memory,
        }))
    }

    pub fn memory(&self) -> Option<&FtsSearchMemory> {
        self.memory.as_deref()
    }

    pub async fn execute(
        self,
        leaf: IndexedFtsLeaf<'_>,
        prefilter_source: &PreFilterSource,
        limit: usize,
        after: Option<FtsSearchAfter>,
        shared_scorer_override: Option<SharedScorerOverride>,
        external_mask: Option<Arc<RowAddrMask>>,
    ) -> Result<FtsSearchResults<(u64, f32)>> {
        let Self {
            dataset,
            #[cfg(test)]
            column,
            segments,
            context,
            indices,
            address_domain,
            metrics_set,
            metrics,
            memory,
        } = self;
        let Some(first_index) = indices.first() else {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        };
        let memory_pool = Some(Arc::clone(context.memory_pool()));
        let mut pre_filter = build_prefilter_in_domain(
            context,
            0,
            prefilter_source,
            dataset.clone(),
            segments,
            PreFilterMasks {
                overlay_block: None,
                external_mask,
            },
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

        let (tokens, params, operator, boost) = match leaf {
            IndexedFtsLeaf::Match(query) => {
                let params = MatchQueryExec::effective_params(
                    query,
                    FtsSearchParams::new().with_limit(Some(limit)),
                );
                let mut tokenizer = tokenizer_for_match_query(first_index, query.fuzziness);
                let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer)?;
                (tokens, params, query.operator, query.boost)
            }
            IndexedFtsLeaf::Phrase(query) => {
                let params = FtsSearchParams::new()
                    .with_limit(Some(limit))
                    .with_phrase_slop(Some(query.slop));
                let mut tokenizer = first_index.tokenizer();
                let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer)?;
                (tokens, params, Operator::And, 1.0_f32)
            }
        };

        if tokens.is_empty() {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }

        // Build global vocabulary + BM25 scorer across ALL committed segments BEFORE
        // prefilter segment pruning so IDF and avgdl remain exact for the whole index
        // (or adopt the combined corpus scorer / prepared query from a mixed flat arm).
        let prepared = match shared_scorer_override {
            Some((_, Some(prepared_query))) => prepared_query,
            Some((base_scorer, None)) => Arc::new(
                prepare_bm25_query_with_operator(
                    &indices,
                    tokens,
                    &params,
                    operator,
                    Some(metrics.as_ref()),
                    Some(base_scorer),
                )
                .await?,
            ),
            None => Arc::new(
                prepare_bm25_query_with_operator(
                    &indices,
                    tokens,
                    &params,
                    operator,
                    Some(metrics.as_ref()),
                    None,
                )
                .await?,
            ),
        };

        pre_filter.wait_for_ready().await?;
        let surviving_indices = segments_the_prefilter_may_match(
            dataset,
            &indices,
            segments,
            pre_filter.as_ref(),
            address_domain,
            &metrics,
        )
        .await;

        if surviving_indices.is_empty() {
            return Ok(FtsSearchResults::unaccounted(Vec::new()));
        }

        // Legacy `_rowid`-domain segments on a `stable_row_ids` dataset store logical
        // row IDs instead of physical `_rowaddr`s. Translate to snapshot `_rowaddr`
        // inside `bm25_search_prepared_after` so every segment's local collector orders
        // and prunes in the canonical `(score DESC, _rowaddr ASC)` domain.
        let row_id_to_addr: Option<RowIdToAddrFn> =
            if !address_domain && dataset.manifest.uses_stable_row_ids() {
                let row_id_index = get_row_id_index(dataset).await?.ok_or_else(|| {
                    Error::internal(
                        "stable_row_ids dataset is missing row_id_index for FTS search-after",
                    )
                })?;
                Some(Arc::new(move |row_id: u64| {
                    row_id_index.get(row_id).map(|addr| addr.map(u64::from))
                }))
            } else {
                None
            };

        let hits = search_segments_after(
            &surviving_indices,
            prepared,
            Arc::new(params),
            operator,
            pre_filter,
            metrics,
            limit,
            after,
            boost,
            row_id_to_addr,
            memory_pool,
            memory,
        )
        .await?;
        #[cfg(test)]
        {
            LAST_INDEXED_SEARCH_AFTER_STATS
                .lock()
                .unwrap()
                .insert(column.to_owned(), (limit, hits.len()));
        }
        Ok(hits)
    }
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
    boost: f32,
    row_id_to_addr: Option<RowIdToAddrFn>,
    memory_pool: Option<Arc<dyn MemoryPool>>,
    memory: Option<Arc<FtsSearchMemory>>,
) -> Result<FtsSearchResults<(u64, f32)>> {
    if indices.len() == 1 {
        let mut results = indices[0]
            .bm25_search_prepared_after_with_memory(
                prepared,
                params,
                operator,
                pre_filter,
                metrics,
                after,
                boost,
                row_id_to_addr,
                memory_pool,
                memory,
            )
            .await?;
        results.rows.truncate(limit);
        return Ok(results);
    }

    let searches: Vec<_> = indices
        .iter()
        .map(|index| {
            let index = Arc::clone(index);
            let prepared = Arc::clone(&prepared);
            let params = Arc::clone(&params);
            let pre_filter = Arc::clone(&pre_filter);
            let metrics = Arc::clone(&metrics);
            let row_id_to_addr = row_id_to_addr.clone();
            let memory_pool = memory_pool.clone();
            let memory = memory.clone();
            async move {
                index
                    .bm25_search_prepared_after_with_memory(
                        prepared,
                        params,
                        operator,
                        pre_filter,
                        metrics,
                        after,
                        boost,
                        row_id_to_addr,
                        memory_pool,
                        memory,
                    )
                    .await
            }
        })
        .collect();

    let mut result_stream =
        stream::iter(searches).buffer_unordered(get_num_compute_intensive_cpus());

    let mut heap = FtsCursorHeap::new(limit, after, memory.as_deref());
    while let Some(segment_hits) = result_stream.try_next().await? {
        heap.merge(segment_hits)?;
    }
    Ok(heap.finish())
}
