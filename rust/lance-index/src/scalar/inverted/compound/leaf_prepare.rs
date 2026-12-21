// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Batched BM25 statistics preparation for multi-leaf compound FTS queries.
//!
//! Unfolded compound queries (`prepare_compound_query` and
//! `prepare_fts_global_statistics`) expand each leaf independently in memory
//! using `expand_query_tokens`, then fetch BM25 statistics once for the
//! deduplicated union of terms via `load_bm25_stats_for_terms`. Single-leaf
//! queries, pre-prepared leaves, and injected `base_scorer` calls stay on the
//! existing `prepare_bm25_query_with_operator` path.

use std::collections::HashMap;
use std::sync::Arc;

use lance_core::{Error, Result};

use super::super::{
    InvertedIndex, PreparedBm25Query, expand_query_tokens, load_bm25_stats_for_terms,
    prepare_bm25_query_with_operator,
    query::{FtsSearchParams, Tokens},
    scorer::MemBM25Scorer,
};
use super::{
    LeafQuery, PreparedFtsGlobalStatistics, PreparedFtsQueryLeaf, PreparedLeaf, tokenize_leaf,
};
use crate::metrics::MetricsCollector;

struct ExpandedLeaf {
    leaf: LeafQuery,
    effective_params: FtsSearchParams,
    tokens: Arc<Tokens>,
    has_all_query_positions: bool,
    /// Union-term ordinal for each token in `tokens`.
    union_term_by_token: Box<[usize]>,
}

type PreparedBatchedLeaves = (
    Arc<MemBM25Scorer>,
    Vec<(LeafQuery, FtsSearchParams, PreparedBm25Query)>,
);

fn wrap_prepared_leaf(leaf: &LeafQuery, prepared: PreparedBm25Query) -> PreparedFtsQueryLeaf {
    match leaf {
        LeafQuery::Match(_) => PreparedFtsQueryLeaf::Match(prepared),
        LeafQuery::Phrase(_) => PreparedFtsQueryLeaf::Phrase(prepared),
    }
}

fn slice_leaf_scorer(
    union_scorer: &MemBM25Scorer,
    union_terms: &[String],
    union_term_by_token: &[usize],
) -> Result<Arc<MemBM25Scorer>> {
    let mut token_docs = HashMap::with_capacity(union_term_by_token.len());
    for &union_idx in union_term_by_token {
        let term = &union_terms[union_idx];
        if token_docs.contains_key(term.as_str()) {
            continue;
        }
        let df = *union_scorer.token_docs.get(term.as_str()).ok_or_else(|| {
            Error::internal(format!(
                "global BM25 scorer is missing compound FTS term '{term}'"
            ))
        })?;
        token_docs.insert(term.clone(), df);
    }
    Ok(Arc::new(MemBM25Scorer::new(
        union_scorer.total_tokens,
        union_scorer.num_docs,
        token_docs,
    )))
}

async fn prepare_batched_leaves(
    indices: &[Arc<InvertedIndex>],
    first_index: &InvertedIndex,
    leaf_queries: Vec<LeafQuery>,
    params: &FtsSearchParams,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<PreparedBatchedLeaves> {
    if indices.iter().any(|index| {
        crate::scalar::lance_format::index_payload_budget(index.store.as_ref()).is_some()
    }) {
        return Err(Error::backpressure(
            "admitted FTS statistics must prepare each leaf under its query budget",
        ));
    }
    let mut union_terms = Vec::new();
    let mut union_ordinals: HashMap<String, usize> = HashMap::new();
    let mut expanded_leaves = Vec::with_capacity(leaf_queries.len());

    for leaf in leaf_queries {
        let effective_params = leaf.effective_params(params);
        let query_tokens = tokenize_leaf(first_index, &leaf, &effective_params)?;
        let (tokens, has_all_query_positions) =
            expand_query_tokens(indices, query_tokens, &effective_params, leaf.operator())?;
        let union_term_by_token = tokens
            .as_ref()
            .into_iter()
            .map(|token| match union_ordinals.get(token.as_str()) {
                Some(&idx) => idx,
                None => {
                    let idx = union_terms.len();
                    union_terms.push(token.clone());
                    union_ordinals.insert(token.clone(), idx);
                    idx
                }
            })
            .collect();
        expanded_leaves.push(ExpandedLeaf {
            leaf,
            effective_params,
            tokens,
            has_all_query_positions,
            union_term_by_token,
        });
    }

    // Read corpus totals and deduplicated document frequencies once so leaves
    // share a single consistent scorer snapshot and cannot disagree on counts.
    let (union_scorer, union_term_ids) =
        load_bm25_stats_for_terms(indices, &union_terms, Box::new([]), metrics).await?;

    let mut prepared = Vec::with_capacity(expanded_leaves.len());
    for expanded in expanded_leaves {
        let scorer = slice_leaf_scorer(
            union_scorer.as_ref(),
            &union_terms,
            &expanded.union_term_by_token,
        )?;
        let term_ids = union_term_ids
            .as_ref()
            .map(|ids| Arc::new(ids.with_term_by_token(expanded.union_term_by_token)));
        prepared.push((
            expanded.leaf,
            expanded.effective_params,
            PreparedBm25Query {
                tokens: expanded.tokens,
                scorer,
                has_all_query_positions: expanded.has_all_query_positions,
                can_reuse_scorer: true,
                term_ids,
                admitted_budget: None,
                _admitted_stats: None,
            },
        ));
    }

    Ok((union_scorer, prepared))
}

pub(super) async fn prepare_fts_global_statistics_leaves(
    indices: &[Arc<InvertedIndex>],
    first_index: &InvertedIndex,
    leaf_queries: Vec<LeafQuery>,
    params: &FtsSearchParams,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<PreparedFtsGlobalStatistics> {
    super::super::reject_admitted_compound_inputs(indices, None)?;
    if let [leaf] = leaf_queries.as_slice() {
        let effective_params = leaf.effective_params(params);
        let tokens = tokenize_leaf(first_index, leaf, &effective_params)?;
        let prepared = prepare_bm25_query_with_operator(
            indices,
            tokens,
            &effective_params,
            leaf.operator(),
            metrics,
            None,
        )
        .await?;
        let scorer = prepared.scorer().clone();
        return Ok(PreparedFtsGlobalStatistics {
            scorer,
            query_leaves: vec![wrap_prepared_leaf(leaf, prepared)],
        });
    }

    let (scorer, prepared_leaves) =
        prepare_batched_leaves(indices, first_index, leaf_queries, params, metrics).await?;
    let query_leaves = prepared_leaves
        .into_iter()
        .map(|(leaf, _, prepared)| wrap_prepared_leaf(&leaf, prepared))
        .collect();
    Ok(PreparedFtsGlobalStatistics {
        scorer,
        query_leaves,
    })
}

pub(super) async fn prepare_compound_leaves(
    indices: &[Arc<InvertedIndex>],
    first_index: &InvertedIndex,
    leaf_queries: Vec<LeafQuery>,
    params: &FtsSearchParams,
    metrics: &dyn MetricsCollector,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
) -> Result<Vec<PreparedLeaf>> {
    super::super::reject_admitted_compound_inputs(indices, prepared_leaves)?;
    if let Some(prepared_leaves) = prepared_leaves {
        return Ok(leaf_queries
            .into_iter()
            .zip(prepared_leaves.iter().cloned())
            .map(|(leaf, query)| PreparedLeaf {
                query,
                params: Arc::new(leaf.effective_params(params)),
                operator: leaf.operator(),
            })
            .collect());
    }

    if base_scorer.is_some() || leaf_queries.len() <= 1 {
        let mut leaves = Vec::with_capacity(leaf_queries.len());
        for leaf in leaf_queries {
            let effective_params = leaf.effective_params(params);
            let tokens = tokenize_leaf(first_index, &leaf, &effective_params)?;
            let operator = leaf.operator();
            let query = prepare_bm25_query_with_operator(
                indices,
                tokens,
                &effective_params,
                operator,
                Some(metrics),
                base_scorer.clone(),
            )
            .await?;
            leaves.push(PreparedLeaf {
                query: Arc::new(query),
                params: Arc::new(effective_params),
                operator,
            });
        }
        return Ok(leaves);
    }

    let (_, prepared_leaves) =
        prepare_batched_leaves(indices, first_index, leaf_queries, params, Some(metrics)).await?;
    Ok(prepared_leaves
        .into_iter()
        .map(|(leaf, effective_params, prepared)| PreparedLeaf {
            query: Arc::new(prepared),
            params: Arc::new(effective_params),
            operator: leaf.operator(),
        })
        .collect())
}
