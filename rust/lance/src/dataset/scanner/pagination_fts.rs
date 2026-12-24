// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical execution and canonical fingerprinting for cursor-paginated
//! full-text search (`CursorState::FtsSearchAfter`).
//!
//! All FTS pagination modes share the single canonical total order
//! `(normalize_fts_score(_score) DESC, _rowaddr ASC)`:
//! - **Path 3A (`try_execute_indexed_fts_search_after`)**: single-column
//!   indexed (and mixed indexed+unindexed) `Match(boost > 0, finite)` and
//!   `Phrase` queries execute the indexed arm directly via
//!   `InvertedIndex::bm25_search_prepared_after` using WAND/MaxScore/
//!   BulkConjunction with `CompetitiveFloorMode::Inclusive` and a bounded
//!   winner heap.
//! - **Path 3B (`execute_general_fts_search_after`)**: flat, overlay-backed,
//!   non-positive/non-finite `boost`, `MultiMatch`, `Boolean`, `Boost`, and
//!   `CombinedFields` queries evaluate the exact unbounded FTS plan, resolve
//!   `_rowid -> _rowaddr` under `stable_row_ids`, filter strictly after
//!   `FtsSearchAfter`, and retain the top `page_limit + 1` rows in an `O(k)`
//!   heap.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_schema::DataType;
use datafusion::config::ConfigOptions;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use futures::TryStreamExt;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion::exec::{LanceExecutionOptions, execute_plan_with_context};
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{
    FtsQuery, FtsSearchAfter, MatchQuery, Operator, normalize_fts_score,
};
use lance_index::scalar::inverted::{
    DocumentGranularity, INVERTED_INDEX_VERSION_V2, INVERTED_INDEX_VERSION_V3, SCORE_COL,
};
use lance_index::vector::graph::OrderedFloat;

use crate::dataset::SnapshotIdentity;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::scalar::inverted::{load_segment_details, resolve_fts_field};
use crate::io::exec::fts::SharedFtsScorer;
use crate::io::exec::fts::search_after::{
    FtsCursorHeap, IndexedFtsLeaf, IndexedFtsSearch, execute_indexed_fts_search_after,
};
use crate::io::exec::{FilterPlan as ExprFilterPlan, get_physical_optimizer};
use lance_index::scalar::inverted::{FtsSearchResults, reserve_bytes};
use lance_select::MaskDomain;

use super::Scanner;
use super::fts::{
    FlatMatchFilter, FtsOverlayPlan, load_physical_fts_details, normalize_fts_query,
    phrase_needs_positions,
};
use super::metadata::{CountSource, MetadataExecutionError, QueryResult};
use super::pagination::{CursorState, PageRequest, PageTokenV1, encode_page_token};
use super::pagination_exec::{encode_len_bytes, pagination_err};
use crate::index::visibility::IndexVisibility;

fn encode_opt_str(val: Option<&str>, out: &mut Vec<u8>) {
    match val {
        Some(s) => {
            out.push(1);
            encode_len_bytes(out, s.as_bytes());
        }
        None => out.push(0),
    }
}

fn encode_opt_u32(val: Option<u32>, out: &mut Vec<u8>) {
    match val {
        Some(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        None => out.push(0),
    }
}

fn encode_granularity(g: Option<DocumentGranularity>, out: &mut Vec<u8>) {
    let tag = match g {
        None => 0u8,
        Some(DocumentGranularity::Row) => 1u8,
        Some(DocumentGranularity::ListElement) => 2u8,
    };
    out.push(tag);
}

fn encode_operator(op: Operator, out: &mut Vec<u8>) {
    let tag = match op {
        Operator::And => 1u8,
        Operator::Or => 2u8,
    };
    out.push(tag);
}

fn encode_match_query(m: &MatchQuery, out: &mut Vec<u8>) {
    // A separate tag keeps the encoding of every query without the flag, and
    // so the fingerprints of cursors issued before it existed, unchanged.
    let tag: &[u8] = if m.last_as_prefix {
        b"MatchLastAsPrefix"
    } else {
        b"Match"
    };
    encode_len_bytes(out, tag);
    encode_opt_str(m.column.as_deref(), out);
    encode_len_bytes(out, m.terms.as_bytes());
    out.extend_from_slice(&normalize_fts_score(m.boost).to_bits().to_le_bytes());
    encode_opt_u32(m.fuzziness, out);
    out.extend_from_slice(&(m.max_expansions as u64).to_le_bytes());
    encode_operator(m.operator, out);
    out.extend_from_slice(&m.prefix_length.to_le_bytes());
    encode_granularity(m.document_granularity, out);
}

/// Lossless, boundary-preserving canonical encoding of an [`FtsQuery`] for
/// pagination query fingerprinting.
pub(super) fn encode_fts_query_canonical(query: &FtsQuery, out: &mut Vec<u8>) {
    match query {
        FtsQuery::Match(m) => encode_match_query(m, out),
        FtsQuery::Phrase(p) => {
            // A separate tag for the flag, as for `last_as_prefix` above.
            let tag: &[u8] = if p.allow_text_fallback {
                b"PhraseAllowTextFallback"
            } else {
                b"Phrase"
            };
            encode_len_bytes(out, tag);
            encode_opt_str(p.column.as_deref(), out);
            encode_len_bytes(out, p.terms.as_bytes());
            out.extend_from_slice(&p.slop.to_le_bytes());
            encode_granularity(p.document_granularity, out);
        }
        FtsQuery::Boost(b) => {
            encode_len_bytes(out, b"Boost");
            out.extend_from_slice(
                &normalize_fts_score(b.negative_boost)
                    .to_bits()
                    .to_le_bytes(),
            );
            encode_fts_query_canonical(&b.positive, out);
            encode_fts_query_canonical(&b.negative, out);
        }
        FtsQuery::MultiMatch(mm) => {
            encode_len_bytes(out, b"MultiMatch");
            out.extend_from_slice(&(mm.match_queries.len() as u64).to_le_bytes());
            for mq in &mm.match_queries {
                encode_match_query(mq, out);
            }
        }
        FtsQuery::Boolean(b) => {
            encode_len_bytes(out, b"Boolean");
            out.extend_from_slice(&(b.must.len() as u64).to_le_bytes());
            for child in &b.must {
                encode_fts_query_canonical(child, out);
            }
            out.extend_from_slice(&(b.should.len() as u64).to_le_bytes());
            for child in &b.should {
                encode_fts_query_canonical(child, out);
            }
            out.extend_from_slice(&(b.must_not.len() as u64).to_le_bytes());
            for child in &b.must_not {
                encode_fts_query_canonical(child, out);
            }
        }
        FtsQuery::CombinedFields(cf) => {
            encode_len_bytes(out, b"CombinedFields");
            encode_len_bytes(out, cf.terms().as_bytes());
            encode_operator(cf.operator(), out);
            out.extend_from_slice(&normalize_fts_score(cf.boost()).to_bits().to_le_bytes());
            let weighted = cf.weighted_columns();
            out.extend_from_slice(&(weighted.len() as u64).to_le_bytes());
            for (col, weight) in weighted {
                encode_len_bytes(out, col.as_bytes());
                out.extend_from_slice(&normalize_fts_score(weight).to_bits().to_le_bytes());
            }
        }
    }
}

impl Scanner {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn execute_fts_search_after_page(
        &self,
        base_scanner: &Self,
        resolved_fts: &FullTextSearchQuery,
        page_req: &PageRequest,
        page_limit: usize,
        emitted_before: u64,
        after: Option<FtsSearchAfter>,
        snapshot_version: u64,
        snapshot_id: &SnapshotIdentity,
        query_fp: String,
        counter: Option<CountSource>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> std::result::Result<QueryResult, MetadataExecutionError> {
        let filter_plan = base_scanner
            .create_filter_plan(
                base_scanner.use_scalar_index,
                None,
                Some(DocumentGranularity::Row),
            )
            .await?;
        if filter_plan.post_materialization_expr().is_some() {
            return Err(Error::invalid_input(
                "Post-materialization _rowoffset predicates cannot be combined with full text search",
            )
            .into());
        }

        let probe_limit = page_limit.saturating_add(1);

        // Phase A: select up to `page_limit + 1` `(row_addr, score)` pairs strictly
        // after `after` in canonical `(score DESC, _rowaddr ASC)` order.
        let mut hits = if let Some(indexed_hits) = self
            .try_execute_indexed_fts_search_after(
                base_scanner,
                &filter_plan.expr_filter_plan,
                resolved_fts,
                probe_limit,
                after,
                options.clone(),
                context.clone(),
            )
            .await?
        {
            indexed_hits
        } else {
            FtsSearchResults::unaccounted(
                self.execute_general_fts_search_after(
                    base_scanner,
                    &filter_plan.expr_filter_plan,
                    resolved_fts,
                    probe_limit,
                    after,
                    options.clone(),
                    context.clone(),
                )
                .await?,
            )
        };

        let has_more_after_probe = hits.len() > page_limit;
        hits.rows.truncate(page_limit);
        let (hits, hit_memory) = hits.into_parts();
        let winner_memory = hit_memory
            .reservation()
            .map(|reservation| reservation.new_empty());
        reserve_bytes(
            winner_memory.as_ref(),
            hits.len() * (size_of::<u64>() + size_of::<f32>()),
        )?;
        let mut winner_addrs = Vec::with_capacity(hits.len());
        let mut winner_scores = Vec::with_capacity(hits.len());
        for (addr, score) in hits {
            let norm = normalize_fts_score(score);
            if !norm.is_finite() {
                return Err(Error::internal(format!(
                    "FTS pagination encountered non-finite score {norm} for row_addr={addr}"
                ))
                .into());
            }
            winner_addrs.push(addr);
            winner_scores.push(norm);
        }
        drop(hit_memory);

        // Phase B: respect soft `max_page_bytes` before Blob hydration and hydrate
        // user-projected columns (carrying `_score`) ONLY for the deliverable prefix.
        let (deliverable_addrs, row_known_bytes, truncated_by_bytes, incremental_hydration) = self
            .inspect_blob_page_plan(
                &winner_addrs,
                Some(&winner_scores),
                page_req.max_page_bytes,
                options.clone(),
                context.clone(),
            )
            .await?;
        let deliverable_scores = &winner_scores[..deliverable_addrs.len()];

        let (batches, delivered_rows, truncated_during_stream, out_schema) = self
            .hydrate_ordered_addrs(
                base_scanner,
                &deliverable_addrs,
                Some(deliverable_scores),
                &row_known_bytes,
                page_req.max_page_bytes,
                incremental_hydration,
                options,
                context,
            )
            .await?;

        let truncated_early = truncated_by_bytes || truncated_during_stream;
        let new_emitted = emitted_before.saturating_add(delivered_rows as u64);
        let reached_max_results = page_req
            .max_results
            .is_some_and(|cap| new_emitted >= cap as u64);
        let has_more =
            !reached_max_results && delivered_rows > 0 && (has_more_after_probe || truncated_early);

        let next_token = if has_more {
            let last_idx = delivered_rows - 1;
            let last_score = normalize_fts_score(winner_scores[last_idx]);
            let tok = PageTokenV1::new(
                snapshot_version,
                snapshot_id,
                query_fp,
                new_emitted,
                CursorState::FtsSearchAfter {
                    score_bits: last_score.to_bits(),
                    row_addr: winner_addrs[last_idx],
                },
            );
            Some(encode_page_token(&tok).map_err(pagination_err)?)
        } else {
            None
        };

        Ok(self.build_paginated_query_result(batches, out_schema, counter, next_token))
    }

    /// Path 3A: direct indexed WAND/MaxScore/BulkConjunction search-after for
    /// single-column `Match(boost > 0, finite)` or `Phrase` queries with no
    /// row-level overlays — covering BOTH fully-indexed AND mixed
    /// indexed+unindexed tables so the indexed arm always stays bounded at
    /// `O(probe_limit)` (`page_limit + 1`).
    #[allow(clippy::too_many_arguments)]
    async fn try_execute_indexed_fts_search_after(
        &self,
        base_scanner: &Self,
        filter_plan: &ExprFilterPlan,
        resolved_fts: &FullTextSearchQuery,
        probe_limit: usize,
        after: Option<FtsSearchAfter>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<Option<FtsSearchResults<(u64, f32)>>> {
        let was_unwrapped_boolean = !matches!(
            &resolved_fts.query,
            FtsQuery::Match(_) | FtsQuery::Phrase(_)
        );
        let mut normalized_query = resolved_fts.query.clone();
        normalize_fts_query(&mut normalized_query);
        let (column, leaf, is_phrase) = match &normalized_query {
            FtsQuery::Match(m) if m.boost.is_finite() && m.boost > 0.0 => {
                let Some(col) = m.column.as_deref() else {
                    return Ok(None);
                };
                if m.document_granularity != Some(DocumentGranularity::Row) {
                    return Ok(None);
                }
                (col, IndexedFtsLeaf::Match(m), false)
            }
            FtsQuery::Phrase(p) => {
                let Some(col) = p.column.as_deref() else {
                    return Ok(None);
                };
                if p.document_granularity != Some(DocumentGranularity::Row) {
                    return Ok(None);
                }
                (col, IndexedFtsLeaf::Phrase(p), true)
            }
            _ => return Ok(None),
        };

        let resolved = resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)?;

        let Some(index) = self
            .fts_index_metadata(column, DocumentGranularity::Row)
            .await?
        else {
            return Ok(None);
        };

        let target_fragments = self.dataset.fragments();
        if target_fragments.is_empty() {
            return Ok(Some(FtsSearchResults::unaccounted(Vec::new())));
        }

        let unindexed_fragments = self.dataset.unindexed_fragments(&index.name).await?;
        if unindexed_fragments.len() == target_fragments.len() {
            if self.fast_search {
                return Ok(Some(FtsSearchResults::unaccounted(Vec::new())));
            }
            return Ok(None);
        }

        let preset_segments = match self
            .fts_overlay_plan(column, DocumentGranularity::Row, target_fragments)
            .await?
        {
            FtsOverlayPlan::Unchanged(segments) => segments,
            FtsOverlayPlan::RowLevel { .. } | FtsOverlayPlan::FullScan => return Ok(None),
        };

        let segments = match preset_segments {
            Some(segments) => segments,
            None => match self.fts_segments(column, DocumentGranularity::Row).await? {
                Some(segments) => segments,
                None => return Ok(None),
            },
        };
        if segments.is_empty() {
            return Ok(Some(FtsSearchResults::unaccounted(Vec::new())));
        }

        if let IndexedFtsLeaf::Phrase(phrase) = &leaf {
            let details = load_segment_details(&self.dataset, column, &segments).await?;
            if !details.with_position {
                let standalone = !was_unwrapped_boolean;
                if standalone && phrase.allow_text_fallback {
                    // The indexed search-after cannot confirm a phrase on text; the
                    // general path pages the exact phrase plan in the same order.
                    return Ok(None);
                }
                return Err(phrase_needs_positions(&index.name, standalone));
            }
        }

        let covered_fragments = base_scanner
            .fragments_covered_by_fts_query(&resolved_fts.query)
            .await?;
        let prefilter_source = base_scanner
            .prefilter_source(filter_plan, covered_fragments, MaskDomain::RowAddress)
            .await?;

        // Fully indexed (or `fast_search` ignoring unindexed fragments): run the
        // bounded indexed search-after directly (returns `Ok(None)` for legacy
        // inverted indices so Path 3B handles them via the shared fallback).
        if unindexed_fragments.is_empty() || self.fast_search {
            return execute_indexed_fts_search_after(
                self.dataset.clone(),
                column,
                leaf,
                &segments,
                &prefilter_source,
                probe_limit,
                after,
                None,
                base_scanner.external_row_mask.clone(),
                context,
            )
            .await;
        }

        // Preserve BM25 statistics and cursor continuity for a root Boolean
        // unwrapped to a single leaf on partial index coverage: Path 3A's mixed
        // arm uses shared indexed+unindexed corpus stats, whereas Boolean
        // queries stay on Path 3B's per-arm/hybrid stats domain.
        if was_unwrapped_boolean {
            return Ok(None);
        }

        let Some(indexed_search) =
            IndexedFtsSearch::open(&self.dataset, column, &segments, context.clone()).await?
        else {
            return Ok(None);
        };
        // The flat arm can publish the combined corpus scorer. Its retained
        // hits already belong to the heap that will merge the indexed hits.
        // Other memory used by flat scoring is outside indexed FTS accounting.
        let (match_query, match_params, is_fuzzy) = match &leaf {
            IndexedFtsLeaf::Match(m) => (
                (*m).clone(),
                resolved_fts.params().with_limit(None),
                m.expands_vocabulary(),
            ),
            IndexedFtsLeaf::Phrase(p) => (
                MatchQuery::new(p.terms.clone())
                    .with_column(p.column.clone())
                    .with_operator(Operator::And)
                    .with_document_granularity(DocumentGranularity::Row),
                resolved_fts
                    .params()
                    .with_limit(None)
                    .with_phrase_slop(Some(p.slop)),
                false,
            ),
        };

        let is_plain_text_field = !resolved.has_lists()
            && self
                .dataset
                .schema()
                .field_by_id(resolved.final_field_id)
                .is_some_and(|field| {
                    matches!(
                        field.data_type(),
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    )
                });
        let all_modern_segments =
            if base_scanner.filter.query_filter.is_none() && !is_fuzzy && is_plain_text_field {
                let details = futures::future::try_join_all(
                    segments
                        .iter()
                        .map(|segment| load_physical_fts_details(&self.dataset, column, segment)),
                )
                .await?;
                details.iter().all(|d| {
                    matches!(
                        d.posting_format_version,
                        Some(INVERTED_INDEX_VERSION_V2 | INVERTED_INDEX_VERSION_V3)
                    ) && (!is_phrase || d.with_position)
                })
            } else {
                false
            };

        let use_shared_scorer = all_modern_segments || is_fuzzy;
        let shared_scorer = use_shared_scorer.then(|| Arc::new(SharedFtsScorer::new()));

        let mut flat_plan = if use_shared_scorer {
            let candidate_filter = base_scanner
                .prefilter_source(
                    filter_plan,
                    unindexed_fragments.iter().map(|f| f.id as u32).collect(),
                    MaskDomain::RowAddress,
                )
                .await?;
            base_scanner
                .plan_flat_match_query(
                    unindexed_fragments,
                    IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                    &match_query,
                    &match_params,
                    FlatMatchFilter::AtEmission(candidate_filter),
                    shared_scorer.clone(),
                )
                .await?
        } else {
            base_scanner
                .plan_flat_match_query(
                    unindexed_fragments,
                    IndexVisibility::from_physical_rows(self.dataset.clone(), HashMap::new()),
                    &match_query,
                    &match_params,
                    FlatMatchFilter::BeforeScoring(filter_plan),
                    None,
                )
                .await?
        };
        if flat_plan
            .properties()
            .output_partitioning()
            .partition_count()
            > 1
        {
            flat_plan = Arc::new(CoalescePartitionsExec::new(flat_plan));
        }

        let mut heap = FtsCursorHeap::new(probe_limit, after, indexed_search.memory());
        let mut flat_stream = execute_plan_with_context(flat_plan, options, context)?;
        while let Some(batch) = flat_stream.try_next().await.map_err(Error::from)? {
            if batch.num_rows() == 0 {
                continue;
            }
            // The cursor is keyed by row address, which is what an FTS plan
            // already emits, so nothing is looked up to get one.
            let row_addrs = batch
                .column_by_name(ROW_ADDR)
                .ok_or_else(|| Error::internal("FTS flat plan batch missing _rowaddr column"))?
                .as_primitive::<UInt64Type>();
            let scores = batch
                .column_by_name(SCORE_COL)
                .ok_or_else(|| Error::internal("FTS flat plan batch missing _score column"))?
                .as_primitive::<Float32Type>();
            for i in 0..batch.num_rows() {
                let row_addr = row_addrs.value(i);
                let score = scores.value(i);
                if !score.is_finite() {
                    return Err(Error::internal(format!(
                        "FTS pagination encountered non-finite score {score} for row_addr={row_addr}"
                    )));
                }
                heap.push(row_addr, score)?;
            }
        }
        drop(flat_stream);

        let shared_scorer_override = match shared_scorer {
            Some(shared) => Some(shared.wait_with_prepared().await.map_err(Error::from)?),
            None => None,
        };

        let indexed_hits = indexed_search
            .execute(
                leaf,
                &prefilter_source,
                probe_limit,
                after,
                shared_scorer_override,
                base_scanner.external_row_mask.clone(),
            )
            .await?;
        heap.merge(indexed_hits)?;
        Ok(Some(heap.finish()))
    }

    /// Path 3B: exact fallback for flat, mixed indexed+unindexed, overlay-backed,
    /// `boost != 1.0`, `MultiMatch`, `Boolean`, `Boost`, and `CombinedFields` FTS
    /// queries. Streams the unbounded FTS plan into an `O(probe_limit)` heap in
    /// canonical `(score DESC, _rowaddr ASC)` order.
    #[allow(clippy::too_many_arguments)]
    async fn execute_general_fts_search_after(
        &self,
        base_scanner: &Self,
        filter_plan: &ExprFilterPlan,
        resolved_fts: &FullTextSearchQuery,
        probe_limit: usize,
        after: Option<FtsSearchAfter>,
        options: LanceExecutionOptions,
        context: Arc<TaskContext>,
    ) -> Result<Vec<(u64, f32)>> {
        if probe_limit == 0 {
            return Ok(Vec::new());
        }

        let unlimited_params = resolved_fts.params().with_limit(None);
        let mut plan = base_scanner
            .fts(
                filter_plan,
                resolved_fts,
                unlimited_params,
                MaskDomain::RowAddress,
            )
            .await?;

        // Optimize the FTS sub-plan (inserts required repartition/coalesce edges
        // for compound `MultiMatch`/`Boolean`/`Boost` trees).
        let optimizer = get_physical_optimizer();
        let mut cfg = ConfigOptions::default();
        cfg.execution.target_partitions = self
            .target_parallelism
            .unwrap_or_else(get_num_compute_intensive_cpus);
        for rule in optimizer.rules {
            plan = rule.optimize(plan, &cfg).map_err(Error::from)?;
        }
        if plan.properties().output_partitioning().partition_count() > 1 {
            plan = Arc::new(CoalescePartitionsExec::new(plan));
        }

        let mut stream = execute_plan_with_context(plan, options, context)?;
        let mut heap: BinaryHeap<Reverse<(OrderedFloat, Reverse<u64>)>> =
            BinaryHeap::with_capacity(probe_limit.min(4096));

        while let Some(batch) = stream.try_next().await.map_err(Error::from)? {
            if batch.num_rows() == 0 {
                continue;
            }
            // As above: the plan's identity already is the cursor's key.
            let row_addrs = batch
                .column_by_name(ROW_ADDR)
                .ok_or_else(|| Error::internal("FTS plan batch missing _rowaddr column"))?
                .as_primitive::<UInt64Type>();
            let scores = batch
                .column_by_name(SCORE_COL)
                .ok_or_else(|| Error::internal("FTS plan batch missing _score column"))?
                .as_primitive::<Float32Type>();

            for i in 0..batch.num_rows() {
                let row_addr = row_addrs.value(i);
                let score = normalize_fts_score(scores.value(i));
                if !score.is_finite() {
                    return Err(Error::internal(format!(
                        "FTS plan produced non-finite score {score} for row_addr={row_addr}"
                    )));
                }
                if let Some(after_cursor) = after
                    && !after_cursor.accepts(score, row_addr)
                {
                    continue;
                }
                let key = (OrderedFloat(score), Reverse(row_addr));
                if heap.len() < probe_limit {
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
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU64, NonZeroUsize};
    use std::sync::Arc;

    use arrow_array::{
        Int32Array, LargeBinaryArray, RecordBatch, RecordBatchIterator, StringArray, UInt64Array,
        cast::AsArray,
        types::{Float32Type, Int32Type, UInt64Type},
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::error::DataFusionError;
    use futures::TryStreamExt;
    use lance_core::datatypes::BlobHandling;
    use lance_core::{ROW_ADDR, ROW_ID};
    use lance_index::IndexType;
    use lance_index::scalar::inverted::DocumentGranularity;
    use lance_index::scalar::inverted::query::{
        BooleanQuery, BoostQuery, CombinedFieldsQuery, FtsQuery, MatchQuery, MultiMatchQuery,
        Occur, Operator, PhraseQuery, normalize_fts_score,
    };
    use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams};
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::scanner::{
        ColumnOrdering, HitRelation, MetadataRequest, PaginationError, TotalHits, TrackTotalHits,
        decode_page_token,
    };
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;

    mod memory;

    #[test]
    fn test_query_flags_change_the_query_fingerprint() {
        let encode = |query: FtsQuery| {
            let mut out = Vec::new();
            encode_fts_query_canonical(&query, &mut out);
            out
        };
        let column = Some("text".to_string());
        let query = MatchQuery::new("lazy wal".to_string()).with_column(column.clone());
        let phrase = PhraseQuery::new("lazy wal".to_string()).with_column(column);
        for (query, flagged, tag) in [
            (
                query.clone().into(),
                query.with_last_as_prefix(true).into(),
                b"Match".as_slice(),
            ),
            (
                phrase.clone().into(),
                phrase.with_allow_text_fallback(true).into(),
                b"Phrase".as_slice(),
            ),
        ] {
            let plain = encode(query);
            // Queries without the flag keep the encoding cursors were issued with.
            let mut expected = Vec::new();
            encode_len_bytes(&mut expected, tag);
            assert!(plain.starts_with(&expected));
            assert_ne!(plain, encode(flagged));
        }
    }

    fn init_mock_clock() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
            1_700_000_000,
        ));
    }

    async fn collect_fts_pages(
        dataset: &Arc<Dataset>,
        page_size: usize,
        configure: impl Fn(&mut Scanner),
        max_results: Option<usize>,
        max_page_bytes: Option<usize>,
        total_hits_mode: TrackTotalHits,
    ) -> (Vec<RecordBatch>, Vec<Option<TotalHits>>, usize) {
        let mut token: Option<String> = None;
        let mut all_batches = Vec::new();
        let mut hits_per_page = Vec::new();
        let mut pages = 0usize;
        loop {
            let mut scan = dataset.scan();
            configure(&mut scan);
            let mut req = PageRequest::new(NonZeroUsize::new(page_size).unwrap());
            if let Some(tok) = token.take() {
                req = req.with_page_token(tok);
            }
            if let Some(cap) = max_results {
                req = req.with_max_results(cap);
            }
            if let Some(bytes) = max_page_bytes {
                req = req.with_max_page_bytes(bytes);
            }
            scan.paginate(req);
            let mut res = scan
                .try_into_stream_with_metadata(
                    MetadataRequest::new().track_total_hits(total_hits_mode),
                )
                .await
                .expect("paginated FTS execution succeeds");
            while let Some(batch) = res.try_next().await.expect("page batch") {
                if batch.num_rows() > 0 {
                    all_batches.push(batch);
                }
            }
            let meta = res.metadata().expect("metadata at EOF").clone();
            hits_per_page.push(meta.total_hits);
            pages += 1;
            match meta.next_page_token {
                Some(next) => {
                    assert!(pages < 500, "pagination loop exceeded safety limit");
                    token = Some(next);
                }
                None => break,
            }
        }
        (all_batches, hits_per_page, pages)
    }

    async fn collect_fts_oracle(
        dataset: &Arc<Dataset>,
        configure: impl Fn(&mut Scanner),
    ) -> Vec<(i32, u64, u32)> {
        let mut scan = dataset.scan();
        configure(&mut scan);
        scan.with_row_address();
        let batches: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .expect("oracle stream")
            .try_collect()
            .await
            .expect("oracle collect");
        let mut rows = Vec::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>();
            let addrs = batch
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<UInt64Type>();
            let scores = batch
                .column_by_name(SCORE_COL)
                .unwrap()
                .as_primitive::<Float32Type>();
            for i in 0..batch.num_rows() {
                let norm = normalize_fts_score(scores.value(i));
                rows.push((ids.value(i), addrs.value(i), norm.to_bits()));
            }
        }
        rows.sort_unstable_by(|a, b| {
            f32::from_bits(b.2)
                .total_cmp(&f32::from_bits(a.2))
                .then_with(|| a.1.cmp(&b.1))
        });
        rows
    }

    fn extract_id_addr_score(batches: &[RecordBatch]) -> Vec<(i32, u64, u32)> {
        let mut out = Vec::new();
        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>();
            let addrs = batch
                .column_by_name(ROW_ADDR)
                .unwrap()
                .as_primitive::<UInt64Type>();
            let scores = batch
                .column_by_name(SCORE_COL)
                .unwrap()
                .as_primitive::<Float32Type>();
            for i in 0..batch.num_rows() {
                out.push((
                    ids.value(i),
                    addrs.value(i),
                    normalize_fts_score(scores.value(i)).to_bits(),
                ));
            }
        }
        out
    }

    async fn create_fts_test_dataset(enable_stable_row_ids: bool) -> Arc<Dataset> {
        init_mock_clock();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, false),
            Field::new("title", DataType::Utf8, false),
            Field::new("body", DataType::Utf8, false),
        ]));
        let mut ids = Vec::new();
        let mut cats = Vec::new();
        let mut titles = Vec::new();
        let mut bodies = Vec::new();
        for i in 0..60i32 {
            ids.push(i);
            cats.push(if i % 2 == 0 { "a" } else { "b" });
            let (title, body) = match i % 6 {
                // 10 identical-score tie rows
                0 => ("quick brown fox", "quick brown fox jumps"),
                1 => ("quick brown fox", "quick brown fox jumps"),
                2 => ("quick fox", "lazy dog brown"),
                3 => ("quick silver", "brown quick fox alpha"),
                4 => ("quik brwn", "fuzzy candidate fox"),
                _ => ("unrelated topic", "completely different words"),
            };
            titles.push(title);
            bodies.push(body);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(cats)),
                Arc::new(StringArray::from(titles)),
                Arc::new(StringArray::from(bodies)),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://fts_pagination_test",
            Some(WriteParams {
                max_rows_per_file: 20,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Delete a few rows so deletion vectors are active across fragments.
        ds.delete("id IN (0, 21, 42)").await.unwrap();
        let params = InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .remove_stop_words(false);
        ds.create_index(&["body"], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();
        ds.create_index(&["title"], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();
        Arc::new(ds)
    }

    #[rstest]
    #[case(false)]
    #[case(true)]
    #[tokio::test]
    async fn test_fts_pagination_indexed_match_phrase_fuzzy_and_max_results(
        #[case] stable_row_ids: bool,
    ) {
        let dataset = create_fts_test_dataset(stable_row_ids).await;

        let queries: Vec<FullTextSearchQuery> = vec![
            // Exact Match OR (Path 3A, heavy tie plateau)
            FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick fox".to_owned())
                    .with_column(Some("body".to_owned()))
                    .with_operator(Operator::Or),
            )),
            // Exact Match AND (Path 3A, BulkConjunction)
            FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick brown".to_owned())
                    .with_column(Some("body".to_owned()))
                    .with_operator(Operator::And),
            )),
            // Fuzzy Match OR (Path 3A)
            FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick".to_owned())
                    .with_column(Some("title".to_owned()))
                    .with_fuzziness(Some(1))
                    .with_operator(Operator::Or),
            )),
            // Fuzzy Match AND (Path 3A grouped_expansions exact fallback)
            FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick brown".to_owned())
                    .with_column(Some("title".to_owned()))
                    .with_fuzziness(Some(1))
                    .with_operator(Operator::And),
            )),
            // Match with boost != 1.0 (Path 3B)
            FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick fox".to_owned())
                    .with_column(Some("body".to_owned()))
                    .with_boost(2.5),
            )),
            // Phrase slop = 0 (Path 3A)
            FullTextSearchQuery::new_query(FtsQuery::Phrase(
                PhraseQuery::new("quick brown".to_owned())
                    .with_column(Some("body".to_owned()))
                    .with_slop(0),
            )),
            // Phrase slop = 1 (Path 3A)
            FullTextSearchQuery::new_query(FtsQuery::Phrase(
                PhraseQuery::new("quick fox".to_owned())
                    .with_column(Some("body".to_owned()))
                    .with_slop(1),
            )),
        ];

        for q in &queries {
            let oracle = collect_fts_oracle(&dataset, |s| {
                s.full_text_search(q.clone()).unwrap();
            })
            .await;
            assert!(!oracle.is_empty(), "oracle should be non-empty for {q:?}");

            for page_size in [3usize, 7] {
                let (batches, _, _) = collect_fts_pages(
                    &dataset,
                    page_size,
                    |s| {
                        s.full_text_search(q.clone()).unwrap().with_row_address();
                    },
                    None,
                    None,
                    TrackTotalHits::Off,
                )
                .await;
                let got = extract_id_addr_score(&batches);
                assert_eq!(
                    got, oracle,
                    "mismatch for query={q:?} page_size={page_size}"
                );
            }
        }

        // max_results cap stops cleanly with next_page_token = None.
        let q = &queries[0];
        let oracle = collect_fts_oracle(&dataset, |s| {
            s.full_text_search(q.clone()).unwrap();
        })
        .await;
        let (capped, _, _) = collect_fts_pages(
            &dataset,
            4,
            |s| {
                s.full_text_search(q.clone()).unwrap().with_row_address();
            },
            Some(10),
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&capped), oracle[..10].to_vec());

        // max_results(0) returns 0 rows, valid schema with `_score`, and no token.
        let mut scan = dataset.scan();
        scan.full_text_search(q.clone())
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(5).unwrap()).with_max_results(0));
        let mut res = scan
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        assert!(res.schema().field_with_name(SCORE_COL).is_ok());
        assert!(res.try_next().await.unwrap().is_none());
        let meta = res.metadata().unwrap();
        assert!(meta.next_page_token.is_none());
    }

    #[tokio::test]
    async fn test_fts_pagination_flat_mixed_and_fast_search() {
        init_mock_clock();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let make_batch = |start: i32, count: i32| {
            let ids: Vec<i32> = (start..start + count).collect();
            let texts: Vec<&str> = ids
                .iter()
                .map(|i| match i % 3 {
                    0 => "quick brown fox",
                    1 => "quick fox",
                    _ => "lazy dog",
                })
                .collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(texts)),
                ],
            )
            .unwrap()
        };

        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0, 18))], schema.clone()),
            "memory://fts_pagination_flat_mixed",
            Some(WriteParams {
                max_rows_per_file: 9,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick fox".to_owned()).with_column(Some("text".to_owned())),
        ));

        // 1. Flat unindexed FTS pagination (Path 3B).
        let ds_arc = Arc::new(ds.clone());
        let flat_oracle = collect_fts_oracle(&ds_arc, |s| {
            s.full_text_search(q.clone()).unwrap();
        })
        .await;
        let (flat_batches, _, _) = collect_fts_pages(
            &ds_arc,
            3,
            |s| {
                s.full_text_search(q.clone()).unwrap().with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&flat_batches), flat_oracle);

        // 2. Index first 18 rows, append 12 unindexed rows -> mixed (fast_search=false) vs indexed-only (fast_search=true).
        let params = InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .remove_stop_words(false);
        ds.create_index(&["text"], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(18, 12))], schema),
            "memory://fts_pagination_flat_mixed",
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let ds_arc = Arc::new(ds);

        let mixed_oracle = collect_fts_oracle(&ds_arc, |s| {
            s.full_text_search(q.clone()).unwrap();
        })
        .await;
        let (mixed_batches, _, _) = collect_fts_pages(
            &ds_arc,
            4,
            |s| {
                s.full_text_search(q.clone()).unwrap().with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&mixed_batches), mixed_oracle);

        let fast_oracle = collect_fts_oracle(&ds_arc, |s| {
            s.full_text_search(q.clone()).unwrap().fast_search();
        })
        .await;
        assert!(fast_oracle.len() < mixed_oracle.len());
        let (fast_batches, _, _) = collect_fts_pages(
            &ds_arc,
            4,
            |s| {
                s.full_text_search(q.clone())
                    .unwrap()
                    .fast_search()
                    .with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&fast_batches), fast_oracle);

        // fast_search + TrackTotalHits::Exact fails with UnsupportedMetadata.
        let mut scan = ds_arc.scan();
        scan.full_text_search(q.clone())
            .unwrap()
            .fast_search()
            .paginate(PageRequest::new(NonZeroUsize::new(4).unwrap()));
        assert!(matches!(
            scan.try_into_stream_with_metadata(
                MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
            )
            .await,
            Err(MetadataExecutionError::UnsupportedMetadata(_))
        ));
    }

    #[tokio::test]
    async fn test_fts_pagination_compound_and_negative_scores() {
        let dataset = create_fts_test_dataset(true).await;

        let multi_match = FullTextSearchQuery::new_query(FtsQuery::MultiMatch(
            MultiMatchQuery::try_new(
                "quick fox".to_owned(),
                vec!["title".to_owned(), "body".to_owned()],
            )
            .unwrap()
            .try_with_boosts(vec![2.0, 1.0])
            .unwrap(),
        ));

        let boolean = FullTextSearchQuery::new_query(FtsQuery::Boolean(BooleanQuery::new([
            (
                lance_index::scalar::inverted::query::Occur::Must,
                FtsQuery::Match(
                    MatchQuery::new("quick".to_owned()).with_column(Some("body".to_owned())),
                ),
            ),
            (
                lance_index::scalar::inverted::query::Occur::Should,
                FtsQuery::Match(
                    MatchQuery::new("fox".to_owned()).with_column(Some("title".to_owned())),
                ),
            ),
            (
                lance_index::scalar::inverted::query::Occur::MustNot,
                FtsQuery::Match(
                    MatchQuery::new("alpha".to_owned()).with_column(Some("body".to_owned())),
                ),
            ),
        ])));

        // Large negative_boost produces strictly negative scores alongside positive scores.
        let boost_neg = FullTextSearchQuery::new_query(FtsQuery::Boost(BoostQuery::new(
            FtsQuery::Match(
                MatchQuery::new("quick".to_owned()).with_column(Some("body".to_owned())),
            ),
            FtsQuery::Match(
                MatchQuery::new("brown".to_owned()).with_column(Some("body".to_owned())),
            ),
            Some(5.0),
        )));

        let combined = FullTextSearchQuery::new_query(FtsQuery::CombinedFields(
            CombinedFieldsQuery::try_new(
                "quick fox".to_owned(),
                vec!["title".to_owned(), "body".to_owned()],
            )
            .unwrap()
            .try_with_boosts(vec![2.0, 1.0])
            .unwrap()
            .try_with_boost(1.5)
            .unwrap(),
        ));

        for (label, q) in [
            ("multi_match", multi_match),
            ("boolean", boolean),
            ("boost_neg", boost_neg),
            ("combined_fields", combined),
        ] {
            let oracle = collect_fts_oracle(&dataset, |s| {
                s.full_text_search(q.clone()).unwrap();
            })
            .await;
            assert!(!oracle.is_empty(), "{label} oracle must not be empty");
            if label == "boost_neg" {
                assert!(
                    oracle
                        .iter()
                        .any(|(_, _, bits)| f32::from_bits(*bits) < 0.0),
                    "boost_neg test must exercise negative scores"
                );
            }
            let (batches, _, _) = collect_fts_pages(
                &dataset,
                3,
                |s| {
                    s.full_text_search(q.clone()).unwrap().with_row_address();
                },
                None,
                None,
                TrackTotalHits::Off,
            )
            .await;
            assert_eq!(
                extract_id_addr_score(&batches),
                oracle,
                "failed for {label}"
            );
        }
    }

    #[tokio::test]
    async fn test_fts_pagination_prefilter_total_hits_projections_and_blobs() {
        let dataset = create_fts_test_dataset(false).await;
        let q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick".to_owned()).with_column(Some("body".to_owned())),
        ));

        // Prefiltered FTS + TrackTotalHits::Exact and UpTo(5).
        let oracle = collect_fts_oracle(&dataset, |s| {
            s.full_text_search(q.clone())
                .unwrap()
                .filter("cat = 'a'")
                .unwrap()
                .prefilter(true);
        })
        .await;
        let expected_total = oracle.len() as u64;
        assert!(expected_total > 5);

        let (batches, hits_exact, pages) = collect_fts_pages(
            &dataset,
            4,
            |s| {
                s.full_text_search(q.clone())
                    .unwrap()
                    .filter("cat = 'a'")
                    .unwrap()
                    .prefilter(true)
                    .with_row_address();
            },
            None,
            None,
            TrackTotalHits::Exact,
        )
        .await;
        assert_eq!(extract_id_addr_score(&batches), oracle);
        assert!(pages >= 2);
        for h in hits_exact {
            assert_eq!(
                h,
                Some(TotalHits {
                    value: expected_total,
                    relation: HitRelation::Exact,
                })
            );
        }

        let (_, hits_upto, _) = collect_fts_pages(
            &dataset,
            4,
            |s| {
                s.full_text_search(q.clone())
                    .unwrap()
                    .filter("cat = 'a'")
                    .unwrap()
                    .prefilter(true)
                    .with_row_address();
            },
            Some(4),
            None,
            TrackTotalHits::UpTo(NonZeroU64::new(5).unwrap()),
        )
        .await;
        assert_eq!(
            hits_upto[0],
            Some(TotalHits {
                value: 5,
                relation: HitRelation::GreaterThanOrEqual,
            })
        );

        // Projection modes: disable_scoring_autoprojection, `_score`-only, and custom `_score` expr.
        let mut scan_no_score = dataset.scan();
        scan_no_score
            .full_text_search(q.clone())
            .unwrap()
            .project(&["id"])
            .unwrap()
            .disable_scoring_autoprojection()
            .paginate(PageRequest::new(NonZeroUsize::new(5).unwrap()));
        let res = scan_no_score
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        assert!(res.schema().field_with_name(SCORE_COL).is_err());
        assert_eq!(res.schema().fields().len(), 1);
        let _ = res.finish().await.unwrap();

        let mut scan_score_only = dataset.scan();
        scan_score_only
            .full_text_search(q.clone())
            .unwrap()
            .project(&[SCORE_COL])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(5).unwrap()));
        let mut res = scan_score_only
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        assert_eq!(res.schema().fields().len(), 1);
        assert_eq!(res.schema().field(0).name(), SCORE_COL);
        let first_batch = res.try_next().await.unwrap().unwrap();
        assert_eq!(first_batch.num_rows(), 5);

        let (expr_batches, _, _) = collect_fts_pages(
            &dataset,
            5,
            |s| {
                s.full_text_search(q.clone())
                    .unwrap()
                    .project_with_transform(&[("id", "id"), ("s2", "_score * 2.0")])
                    .unwrap();
            },
            Some(8),
            Some(64),
            TrackTotalHits::Off,
        )
        .await;
        let expr_rows: usize = expr_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(expr_rows, 8);

        // Blob + max_page_bytes soft truncation.
        let mut blob_meta = std::collections::HashMap::new();
        blob_meta.insert("lance-encoding:blob".to_owned(), "true".to_owned());
        let blob_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("payload", DataType::LargeBinary, true).with_metadata(blob_meta),
        ]));
        let blob_batch = RecordBatch::try_new(
            blob_schema.clone(),
            vec![
                Arc::new(Int32Array::from((0..10i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(vec!["quick brown fox"; 10])),
                Arc::new(LargeBinaryArray::from_iter_values(
                    (0..10).map(|i| vec![i as u8; 512]),
                )),
            ],
        )
        .unwrap();
        let mut blob_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(blob_batch)], blob_schema),
            "memory://fts_pagination_blob",
            None,
        )
        .await
        .unwrap();
        blob_ds
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let blob_ds = Arc::new(blob_ds);
        let blob_q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick".to_owned()).with_column(Some("text".to_owned())),
        ));
        let (blob_pages, _, num_pages) = collect_fts_pages(
            &blob_ds,
            10,
            |s| {
                s.full_text_search(blob_q.clone())
                    .unwrap()
                    .blob_handling(BlobHandling::AllBinary);
            },
            None,
            Some(1200), // fits ~2 rows per page
            TrackTotalHits::Off,
        )
        .await;
        assert!(
            num_pages >= 4,
            "expected byte-budget truncation into multiple pages"
        );
        let total_blob_rows: usize = blob_pages.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_blob_rows, 10);
    }

    #[tokio::test]
    async fn test_fts_pagination_query_mismatch_and_fail_closed_guards() {
        let dataset = create_fts_test_dataset(false).await;
        let q1 = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick".to_owned()).with_column(Some("body".to_owned())),
        ));

        // Obtain a real page token from page 1.
        let mut s1 = dataset.scan();
        s1.full_text_search(q1.clone())
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        let tok1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap()
            .finish()
            .await
            .unwrap()
            .next_page_token
            .expect("page 1 token");

        // Changing query terms -> QueryMismatch.
        let mut s_diff_terms = dataset.scan();
        s_diff_terms
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("brown".to_owned()).with_column(Some("body".to_owned())),
            )))
            .unwrap()
            .paginate(
                PageRequest::new(NonZeroUsize::new(3).unwrap()).with_page_token(tok1.clone()),
            );
        assert!(matches!(
            s_diff_terms
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // Changing operator -> QueryMismatch.
        let mut s_diff_op = dataset.scan();
        s_diff_op
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick".to_owned())
                    .with_column(Some("body".to_owned()))
                    .with_operator(Operator::And),
            )))
            .unwrap()
            .paginate(
                PageRequest::new(NonZeroUsize::new(3).unwrap()).with_page_token(tok1.clone()),
            );
        assert!(matches!(
            s_diff_op
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // Reusing FTS token on plain ScanKeyset -> QueryMismatch.
        let mut s_scan = dataset.scan();
        s_scan.paginate(
            PageRequest::new(NonZeroUsize::new(3).unwrap()).with_page_token(tok1.clone()),
        );
        assert!(matches!(
            s_scan
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // Invalid FTS score_bits (NaN, +inf, -inf, -0.0) fail decode with InvalidPageToken.
        let snap = dataset.snapshot_identity().unwrap();
        let fp = "a".repeat(64);
        for bad_bits in [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            (-0.0_f32).to_bits(),
        ] {
            let bad_tok = PageTokenV1::new(
                dataset.manifest().version,
                &snap,
                fp.clone(),
                1,
                CursorState::FtsSearchAfter {
                    score_bits: bad_bits,
                    row_addr: 0,
                },
            );
            let encoded = encode_page_token(&bad_tok).unwrap();
            assert!(
                matches!(
                    decode_page_token(&encoded),
                    Err(PaginationError::InvalidPageToken { .. })
                ),
                "expected InvalidPageToken for score_bits=0x{bad_bits:08x}"
            );
        }

        // Fail-closed guard: FullTextSearchQuery::limit is Unsupported with paginate().
        let mut q_lim = q1.clone();
        q_lim.limit = Some(5);
        let mut s_lim = dataset.scan();
        s_lim
            .full_text_search(q_lim)
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        assert!(matches!(
            s_lim
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // Fail-closed guard: wand_factor != 1.0 is Unsupported.
        let mut q_wand = q1.clone();
        q_wand.wand_factor = Some(1.5);
        let mut s_wand = dataset.scan();
        s_wand
            .full_text_search(q_wand)
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        assert!(matches!(
            s_wand
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // Fail-closed guard: postfilter (filter without prefilter(true)) is Unsupported.
        let mut s_post = dataset.scan();
        s_post
            .full_text_search(q1.clone())
            .unwrap()
            .filter("cat = 'a'")
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        assert!(matches!(
            s_post
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // Fail-closed guard: filter referencing `_score` is Unsupported.
        let mut s_score_filter = dataset.scan();
        s_score_filter
            .full_text_search(q1.clone())
            .unwrap()
            .filter("_score > 0.1")
            .unwrap()
            .prefilter(true)
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        assert!(matches!(
            s_score_filter
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // Fail-closed guard: FTS + order_by is Unsupported.
        let mut s_ord = dataset.scan();
        s_ord
            .full_text_search(q1.clone())
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("id".to_owned())]))
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        assert!(matches!(
            s_ord
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));

        // Fail-closed guard: ListElement granularity on a real List<Utf8> column is Unsupported.
        let list_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
        ]));
        let mut list_builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        list_builder.values().append_value("quick");
        list_builder.append(true);
        let list_batch = RecordBatch::try_new(
            list_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0])),
                Arc::new(list_builder.finish()),
            ],
        )
        .unwrap();
        let list_ds = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(list_batch)], list_schema),
                "memory://fts_pagination_list_element",
                None,
            )
            .await
            .unwrap(),
        );
        let mut s_list = list_ds.scan();
        s_list
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick".to_owned())
                    .with_column(Some("tags".to_owned()))
                    .with_document_granularity(DocumentGranularity::ListElement),
            )))
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        assert!(matches!(
            s_list
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::Unsupported { .. }
            ))
        ));
    }

    #[tokio::test]
    async fn test_fts_pagination_legacy_rowid_segment_on_stable_row_ids() {
        init_mock_clock();
        use crate::dataset::rowids::live_row_addr_to_row_id_lookup;
        use crate::index::scalar::inverted::load_segments;
        use crate::utils::test::as_legacy_row_id_fts_segment;
        use lance_core::cache::LanceCache;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::scalar::IndexStore;
        use lance_index::scalar::inverted::METADATA_FILE;
        use lance_index::scalar::inverted::builder::doc_file_path;
        use lance_index::scalar::lance_format::LanceIndexStore;

        let tmp = TempStrDir::default();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from((0..30i32).collect::<Vec<_>>())),
                Arc::new(StringArray::from(
                    (0..30)
                        .map(|i| match i % 3 {
                            0 => "quick brown fox",
                            1 => "quick fox",
                            _ => "other words",
                        })
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            tmp.as_str(),
            Some(WriteParams {
                max_rows_per_file: 15,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".to_owned()),
                &InvertedIndexParams::default()
                    .with_position(true)
                    .stem(false)
                    .remove_stop_words(false),
                false,
            )
            .await
            .unwrap();

        let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
            .await
            .unwrap()
            .unwrap();
        let addr_to_rowid = live_row_addr_to_row_id_lookup(
            &dataset,
            dataset.fragments().iter().map(|f| f.id as u32),
        )
        .await
        .unwrap();
        let mut legacy_segs = Vec::with_capacity(segments.len());
        for seg in segments {
            let store = LanceIndexStore::new(
                dataset.table_state.storage.clone(),
                dataset.indices_dir().join(seg.uuid.to_string()),
                Arc::new(LanceCache::no_cache()),
            );
            let meta_reader = store.open_index_file(METADATA_FILE).await.unwrap();
            let parts: Vec<u64> =
                serde_json::from_str(meta_reader.schema().metadata.get("partitions").unwrap())
                    .unwrap();
            for part in parts {
                let path = doc_file_path(part);
                let reader = store.open_index_file(&path).await.unwrap();
                let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
                let mut fields = Vec::with_capacity(batch.num_columns());
                let mut cols: Vec<arrow_array::ArrayRef> = Vec::with_capacity(batch.num_columns());
                for (idx, field) in batch.schema().fields().iter().enumerate() {
                    if field.name() == ROW_ADDR {
                        let addrs = batch.column(idx).as_primitive::<UInt64Type>();
                        let rids: UInt64Array = addrs
                            .values()
                            .iter()
                            .map(|&addr| addr_to_rowid(addr).expect("live row addr"))
                            .collect();
                        fields.push(Arc::new(Field::new(
                            ROW_ID,
                            DataType::UInt64,
                            field.is_nullable(),
                        )));
                        cols.push(Arc::new(rids));
                    } else {
                        fields.push(field.clone());
                        cols.push(batch.column(idx).clone());
                    }
                }
                let new_schema = Arc::new(Schema::new(fields));
                let rewritten = RecordBatch::try_new(new_schema.clone(), cols).unwrap();
                let mut writer = store.new_index_file(&path, new_schema).await.unwrap();
                writer.write_record_batch(rewritten).await.unwrap();
                writer
                    .finish_with_metadata(reader.schema().metadata.clone())
                    .await
                    .unwrap();
            }
            legacy_segs.push(as_legacy_row_id_fts_segment(&dataset, seg).await.unwrap());
        }
        dataset.drop_index("text_idx").await.unwrap();
        dataset
            .commit_existing_index_segments("text_idx", "text", legacy_segs)
            .await
            .unwrap();

        let ds = Arc::new(Dataset::open(tmp.as_str()).await.unwrap());
        assert!(ds.manifest.uses_stable_row_ids());
        let committed = load_segments(&ds, "text", DocumentGranularity::Row)
            .await
            .unwrap()
            .unwrap();
        assert!(committed.iter().all(|s| !s.results_are_row_addrs()));

        let q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick fox".to_owned()).with_column(Some("text".to_owned())),
        ));
        let oracle = collect_fts_oracle(&ds, |s| {
            s.full_text_search(q.clone()).unwrap();
        })
        .await;
        assert!(!oracle.is_empty());

        let (batches, _, _) = collect_fts_pages(
            &ds,
            3,
            |s| {
                s.full_text_search(q.clone()).unwrap().with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&batches), oracle);
    }

    #[tokio::test]
    async fn test_fts_pagination_phrase_without_positions() {
        init_mock_clock();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
                Arc::new(StringArray::from(vec![
                    "quick brown fox",
                    "quick fox",
                    "brown fox",
                    "quick brown",
                    "quick brown dog",
                    "quick brown cat",
                ])),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://fts_pagination_no_pos",
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().with_position(false),
            false,
        )
        .await
        .unwrap();
        let ds = Arc::new(ds);
        let phrase =
            PhraseQuery::new("quick brown".to_owned()).with_column(Some("text".to_owned()));
        let fallback = phrase.clone().with_allow_text_fallback(true);
        for (query, suggests_fallback) in [
            (FtsQuery::from(phrase), true),
            (
                BooleanQuery::new([(Occur::Must, fallback.clone().into())]).into(),
                false,
            ),
        ] {
            let mut scan = ds.scan();
            scan.full_text_search(FullTextSearchQuery::new_query(query))
                .unwrap()
                .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()));
            let Err(MetadataExecutionError::Execution(error)) = scan
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
            else {
                panic!("expected an execution error");
            };
            let error = error.to_string();
            assert!(error.contains("position is not found"), "{error}");
            assert_eq!(
                error.contains("allow_text_fallback"),
                suggests_fallback,
                "{error}"
            );
        }

        // The pages keep the unpaginated order across the tie of the three-word rows.
        let query = FullTextSearchQuery::new_query(fallback.into());
        let oracle = collect_fts_oracle(&ds, |s| {
            s.full_text_search(query.clone()).unwrap();
        })
        .await;
        let ids = oracle.iter().map(|(id, _, _)| *id).collect::<Vec<_>>();
        assert_eq!(ids, vec![3, 0, 4, 5]);
        let (batches, _, _) = collect_fts_pages(
            &ds,
            2,
            |s| {
                s.full_text_search(query.clone())
                    .unwrap()
                    .with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&batches), oracle);
    }

    #[tokio::test]
    async fn test_boolean_should_score_is_independent_of_child_delivery_order() {
        // Gate 2 R1 Finding 2: 3 `should` clauses with scores 0.1, 0.2, 0.4
        // sum to 0x3f333333 vs 0x3f333334 depending on addition order.
        // Reversing child delivery order must produce bit-identical `_score`.
        use crate::io::exec::fts::{BoolSlot, BooleanQueryExec, build_boolean_query_children};
        use arrow_array::Float32Array;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use datafusion::physical_plan::{
            DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
        };
        use datafusion_physical_expr::{EquivalenceProperties, Partitioning};
        use lance_index::scalar::inverted::FTS_SCHEMA;
        use lance_index::scalar::inverted::query::FtsSearchParams;

        #[derive(Debug)]
        struct DelayedScoreExec {
            score: f32,
            delay_ms: u64,
            props: Arc<PlanProperties>,
        }
        impl DelayedScoreExec {
            fn arc(score: f32, delay_ms: u64) -> Arc<dyn ExecutionPlan> {
                let props = Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(FTS_SCHEMA.clone()),
                    Partitioning::UnknownPartitioning(1),
                    datafusion::physical_plan::execution_plan::EmissionType::Final,
                    datafusion::physical_plan::execution_plan::Boundedness::Bounded,
                ));
                Arc::new(Self {
                    score,
                    delay_ms,
                    props,
                })
            }
        }
        impl DisplayAs for DelayedScoreExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut std::fmt::Formatter,
            ) -> std::fmt::Result {
                write!(f, "DelayedScoreExec({})", self.score)
            }
        }
        impl ExecutionPlan for DelayedScoreExec {
            fn name(&self) -> &str {
                "DelayedScoreExec"
            }
            fn properties(&self) -> &Arc<PlanProperties> {
                &self.props
            }
            fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
                vec![]
            }
            fn apply_expressions(
                &self,
                _f: &mut dyn FnMut(
                    &Arc<dyn datafusion_physical_expr::PhysicalExpr>,
                ) -> datafusion::error::Result<
                    datafusion::common::tree_node::TreeNodeRecursion,
                >,
            ) -> datafusion::error::Result<datafusion::common::tree_node::TreeNodeRecursion>
            {
                Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
            }
            fn with_new_children(
                self: Arc<Self>,
                _children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
                Ok(self)
            }
            fn execute(
                &self,
                _partition: usize,
                _context: Arc<TaskContext>,
            ) -> datafusion::error::Result<SendableRecordBatchStream> {
                let score = self.score;
                let delay_ms = self.delay_ms;
                let st = futures::stream::once(async move {
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                    let batch = RecordBatch::try_new(
                        FTS_SCHEMA.clone(),
                        vec![
                            Arc::new(UInt64Array::from(vec![42u64])),
                            Arc::new(Float32Array::from(vec![score])),
                        ],
                    )?;
                    Ok(batch)
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    FTS_SCHEMA.clone(),
                    st,
                )))
            }
        }

        // Confirm the raw float non-associativity precondition:
        // `(0.1 + 0.2) + 0.4 = 0x3f333334`, whereas `(0.4 + 0.1) + 0.2 = 0x3f333333`.
        let forward_bits = ((0.1_f32 + 0.2_f32) + 0.4_f32).to_bits();
        let reordered_bits = ((0.4_f32 + 0.1_f32) + 0.2_f32).to_bits();
        assert_ne!(forward_bits, reordered_bits);

        let run = |delays: [u64; 3]| async move {
            let children = vec![
                DelayedScoreExec::arc(0.1_f32, delays[0]),
                DelayedScoreExec::arc(0.2_f32, delays[1]),
                DelayedScoreExec::arc(0.4_f32, delays[2]),
            ];
            let should = build_boolean_query_children(BoolSlot::Should, children)
                .unwrap()
                .unwrap();
            let must_not = build_boolean_query_children(BoolSlot::MustNot, vec![])
                .unwrap()
                .unwrap();
            let exec = BooleanQueryExec::new(
                BooleanQuery::new([]),
                FtsSearchParams::new(),
                should,
                None,
                must_not,
            );
            let ctx = Arc::new(TaskContext::default());
            let batches: Vec<RecordBatch> =
                exec.execute(0, ctx).unwrap().try_collect().await.unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_columns(), 2);
            batches[0]
                .column_by_name(SCORE_COL)
                .unwrap()
                .as_primitive::<Float32Type>()
                .value(0)
                .to_bits()
        };

        // Delivery order 0.1 -> 0.2 -> 0.4 vs 0.4 -> 0.1 -> 0.2 must both produce `forward_bits`.
        let bits_forward_arrival = run([0, 10, 20]).await;
        let bits_reordered_arrival = run([15, 45, 0]).await;
        assert_eq!(bits_forward_arrival, forward_bits);
        assert_eq!(bits_reordered_arrival, forward_bits);

        // Gate 2 R2 Finding 4: verify multi-child `BoolSlot::Should` preserves the
        // ordinary `RepartitionExec -> UnionExec -> direct children` plan shape
        // (no `ProjectionExec` wrapper, exact `FTS_SCHEMA`) so downstream compound
        // FTS optimizers (`RemoteCompoundFtsExec::supports_fallback_compound`) keep
        // accepting two-column multi-`should` plans.
        let plan_should = build_boolean_query_children(
            BoolSlot::Should,
            vec![
                DelayedScoreExec::arc(0.1_f32, 0),
                DelayedScoreExec::arc(0.2_f32, 0),
            ],
        )
        .unwrap()
        .unwrap();
        assert_eq!(plan_should.schema(), FTS_SCHEMA.clone());
        let repart = plan_should
            .downcast_ref::<datafusion::physical_plan::repartition::RepartitionExec>()
            .expect("multi-should must keep top-level RepartitionExec");
        let union = repart.children()[0]
            .downcast_ref::<datafusion::physical_plan::union::UnionExec>()
            .expect("RepartitionExec must directly wrap UnionExec");
        assert_eq!(union.children().len(), 2);
        for child in union.children() {
            assert!(
                !child.is::<datafusion::physical_plan::projection::ProjectionExec>(),
                "multi-should must not inject ProjectionExec around clause children"
            );
            assert_eq!(child.schema(), FTS_SCHEMA.clone());
        }

        // Gate 2 R3 Finding 2: public `BooleanQueryExec::new` with a `should`
        // child wrapped in `CoalescePartitionsExec(UnionExec(A, B)).with_fetch(Some(1))`
        // must preserve the child's fetch limit (1 row, not 2).
        #[derive(Debug)]
        struct SingleRowScoreExec {
            row_id: u64,
            score: f32,
            props: Arc<PlanProperties>,
        }
        impl SingleRowScoreExec {
            fn arc(row_id: u64, score: f32) -> Arc<dyn ExecutionPlan> {
                let props = Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(FTS_SCHEMA.clone()),
                    Partitioning::UnknownPartitioning(1),
                    datafusion::physical_plan::execution_plan::EmissionType::Final,
                    datafusion::physical_plan::execution_plan::Boundedness::Bounded,
                ));
                Arc::new(Self {
                    row_id,
                    score,
                    props,
                })
            }
        }
        impl DisplayAs for SingleRowScoreExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut std::fmt::Formatter,
            ) -> std::fmt::Result {
                write!(f, "SingleRowScoreExec({}, {})", self.row_id, self.score)
            }
        }
        impl ExecutionPlan for SingleRowScoreExec {
            fn name(&self) -> &str {
                "SingleRowScoreExec"
            }
            fn properties(&self) -> &Arc<PlanProperties> {
                &self.props
            }
            fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
                vec![]
            }
            fn apply_expressions(
                &self,
                _f: &mut dyn FnMut(
                    &Arc<dyn datafusion_physical_expr::PhysicalExpr>,
                ) -> datafusion::error::Result<
                    datafusion::common::tree_node::TreeNodeRecursion,
                >,
            ) -> datafusion::error::Result<datafusion::common::tree_node::TreeNodeRecursion>
            {
                Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
            }
            fn with_new_children(
                self: Arc<Self>,
                _children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
                Ok(self)
            }
            fn execute(
                &self,
                _partition: usize,
                _context: Arc<TaskContext>,
            ) -> datafusion::error::Result<SendableRecordBatchStream> {
                let batch = RecordBatch::try_new(
                    FTS_SCHEMA.clone(),
                    vec![
                        Arc::new(UInt64Array::from(vec![self.row_id])),
                        Arc::new(Float32Array::from(vec![self.score])),
                    ],
                )?;
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    FTS_SCHEMA.clone(),
                    futures::stream::once(async move { Ok(batch) }),
                )))
            }
        }

        let fetched_union = datafusion::physical_plan::union::UnionExec::try_new(vec![
            SingleRowScoreExec::arc(10, 1.0),
            SingleRowScoreExec::arc(20, 0.5),
        ])
        .unwrap();
        let fetched_should: Arc<dyn ExecutionPlan> = Arc::new(
            datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec::new(
                fetched_union,
            )
            .with_fetch(Some(1)),
        );
        let empty_must_not = build_boolean_query_children(BoolSlot::MustNot, vec![])
            .unwrap()
            .unwrap();
        let fetched_exec = BooleanQueryExec::new(
            BooleanQuery::new([]),
            FtsSearchParams::new(),
            fetched_should,
            None,
            empty_must_not,
        );
        let fetched_batches: Vec<RecordBatch> = fetched_exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let fetched_rows: usize = fetched_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(
            fetched_rows, 1,
            "BooleanQueryExec must honor fetch limit on CoalescePartitionsExec should child"
        );
    }

    #[tokio::test]
    async fn test_fts_pagination_fast_search_scalar_index_selection_query_mismatch() {
        // Gate 2 R1 Finding 3: under `fast_search`, changing scalar-index selection
        // (disabling scalar index or ignoring a partial scalar index) changes which
        // fragments are eligible and must be rejected with `QueryMismatch`.
        use lance_index::scalar::ScalarIndexParams;

        init_mock_clock();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("cat", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let make_batch = |start: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from((start..start + 10).collect::<Vec<_>>())),
                    Arc::new(StringArray::from(vec!["a"; 10])),
                    Arc::new(StringArray::from(vec!["quick brown fox"; 10])),
                ],
            )
            .unwrap()
        };
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0))], schema.clone()),
            "memory://fts_fast_search_scalar_fp",
            None,
        )
        .await
        .unwrap();
        // Partial scalar BTree index covering only fragment 0.
        ds.create_index(
            &["cat"],
            IndexType::BTree,
            Some("cat_btree".to_owned()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        // Append fragment 1 (not covered by cat_btree), then build full FTS index.
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(10))], schema),
            "memory://fts_fast_search_scalar_fp",
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let ds = Arc::new(ds);
        let q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick".to_owned()).with_column(Some("text".to_owned())),
        ));

        // Page 1 with fast_search + scalar index enabled.
        let mut s1 = ds.scan();
        s1.full_text_search(q.clone())
            .unwrap()
            .filter("cat = 'a'")
            .unwrap()
            .prefilter(true)
            .fast_search()
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()));
        let tok1 = s1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap()
            .finish()
            .await
            .unwrap()
            .next_page_token
            .expect("page 1 token");

        // Page 2 disables scalar index -> QueryMismatch.
        let mut s_no_idx = ds.scan();
        s_no_idx
            .full_text_search(q.clone())
            .unwrap()
            .filter("cat = 'a'")
            .unwrap()
            .prefilter(true)
            .fast_search()
            .use_scalar_index(false)
            .paginate(
                PageRequest::new(NonZeroUsize::new(3).unwrap()).with_page_token(tok1.clone()),
            );
        assert!(matches!(
            s_no_idx
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));

        // Page 2 ignores `cat_btree` -> QueryMismatch.
        let mut s_ignored = ds.scan();
        s_ignored
            .full_text_search(q)
            .unwrap()
            .filter("cat = 'a'")
            .unwrap()
            .prefilter(true)
            .fast_search()
            .with_ignored_scalar_indices(["cat_btree"])
            .paginate(PageRequest::new(NonZeroUsize::new(3).unwrap()).with_page_token(tok1));
        assert!(matches!(
            s_ignored
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await,
            Err(MetadataExecutionError::Pagination(
                PaginationError::QueryMismatch { .. }
            ))
        ));
    }

    #[tokio::test]
    async fn test_fts_pagination_score_alias_autoprojection_blob_budget_no_premature_read() {
        // Gate 2 R1 Finding 7: projecting `payload` and `_score AS s` with scoring
        // autoprojection enabled emits BOTH `s` and `_score` (8 bytes total).
        // When `max_page_bytes` sits at `row0_bytes` (so row 0 + row 1 exceeds budget
        // only when both score columns are counted), Phase B must NOT touch row 1's
        // deleted external blob file on Page 1.
        use crate::blob::{BlobArrayBuilder, blob_field};
        use lance_file::version::LanceFileVersion;

        init_mock_clock();
        let dir = tempfile::tempdir().unwrap();
        let ext_dir = dir.path().join("ext_blobs");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let row0_ext = ext_dir.join("row0.bin");
        let row1_ext = ext_dir.join("row1.bin");
        std::fs::write(&row0_ext, [b'A'; 100]).unwrap();
        std::fs::write(&row1_ext, [b'B'; 10]).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            blob_field("payload", true),
        ]));
        let mut blobs = BlobArrayBuilder::new(2);
        blobs
            .push_uri(format!("file://{}", row0_ext.display()))
            .unwrap();
        blobs
            .push_uri(format!("file://{}", row1_ext.display()))
            .unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    "quick brown fox",
                    "quick brown fox",
                ])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let ds_uri = dir
            .path()
            .join("blob_alias_ds")
            .to_string_lossy()
            .to_string();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &ds_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let ds = Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&ds).await);

        // Delete row 1's external blob backing file so any premature read of row 1 fails!
        std::fs::remove_file(&row1_ext).unwrap();

        // Row 0 actual output bytes: payload (100 + 8 offset) + s (4) + _score (4) = 116.
        // Row 1 known bytes (external with size=0): payload (8 offset) + s (4) + _score (4) = 16.
        // Set budget = 116 + 12 = 128:
        //   - If only 1 score were counted for row 1 (8 + 4 = 12): 116 + 12 <= 128 -> would read row 1 and FAIL!
        //   - Counting both `s` and auto-projected `_score` (8 + 8 = 16): 116 + 16 = 132 > 128 -> stops BEFORE row 1!
        let q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("quick".to_owned()).with_column(Some("text".to_owned())),
        ));
        let mut scan = ds.scan();
        scan.full_text_search(q)
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .project_with_transform(&[("payload", "payload"), ("s", "_score")])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(128));
        let res = scan
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = res.try_collect().await.unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 1);
        assert!(batches[0].schema().field_with_name("s").is_ok());
        assert!(batches[0].schema().field_with_name(SCORE_COL).is_ok());

        // Gate 2 R2 Finding 3: extend the same fixture with `with_row_address()`
        // and `with_fragment_id()`.
        // Row 0 actual bytes: payload (108) + s (4) + _score (4) + _rowaddr (8) + frag_id (8) = 132.
        // Row 1 known bytes:  payload (8)   + s (4) + _score (4) + _rowaddr (8) + frag_id (8) = 32.
        // With budget = 156:
        //   - Undercounting frag_id (24 bytes for row 1): 132 + 24 <= 156 -> opens deleted row 1 and FAILS!
        //   - Counting both _rowaddr and frag_id (32 bytes for row 1): 132 + 32 = 164 > 156 -> stops BEFORE row 1!
        let mut scan_frag = ds.scan();
        scan_frag
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick".to_owned()).with_column(Some("text".to_owned())),
            )))
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .project_with_transform(&[("payload", "payload"), ("s", "_score")])
            .unwrap()
            .with_row_address();
        let frag_col = scan_frag.with_fragment_id().unwrap();
        scan_frag
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(156));
        let res_frag = scan_frag
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let batches_frag: Vec<RecordBatch> = res_frag.try_collect().await.unwrap();
        let total_rows_frag: usize = batches_frag.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows_frag, 1);
        let schema_frag = batches_frag[0].schema();
        assert!(schema_frag.field_with_name("s").is_ok());
        assert!(schema_frag.field_with_name(SCORE_COL).is_ok());
        assert!(schema_frag.field_with_name(ROW_ADDR).is_ok());
        assert!(schema_frag.field_with_name(&frag_col).is_ok());

        // Gate 2 R3 Finding 1: computed score projection `CAST(_score AS DOUBLE) AS s`
        // with score autoprojection enabled and budget = 136 bytes.
        // Row 0 actual bytes: payload (108) + s (8, Float64) + _score (4, Float32) = 120.
        // Row 1 known bytes:  payload (8)   + s (8, Float64) + _score (4, Float32) = 20.
        // With budget = 136:
        //   - Skipping computed `s` (12 bytes for row 1): 120 + 12 <= 136 -> opens deleted row 1 and FAILS!
        //   - Evaluating `CAST(_score AS DOUBLE)` (20 bytes for row 1): 120 + 20 = 140 > 136 -> stops BEFORE row 1!
        let mut scan_cast = ds.scan();
        scan_cast
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick".to_owned()).with_column(Some("text".to_owned())),
            )))
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .project_with_transform(&[("payload", "payload"), ("s", "CAST(_score AS DOUBLE)")])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(136));
        let res_cast = scan_cast
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let meta_cast = res_cast.metadata_handle();
        let batches_cast: Vec<RecordBatch> = res_cast.try_collect().await.unwrap();
        let total_rows_cast: usize = batches_cast.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows_cast, 1);
        let schema_cast = batches_cast[0].schema();
        assert_eq!(
            schema_cast.field_with_name("s").unwrap().data_type(),
            &DataType::Float64
        );
        assert!(schema_cast.field_with_name(SCORE_COL).is_ok());
        let final_meta_cast = meta_cast.metadata().unwrap();
        assert!(
            final_meta_cast.next_page_token.is_some(),
            "Page 1 truncated at budget 136 must emit a continuation token"
        );
    }

    #[tokio::test]
    async fn test_fts_pagination_mixed_high_tie_bounded_indexed_collector() {
        // Gate 2 R4 Finding 1: mixed indexed + unindexed Match query with 500
        // identical-score indexed rows + 12 unindexed rows at page_size = 1
        // must route the indexed arm through bounded `execute_indexed_fts_search_after`
        // with `limit = page_size + 1 = 2` (retaining <= 2 indexed candidates,
        // never all 500!) while matching the unpaginated oracle bit-for-bit.
        use crate::io::exec::fts::search_after::{
            last_indexed_search_after_stats_for_column, reset_indexed_search_after_stats_for_column,
        };

        init_mock_clock();
        const COL: &str = "mixed_tie_text";
        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("mixed_high_tie")
            .to_string_lossy()
            .to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(COL, DataType::Utf8, false),
        ]));
        let make_batch = |start: i32, count: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from((start..start + count).collect::<Vec<_>>())),
                    Arc::new(StringArray::from(vec!["common term"; count as usize])),
                ],
            )
            .unwrap()
        };
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0, 500))], schema.clone()),
            &uri,
            None,
        )
        .await
        .unwrap();
        ds.create_index(
            &[COL],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        // Gate 2 R5 Finding 4 (fully-indexed boosted Match): 500 identical-score
        // indexed rows with `boost = 2.5` at `page_size = 1` must route through
        // bounded Path 3A (`limit = 2`, returned `<= 2`) and match the oracle.
        let ds_indexed = Arc::new(ds.clone());
        let boosted_q = FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new("common".to_owned())
                .with_column(Some(COL.to_owned()))
                .with_boost(2.5),
        ));
        let indexed_boosted_oracle = collect_fts_oracle(&ds_indexed, |s| {
            s.full_text_search(boosted_q.clone()).unwrap();
        })
        .await;
        assert_eq!(indexed_boosted_oracle.len(), 500);
        reset_indexed_search_after_stats_for_column(COL);
        let mut scan_idx = ds_indexed.scan();
        scan_idx
            .full_text_search(boosted_q.clone())
            .unwrap()
            .with_row_address()
            .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
        let res_idx = scan_idx
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let meta_idx = res_idx.metadata_handle();
        let batches_idx: Vec<RecordBatch> = res_idx.try_collect().await.unwrap();
        let (idx_limit_used, idx_returned_count) = last_indexed_search_after_stats_for_column(COL);
        assert_eq!(
            idx_limit_used, 2,
            "fully-indexed boosted Match must bound WAND collector to page_size + 1 (2)"
        );
        assert!(
            idx_returned_count <= 2,
            "fully-indexed boosted Match returned {idx_returned_count} > 2 candidates"
        );
        assert_eq!(
            extract_id_addr_score(&batches_idx),
            vec![indexed_boosted_oracle[0]]
        );
        assert!(meta_idx.metadata().unwrap().next_page_token.is_some());
        let (idx_paged_batches, _, _) = collect_fts_pages(
            &ds_indexed,
            64,
            |s| {
                s.full_text_search(boosted_q.clone())
                    .unwrap()
                    .with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(
            extract_id_addr_score(&idx_paged_batches),
            indexed_boosted_oracle
        );

        // Append one unindexed fragment so the query becomes mixed indexed + unindexed.
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(500, 12))], schema),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let ds = Arc::new(ds);

        // Test BOTH unboosted (`boost = 1.0`) and boosted (`boost = 2.5`) mixed queries.
        for boost in [1.0_f32, 2.5_f32] {
            let q = FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("common".to_owned())
                    .with_column(Some(COL.to_owned()))
                    .with_boost(boost),
            ));
            let oracle = collect_fts_oracle(&ds, |s| {
                s.full_text_search(q.clone()).unwrap();
            })
            .await;
            assert_eq!(oracle.len(), 512);

            // Request page 1 with page_size = 1 and assert indexed arm stayed bounded at limit = 2.
            reset_indexed_search_after_stats_for_column(COL);
            let mut scan1 = ds.scan();
            scan1
                .full_text_search(q.clone())
                .unwrap()
                .with_row_address()
                .paginate(PageRequest::new(NonZeroUsize::new(1).unwrap()));
            let res1 = scan1
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .unwrap();
            let meta1 = res1.metadata_handle();
            let batches1: Vec<RecordBatch> = res1.try_collect().await.unwrap();
            let (limit_used, returned_count) = last_indexed_search_after_stats_for_column(COL);
            assert_eq!(
                limit_used, 2,
                "mixed indexed arm (boost={boost}) must bound WAND collector to page_size + 1 (2)"
            );
            assert!(
                returned_count <= 2,
                "mixed indexed arm (boost={boost}) returned {returned_count} > 2 candidates"
            );
            let row0 = extract_id_addr_score(&batches1);
            assert_eq!(row0.len(), 1);
            assert_eq!(row0[0], oracle[0]);
            assert!(meta1.metadata().unwrap().next_page_token.is_some());

            // Drain all 512 rows across larger pages and assert exact bit-for-bit oracle parity.
            let (paged_batches, _, _) = collect_fts_pages(
                &ds,
                64,
                |s| {
                    s.full_text_search(q.clone()).unwrap().with_row_address();
                },
                None,
                None,
                TrackTotalHits::Off,
            )
            .await;
            assert_eq!(
                extract_id_addr_score(&paged_batches),
                oracle,
                "mixed boosted={boost} pagination mismatch"
            );
        }
    }

    #[tokio::test]
    async fn test_fts_pagination_varwidth_blob_expr_closes_page_before_missing_file() {
        // Gate 2 R4 Finding 2: projecting `encode(payload, 'hex')` with auto-projected
        // `_score` under `max_page_bytes = 120`. Row 0 has a 40-byte payload (92 B
        // output), Row 1 has a known 32-byte external range whose backing file is
        // missing (76 B output). Because fit of a variable-width Blob expression
        // cannot be established without opening the Blob, Page 1 must close after
        // row 0 and emit a token; resuming Page 2 must surface the missing-file error.
        use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
        use crate::dataset::builder::DatasetBuilder;
        use lance_core::datatypes::BlobHandling;
        use lance_file::version::LanceFileVersion;

        init_mock_clock();
        let dir = tempfile::tempdir().unwrap();
        let ext_dir = dir.path().join("ext_hex_blobs");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let row0_ext = ext_dir.join("row0.bin");
        let row1_ext = ext_dir.join("row1.bin");
        std::fs::write(&row0_ext, [b'A'; 40]).unwrap();
        std::fs::write(&row1_ext, [b'B'; 32]).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            complete_blob_v2_field("payload", true),
        ]));
        let blob_arr = complete_blob_v2_array(
            vec![None, None],
            vec![
                Some(format!("file://{}", row0_ext.display())),
                Some(format!("file://{}", row1_ext.display())),
            ],
            vec![Some(0), Some(0)],
            vec![Some(40), Some(32)],
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    "quick brown fox",
                    "quick brown fox",
                ])),
                blob_arr,
            ],
        )
        .unwrap();
        let ds_uri = dir.path().join("blob_hex_ds").to_string_lossy().to_string();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &ds_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        let ds = Arc::new(
            DatasetBuilder::from_uri(&ds_uri)
                .with_allow_external_blob_outside_bases(true)
                .load()
                .await
                .unwrap(),
        );

        // Delete row 1's external backing file before Page 1.
        std::fs::remove_file(&row1_ext).unwrap();

        let make_query = || {
            FullTextSearchQuery::new_query(FtsQuery::Match(
                MatchQuery::new("quick".to_owned()).with_column(Some("text".to_owned())),
            ))
        };

        // Page 1: returns row 0 and a continuation token without touching row 1's missing file.
        // Using `_score` in the expression routes through `scoring_exprs` so the
        // expression is planned against the `BlobHandling::AllBinary` `LargeBinary`
        // schema (`encode(payload, 'hex') -> Utf8`).
        let expr = "CASE WHEN _score >= 0.0 THEN encode(payload, 'hex') ELSE '' END";
        let mut scan1 = ds.scan();
        scan1
            .full_text_search(make_query())
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .project_with_transform(&[("hex_payload", expr)])
            .unwrap()
            .paginate(PageRequest::new(NonZeroUsize::new(2).unwrap()).with_max_page_bytes(120));
        let res1 = scan1
            .try_into_stream_with_metadata(MetadataRequest::new())
            .await
            .unwrap();
        let meta1 = res1.metadata_handle();
        let batches1: Vec<RecordBatch> = res1.try_collect().await.unwrap();
        let total_rows1: usize = batches1.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows1, 1);
        assert!(batches1[0].schema().field_with_name("hex_payload").is_ok());
        let hex_col = batches1[0].column_by_name("hex_payload").unwrap();
        let hex_val = if let Some(s) = hex_col.as_string_opt::<i32>() {
            s.value(0)
        } else {
            hex_col.as_string::<i64>().value(0)
        };
        assert_eq!(hex_val, "41".repeat(40));
        assert!(batches1[0].schema().field_with_name(SCORE_COL).is_ok());
        let token = meta1
            .metadata()
            .unwrap()
            .next_page_token
            .clone()
            .expect("Page 1 must emit a continuation token before row 1");

        // Page 2 (resume): attempts to hydrate row 1 and surfaces the missing-file error.
        let mut scan2 = ds.scan();
        scan2
            .full_text_search(make_query())
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .project_with_transform(&[("hex_payload", expr)])
            .unwrap()
            .paginate(
                PageRequest::new(NonZeroUsize::new(2).unwrap())
                    .with_max_page_bytes(120)
                    .with_page_token(token),
            );
        let page2_res: Result<Vec<RecordBatch>> = async {
            let stream = scan2
                .try_into_stream_with_metadata(MetadataRequest::new())
                .await
                .map_err(|e| Error::internal(e.to_string()))?;
            stream.try_collect().await
        }
        .await;
        assert!(
            page2_res.is_err(),
            "Resuming Page 2 must surface the missing external blob error"
        );
    }

    #[tokio::test]
    async fn test_fts_pagination_cold_fragment_reuse_compaction_memory_admission() {
        // Gate 2 R4 Finding 4: real fragment-reuse compaction (`defer_index_remap: true`)
        // invokes production `QueryRowIdRemapper::remap_row_ids_excluding`. Validate
        // cold memory admission with independently derived budgets (not derived from
        // `address_projection_decode_bytes()`) and verify exact pagination parity.
        use crate::dataset::builder::DatasetBuilder;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use crate::io::exec::PreFilterSource;
        use crate::session::Session;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        init_mock_clock();
        const N: usize = 128;
        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("fri_remap_fts")
            .to_string_lossy()
            .to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let make_batch = |start: i32, count: i32| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from((start..start + count).collect::<Vec<_>>())),
                    Arc::new(StringArray::from(
                        (start..start + count)
                            .map(|i| {
                                if i % 2 == 0 {
                                    "alpha common"
                                } else {
                                    "alpha beta common"
                                }
                            })
                            .collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        };
        let _ = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0, 64))], schema.clone()),
            &uri,
            Some(WriteParams {
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(64, 64))], schema),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.fragments().len(), 2);
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        // Stamp FLAG_FRAGMENT_REUSE_INDEX so deferred-remap compaction writes a
        // V1 tagged FRI (`ResolvedRemapping::V1Translate` -> `QueryRowIdRemapper`).
        {
            use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
            let indices = crate::index::loading::load_all_indices(&ds)
                .await
                .unwrap()
                .as_ref()
                .clone();
            let manifest = Arc::make_mut(&mut ds.manifest);
            manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
            manifest.version += 1;
            manifest.update_max_fragment_id();
            manifest.transaction_file = None;
            manifest.transaction_section = None;
            let location = crate::dataset::write_manifest_file(
                &ds.table_state.storage,
                ds.table_state.commit_handler.as_ref(),
                &ds.table_state.base,
                manifest,
                Some(indices),
                &lance_table::format::ManifestBuildConfig::default(),
                ds.table_state.manifest_location.naming_scheme,
                None,
                false,
            )
            .await
            .unwrap();
            ds = ds.checkout_version(location.version).await.unwrap();
        }

        // Compact with `defer_index_remap: true` so the FTS index uses production
        // `QueryRowIdRemapper` over a real FragmentReuseIndex transition.
        compact_files(
            &mut ds,
            CompactionOptions {
                target_rows_per_fragment: 256,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(ds.fragments().len(), 1);

        // Reopen with zero index cache so the remapped address projection is cold.
        let cold_session = Arc::new(Session::new(0, 0, Default::default()));
        let cold_ds = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_session(cold_session)
                .load()
                .await
                .unwrap(),
        );
        let segments = cold_ds
            .scan()
            .fts_segments("text", DocumentGranularity::Row)
            .await
            .unwrap()
            .expect("FTS segments must exist");
        let resolved = crate::index::frag_reuse::open_row_id_remapping(
            &cold_ds,
            &segments[0],
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                resolved,
                Some((
                    _,
                    crate::index::frag_reuse::ResolvedRemapping::V1Translate { .. }
                ))
            ),
            "expected V1Translate (QueryRowIdRemapper) on tagged FRI compaction, got {resolved:?}"
        );
        let match_query = MatchQuery::new("alpha".to_owned()).with_column(Some("text".to_owned()));

        // Independent budgets for N = 128:
        // - Old 126N + 64 budget (missing full RowMapChunk held-label bound) MUST reject.
        // - Cold projection peak: raw 8N + remapped 8N + bitmap (2N + 64)
        //   + remap scratch 105N + one full RowMapChunk.
        // Search must fit in the same budget once the cold reservation is released.
        let row_map_chunk_bytes = 32usize * 65_536 * 2 + (32usize * 65_536).div_ceil(8);
        let old_126n_budget = N * (8 + 8 + 2 + 108) + 64;
        let cold_projection_budget = N * (8 + 8 + 2 + 105) + 64 + row_map_chunk_bytes;

        let tight_pool = Arc::new(GreedyMemoryPool::new(old_126n_budget));
        let tight_runtime = Arc::new(
            RuntimeEnvBuilder::new()
                .with_memory_pool(tight_pool.clone())
                .build()
                .unwrap(),
        );
        let tight_ctx = Arc::new(TaskContext::default().with_runtime(tight_runtime));
        let err = execute_indexed_fts_search_after(
            cold_ds.clone(),
            "text",
            IndexedFtsLeaf::Match(&match_query),
            &segments,
            &PreFilterSource::None,
            4,
            None,
            None,
            None,
            tight_ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                &err,
                Error::External { source }
                    if matches!(
                        source.downcast_ref::<DataFusionError>(),
                        Some(DataFusionError::ResourcesExhausted(message))
                            if message.contains("FtsSearchAfterAddressProjection")
                    )
            ),
            "126N+64 pool must reject the cold FRI address projection, got: {err}"
        );
        assert_eq!(tight_pool.reserved(), 0);

        let ok_pool = Arc::new(GreedyMemoryPool::new(cold_projection_budget));
        let ok_runtime = Arc::new(
            RuntimeEnvBuilder::new()
                .with_memory_pool(ok_pool.clone())
                .build()
                .unwrap(),
        );
        let ok_ctx = Arc::new(TaskContext::default().with_runtime(ok_runtime));
        let hits = execute_indexed_fts_search_after(
            cold_ds.clone(),
            "text",
            IndexedFtsLeaf::Match(&match_query),
            &segments,
            &PreFilterSource::None,
            4,
            None,
            None,
            None,
            ok_ctx,
        )
        .await
        .unwrap()
        .expect("modern FRI segment must use indexed search-after");
        assert_eq!(hits.len(), 4);
        drop(hits);
        assert_eq!(ok_pool.reserved(), 0);

        // Full end-to-end pagination over the FRI-compacted dataset matches oracle.
        let q = FullTextSearchQuery::new_query(FtsQuery::Match(match_query));
        let oracle = collect_fts_oracle(&cold_ds, |s| {
            s.full_text_search(q.clone()).unwrap();
        })
        .await;
        assert_eq!(oracle.len(), N);
        let (paged_batches, _, _) = collect_fts_pages(
            &cold_ds,
            17,
            |s| {
                s.full_text_search(q.clone()).unwrap().with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&paged_batches), oracle);
    }

    #[tokio::test]
    async fn test_fts_pagination_cold_stable_partition_fri_memory_admission() {
        // Gate 2 Step 2B R1 Finding 1: a 65,536-row sparse fragment where only
        // 128 rows have non-null text (FTS skips NULLs so `num_docs == 128`)
        // under a real `StablePartitionMapping` FRI transition with the default
        // production block size (`DEFAULT_BLOCK_ROWS = 65,536`). Decoding one
        // default block allocates `131,072 B` for `UInt16` labels alone; both
        // the old `126N + 64 = 16,192 B` budget AND a `131,072 B` single-block
        // budget MUST reject before decoding, while the independently derived
        // full `RowMapChunk` budget succeeds and matches the oracle bit-for-bit.
        use crate::dataset::builder::DatasetBuilder;
        use crate::index::frag_reuse_reader::tests::{install, prepare_partition_with_block_rows};
        use crate::io::exec::PreFilterSource;
        use crate::session::Session;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use lance_core::utils::stable_partition::DEFAULT_BLOCK_ROWS;
        use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
        use prost::Message;

        init_mock_clock();
        const TOTAL_ROWS: usize = DEFAULT_BLOCK_ROWS as usize; // 65,536 rows (1 full default block)
        const NON_NULL_DOCS: usize = 128;
        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("stable_partition_sparse_fri_fts")
            .to_string_lossy()
            .to_string();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let ids: Vec<i32> = (0..TOTAL_ROWS as i32).collect();
        // Spread 128 non-null text rows sparsely across the full 65,536-row fragment.
        let stride = TOTAL_ROWS / NON_NULL_DOCS;
        let texts: Vec<Option<&str>> = (0..TOTAL_ROWS)
            .map(|i| {
                if i.is_multiple_of(stride) {
                    if (i / stride).is_multiple_of(2) {
                        Some("alpha common")
                    } else {
                        Some("alpha beta common")
                    }
                } else {
                    None
                }
            })
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            Some(WriteParams {
                max_rows_per_file: TOTAL_ROWS,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.fragments().len(), 1);
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();

        // Install and persist a real `StablePartitionMapping` FRI transition
        // using the production default block size (`DEFAULT_BLOCK_ROWS = 65,536`).
        let source_ids: Vec<u64> = ds.fragments().iter().map(|f| f.id).collect();
        let (transition, destinations) =
            prepare_partition_with_block_rows(&ds, &source_ids, 10, DEFAULT_BLOCK_ROWS).await;
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        let _fri = install(&mut ds, content, destinations, false).await;
        let indices = crate::index::loading::load_all_indices(&ds)
            .await
            .unwrap()
            .as_ref()
            .clone();
        let mut manifest = ds.manifest.as_ref().clone();
        let read_version = manifest.version;
        manifest.version += 1;
        manifest.update_max_fragment_id();
        manifest.transaction_file = Some(format!("{read_version}-{}.txn", uuid::Uuid::new_v4()));
        manifest.transaction_section = None;
        let _location = crate::dataset::write_manifest_file(
            &ds.table_state.storage,
            ds.table_state.commit_handler.as_ref(),
            &ds.table_state.base,
            &mut manifest,
            Some(indices),
            &lance_table::format::ManifestBuildConfig::default(),
            ds.table_state.manifest_location.naming_scheme,
            None,
            false,
        )
        .await
        .unwrap();

        let cold_session = Arc::new(Session::new(0, 0, Default::default()));
        let cold_ds = Arc::new(
            DatasetBuilder::from_uri(&uri)
                .with_session(cold_session)
                .load()
                .await
                .unwrap(),
        );
        let segments = cold_ds
            .scan()
            .fts_segments("text", DocumentGranularity::Row)
            .await
            .unwrap()
            .expect("FTS segments must exist");
        let resolved = crate::index::frag_reuse::open_row_id_remapping(
            &cold_ds,
            &segments[0],
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                resolved,
                Some((
                    _,
                    crate::index::frag_reuse::ResolvedRemapping::V1Translate { .. }
                ))
            ),
            "expected V1Translate on StablePartition FRI transition, got {resolved:?}"
        );

        let match_query = MatchQuery::new("alpha".to_owned()).with_column(Some("text".to_owned()));
        let old_126n_budget = NON_NULL_DOCS * (8 + 8 + 2 + 108) + 64; // 16,192 B
        let single_block_u16_budget = TOTAL_ROWS * std::mem::size_of::<u16>(); // 131,072 B
        let row_map_chunk_bytes = 32usize * 65_536 * 2 + (32usize * 65_536).div_ceil(8);
        let cold_projection_budget = NON_NULL_DOCS * (8 + 8 + 2 + 105) + 64 + row_map_chunk_bytes;

        for tight_budget in [old_126n_budget, single_block_u16_budget] {
            let tight_pool = Arc::new(GreedyMemoryPool::new(tight_budget));
            let tight_ctx = Arc::new(
                TaskContext::default().with_runtime(Arc::new(
                    RuntimeEnvBuilder::new()
                        .with_memory_pool(tight_pool.clone())
                        .build()
                        .unwrap(),
                )),
            );
            let err = execute_indexed_fts_search_after(
                cold_ds.clone(),
                "text",
                IndexedFtsLeaf::Match(&match_query),
                &segments,
                &PreFilterSource::None,
                4,
                None,
                None,
                None,
                tight_ctx,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(
                    &err,
                    Error::External { source }
                        if matches!(
                            source.downcast_ref::<DataFusionError>(),
                            Some(DataFusionError::ResourcesExhausted(message))
                                if message.contains("FtsSearchAfterAddressProjection")
                        )
                ),
                "budget {tight_budget} B must reject the cold StablePartition FRI address projection, got: {err}"
            );
            assert_eq!(tight_pool.reserved(), 0);
        }

        let ok_pool = Arc::new(GreedyMemoryPool::new(cold_projection_budget));
        let ok_ctx = Arc::new(
            TaskContext::default().with_runtime(Arc::new(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(ok_pool.clone())
                    .build()
                    .unwrap(),
            )),
        );
        let hits = execute_indexed_fts_search_after(
            cold_ds.clone(),
            "text",
            IndexedFtsLeaf::Match(&match_query),
            &segments,
            &PreFilterSource::None,
            4,
            None,
            None,
            None,
            ok_ctx,
        )
        .await
        .unwrap()
        .expect("modern FRI segment must use indexed search-after");
        assert_eq!(hits.len(), 4);
        drop(hits);
        assert_eq!(ok_pool.reserved(), 0);

        let q = FullTextSearchQuery::new_query(FtsQuery::Match(match_query));
        let oracle = collect_fts_oracle(&cold_ds, |s| {
            s.full_text_search(q.clone()).unwrap();
        })
        .await;
        assert_eq!(oracle.len(), NON_NULL_DOCS);
        let (paged_batches, _, _) = collect_fts_pages(
            &cold_ds,
            19,
            |s| {
                s.full_text_search(q.clone()).unwrap().with_row_address();
            },
            None,
            None,
            TrackTotalHits::Off,
        )
        .await;
        assert_eq!(extract_id_addr_score(&paged_batches), oracle);
    }

    #[rstest]
    #[case::match_query(false)]
    #[case::phrase_query(true)]
    #[tokio::test]
    async fn native_fts_query_uses_task_pool_and_preserves_ties_and_cursor_pages(
        #[case] phrase: bool,
    ) {
        use crate::io::exec::PreFilterSource;
        use crate::io::exec::fts::{MatchQueryExec, PhraseQueryExec};
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        use datafusion::physical_plan::ExecutionPlan;
        use lance_index::scalar::inverted::query::FtsSearchParams;

        const ROWS: usize = 160;
        const LIMIT: usize = 3;
        let batch = arrow_array::record_batch!(
            ("id", Int32, (0..ROWS as i32).collect::<Vec<_>>()),
            ("text", Utf8, vec!["alpha beta"; ROWS])
        )
        .unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: ROWS / 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default().with_position(true),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        assert_eq!(dataset.fragments().len(), 2);
        let matching =
            MatchQuery::new("alpha beta".to_owned()).with_column(Some("text".to_owned()));
        let phrasing =
            PhraseQuery::new("alpha beta".to_owned()).with_column(Some("text".to_owned()));
        let plan = |limit| -> Arc<dyn ExecutionPlan> {
            let params = FtsSearchParams::new().with_limit(limit);
            if phrase {
                Arc::new(PhraseQueryExec::new_with_document_granularity(
                    dataset.clone(),
                    phrasing.clone(),
                    params,
                    PreFilterSource::None,
                    DocumentGranularity::Row,
                ))
            } else {
                Arc::new(MatchQueryExec::new_with_document_granularity(
                    dataset.clone(),
                    matching.clone(),
                    params,
                    PreFilterSource::None,
                    DocumentGranularity::Row,
                ))
            }
        };
        let budget = |bytes| {
            let pool = Arc::new(GreedyMemoryPool::new(bytes));
            let runtime = Arc::new(
                RuntimeEnvBuilder::new()
                    .with_memory_pool(pool.clone())
                    .build()
                    .unwrap(),
            );
            (pool, Arc::new(TaskContext::default().with_runtime(runtime)))
        };
        let pairs = |batch: &RecordBatch| {
            let addrs = batch[ROW_ADDR].as_primitive::<UInt64Type>();
            let scores = batch[SCORE_COL].as_primitive::<Float32Type>();
            (0..batch.num_rows())
                .map(|row| (addrs.value(row), scores.value(row).to_bits()))
                .collect::<Vec<_>>()
        };
        let bounded = plan(Some(LIMIT));
        let (tight_pool, tight_ctx) = budget(1);
        let error = bounded
            .execute(0, tight_ctx)
            .unwrap()
            .try_next()
            .await
            .unwrap_err();
        assert!(
            matches!(error.find_root(), DataFusionError::ResourcesExhausted(message) if message.contains("FTS search")),
            "{error:?}"
        );
        assert_eq!(tight_pool.reserved(), 0);

        let (pool, context) = budget(2 * 1024 * 1024);
        let unbounded = plan(None);
        let mut cursor = unbounded
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap();
        let expected = pairs(&cursor.try_next().await.unwrap().unwrap());
        assert_eq!(expected.len(), ROWS);
        assert!(expected.iter().all(|(_, score)| *score == expected[0].1));
        for (plan, expected) in [
            (bounded, &expected[..LIMIT]),
            (unbounded, expected.as_slice()),
        ] {
            let mut stream = plan.execute(0, context.clone()).unwrap();
            let batch = stream.try_next().await.unwrap().unwrap();
            assert_eq!(pairs(&batch), expected);
            drop(stream);
            assert!(pool.reserved() > 0);
            drop(batch);
            assert_eq!(pool.reserved(), 0);
        }

        let segments = dataset
            .scan()
            .fts_segments("text", DocumentGranularity::Row)
            .await
            .unwrap()
            .unwrap();
        let leaf = || {
            if phrase {
                IndexedFtsLeaf::Phrase(&phrasing)
            } else {
                IndexedFtsLeaf::Match(&matching)
            }
        };
        let (tight_cursor_pool, tight_cursor_ctx) = budget(ROWS * size_of::<u64>() + 512);
        let error = execute_indexed_fts_search_after(
            dataset.clone(),
            "text",
            leaf(),
            &segments,
            &PreFilterSource::None,
            LIMIT,
            None,
            None,
            None,
            tight_cursor_ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&error, Error::External { source } if matches!(source.downcast_ref::<DataFusionError>(), Some(DataFusionError::ResourcesExhausted(message)) if message.contains("FTS search"))),
            "{error:?}"
        );
        assert_eq!(tight_cursor_pool.reserved(), 0);
        let mut after = None;
        for page in expected[..2 * LIMIT].chunks(LIMIT) {
            let hits = execute_indexed_fts_search_after(
                dataset.clone(),
                "text",
                leaf(),
                &segments,
                &PreFilterSource::None,
                LIMIT,
                after,
                None,
                None,
                context.clone(),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(
                hits.iter()
                    .map(|(addr, score)| (*addr, score.to_bits()))
                    .collect::<Vec<_>>(),
                page
            );
            let &(row_addr, score) = hits.last().unwrap();
            after = Some(FtsSearchAfter::new(score, row_addr));
            assert!(pool.reserved() > 0);
            drop(hits);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[tokio::test]
    async fn test_fts_pagination_legacy_index_uses_general_fallback_exact_traversal() {
        // Legacy compatibility boundary: frozen legacy inverted indices (`is_legacy()`)
        // must NOT use a separate legacy search-after scorer; `execute_indexed_fts_search_after`
        // returns `Ok(None)` and `bm25_search_prepared_after` rejects legacy segments, while
        // the scanner's shared Path 3B fallback traverses pages bit-for-bit identically to
        // the full unpaginated query.
        use crate::index::DatasetIndexExt;
        use crate::io::exec::PreFilterSource;
        use crate::utils::test::copy_test_data_to_tmp;
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::prefilter::NoFilter;
        use lance_index::scalar::inverted::InvertedIndex;
        use lance_index::scalar::inverted::query::{FtsSearchParams, try_collect_query_tokens};

        init_mock_clock();
        let test_dir = copy_test_data_to_tmp("0.27.0/legacy_fts_index").unwrap();
        let ds = Arc::new(Dataset::open(&test_dir.path_str()).await.unwrap());

        let indices = ds.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        let uuid = indices[0].uuid;
        let scalar = ds
            .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let inv = scalar
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .expect("legacy FTS fixture is InvertedIndex");
        assert!(inv.is_legacy(), "fixture must be a legacy inverted index");

        // 1. Direct `bm25_search_prepared_after` rejects legacy indices cleanly.
        let mut tokenizer = inv.tokenizer();
        let tokens = try_collect_query_tokens("happy", &mut tokenizer).unwrap();
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
        let prepared = Arc::new(
            lance_index::scalar::inverted::prepare_bm25_query(
                std::slice::from_ref(&Arc::new(inv.clone())),
                tokens,
                &params,
                None,
                None,
            )
            .await
            .unwrap(),
        );
        let err = inv
            .bm25_search_prepared_after(
                prepared,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
                1.0,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }),
            "expected NotSupported for legacy index, got {err:?}"
        );

        // 2. `execute_indexed_fts_search_after` declines legacy segments (`Ok(None)`).
        let segments = ds
            .scan()
            .fts_segments("text", DocumentGranularity::Row)
            .await
            .unwrap()
            .expect("legacy FTS segment must be visible");
        let match_query =
            MatchQuery::new("a was puppy dog".to_owned()).with_column(Some("text".to_owned()));
        let direct = execute_indexed_fts_search_after(
            ds.clone(),
            "text",
            IndexedFtsLeaf::Match(&match_query),
            &segments,
            &PreFilterSource::None,
            4,
            None,
            None,
            None,
            Arc::new(TaskContext::default()),
        )
        .await
        .unwrap();
        assert!(
            direct.is_none(),
            "legacy inverted index must fall back to Path 3B general pagination"
        );

        // 3. Exact traversal over the legacy index: compare concatenated pages
        //    against the full unpaginated query on `(_rowaddr, score_bits)`.
        let extract_addr_score = |batches: &[RecordBatch]| -> Vec<(u64, u32)> {
            let mut out = Vec::new();
            for batch in batches {
                let addrs = batch
                    .column_by_name(ROW_ADDR)
                    .unwrap()
                    .as_primitive::<UInt64Type>();
                let scores = batch
                    .column_by_name(SCORE_COL)
                    .unwrap()
                    .as_primitive::<Float32Type>();
                for i in 0..batch.num_rows() {
                    out.push((
                        addrs.value(i),
                        normalize_fts_score(scores.value(i)).to_bits(),
                    ));
                }
            }
            out
        };

        let q = FullTextSearchQuery::new_query(FtsQuery::Match(match_query.clone()));
        let mut oracle_scan = ds.scan();
        oracle_scan
            .full_text_search(q.clone())
            .unwrap()
            .with_row_address();
        let oracle_batches: Vec<RecordBatch> = oracle_scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut oracle = extract_addr_score(&oracle_batches);
        oracle.sort_unstable_by(|a, b| {
            f32::from_bits(b.1)
                .total_cmp(&f32::from_bits(a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        assert!(
            oracle.len() >= 2,
            "legacy fixture query must match multiple rows to exercise pagination, got {}",
            oracle.len()
        );

        for page_size in [1usize, 2] {
            let (paged_batches, _, _) = collect_fts_pages(
                &ds,
                page_size,
                |s| {
                    s.full_text_search(q.clone()).unwrap().with_row_address();
                },
                None,
                None,
                TrackTotalHits::Off,
            )
            .await;
            assert_eq!(
                extract_addr_score(&paged_batches),
                oracle,
                "legacy FTS pagination mismatch for page_size={page_size}"
            );
        }
    }
}
