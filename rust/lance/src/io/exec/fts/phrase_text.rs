// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `PhraseQuery::allow_text_fallback`: phrase search on index segments built without positions.
//!
//! A positional segment confirms a phrase on its stored positions. Without them,
//! the phrase's conjunction (its tokens as an AND with one group per query
//! position, scored like the phrase) gives the candidates, and each candidate's
//! text is read by row address and tokenized with the segment's own tokenizer
//! for the same position check ([`PhraseTextMatcher`]). Confirmation decides
//! membership only: a phrase scores the BM25 sum of its terms, so a candidate's
//! score is its phrase score.
//!
//! The index cuts a bounded search on `(score DESC, segment ASC, partition ASC,
//! doc id ASC)`, a total order, and returns a prefix of it. With a limit of `k`
//! the candidates are confirmed in that order and the walk stops at the `k`-th
//! confirmed one: every row ahead of it is in the prefix and was checked, so the
//! confirmed rows are the first `k` phrase matches in the order a positional
//! search returns them, ties included. When the prefix runs out first, the
//! search is widened [`WIDENING_FACTOR`] times and earlier answers are reused.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::physical_plan::metrics::Count;
use futures::future::try_join_all;
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};
use lance_index::prefilter::PreFilter;
use lance_index::scalar::inverted::builder::ScoredDoc;
use lance_index::scalar::inverted::document_tokenizer::LanceTokenizer;
use lance_index::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};
use lance_index::scalar::inverted::{
    DocumentGranularity, FtsSearchMemory, FtsSearchResults, InvertedIndex, MemBM25Scorer,
    PhraseTextMatcher, reserve_bytes,
};

use super::segments::search_segments;
use super::selection::FtsIndexMetrics;
use crate::Dataset;
use crate::dataset::{MissingRowPolicy, ProjectionRequest, TakeBuilder};
use crate::index::scalar::inverted::{ResolvedFtsField, resolve_fts_field};

/// Candidates a bounded search asks for first, at least: a common phrase,
/// whose candidates mostly confirm, then needs one search.
const MIN_CANDIDATES: usize = 64;
/// Growth of the candidate prefix when it holds fewer than `k` matches; the
/// searches then cost at most 4/3 of the last one.
const WIDENING_FACTOR: usize = 4;
/// Bounds of one text read. Each read is one take, so the lower bound
/// amortizes its requests and the upper one bounds the text read past the
/// `k`-th match.
const MIN_TEXT_BATCH: usize = 16;
const MAX_TEXT_BATCH: usize = 1024;
/// Text one CPU task tokenizes, at least (about a millisecond of work): a text
/// read is split across the CPU pool, and smaller tasks cost more to dispatch
/// than to run.
const MIN_TASK_BYTES: usize = 32 * 1024;
/// Text reads of an unbounded search in flight, so the next take overlaps
/// tokenizing the current one.
const TEXT_READS_IN_FLIGHT: usize = 2;

/// One phrase search over segments without positions, run on the text of the
/// candidates of its conjunction.
pub(super) struct PhraseTextSearch {
    pub(super) dataset: Arc<Dataset>,
    pub(super) column: String,
    pub(super) indices: Vec<Arc<InvertedIndex>>,
    pub(super) tokens: Arc<Tokens>,
    /// The tokenizer of the segments' parameters.
    pub(super) tokenizer: Box<dyn LanceTokenizer>,
    pub(super) params: Arc<FtsSearchParams>,
    pub(super) pre_filter: Arc<dyn PreFilter>,
    pub(super) metrics: Arc<FtsIndexMetrics>,
    pub(super) base_scorer: Arc<MemBM25Scorer>,
    pub(super) memory: Option<Arc<FtsSearchMemory>>,
    /// Whether candidates carry row addresses (else legacy row ids).
    pub(super) address_domain: bool,
    /// Rows whose text was read.
    pub(super) rechecks: Count,
}

/// Reads candidates' text and decides their membership.
struct TextConfirmer {
    dataset: Arc<Dataset>,
    resolved: ResolvedFtsField,
    projection: ProjectionRequest,
    matcher: Arc<PhraseTextMatcher>,
    tokenizer: Box<dyn LanceTokenizer>,
    address_domain: bool,
    memory: Option<Arc<FtsSearchMemory>>,
    rechecks: Count,
}

impl TextConfirmer {
    /// Whether each of `rows` holds the phrase, in the order given.
    async fn confirm(&self, rows: Vec<u64>) -> Result<Vec<bool>> {
        let num_rows = rows.len();
        let take = if self.address_domain {
            TakeBuilder::try_new_from_address_projection(
                self.dataset.clone(),
                rows,
                self.projection.clone(),
            )?
        } else {
            TakeBuilder::try_new_from_ids(self.dataset.clone(), rows, self.projection.clone())?
        };
        // Candidates passed the search's deletion mask, so each has one row.
        let batch = take
            .with_missing_row_policy(MissingRowPolicy::Error)
            .execute()
            .await?;
        let reservation = self.memory.as_ref().map(|memory| memory.reservation());
        let text_bytes = batch.get_array_memory_size();
        reserve_bytes(reservation.as_ref(), text_bytes)?;
        // Tokenizing dominates, so the rows are split across the CPU pool.
        let num_taken = batch.num_rows();
        let num_tasks =
            (text_bytes / MIN_TASK_BYTES).clamp(1, get_num_compute_intensive_cpus().max(1));
        let rows_per_task = num_taken.div_ceil(num_tasks).max(1);
        let answers = try_join_all((0..num_taken).step_by(rows_per_task).map(|offset| {
            let batch = batch.slice(offset, rows_per_task.min(num_taken - offset));
            let resolved = self.resolved.clone();
            let matcher = self.matcher.clone();
            let mut tokenizer = self.tokenizer.clone();
            spawn_cpu(move || {
                resolved
                    .documents_from_batch(&batch)?
                    .iter()
                    .map(|document| matcher.matches(tokenizer.as_mut(), &document.text))
                    .collect::<Result<Vec<_>>>()
            })
        }))
        .await?
        .concat();
        drop(reservation);
        if answers.len() != num_rows {
            return Err(Error::internal(format!(
                "phrase confirmation read {} documents for {num_rows} candidate rows",
                answers.len()
            )));
        }
        self.rechecks.add(num_rows);
        Ok(answers)
    }
}

impl PhraseTextSearch {
    /// The first `limit` phrase matches in the index's order, or every match
    /// for `None`: what a positional search with these params returns.
    pub(super) async fn search(&self, limit: Option<usize>) -> Result<FtsSearchResults<ScoredDoc>> {
        let resolved = resolve_fts_field(
            self.dataset.schema(),
            &self.column,
            DocumentGranularity::Row,
        )?;
        let projection = ProjectionRequest::try_from_columns(
            [resolved.root_column.as_str()],
            self.dataset.schema(),
        )?;
        let confirmer = TextConfirmer {
            dataset: self.dataset.clone(),
            resolved,
            projection,
            matcher: Arc::new(PhraseTextMatcher::new(
                &self.tokens,
                self.params.phrase_slop.unwrap_or(0),
            )),
            tokenizer: self.tokenizer.clone(),
            address_domain: self.address_domain,
            memory: self.memory.clone(),
            rechecks: self.rechecks.clone(),
        };
        let Some(limit) = limit else {
            let mut candidates = self.candidates(None).await?;
            let reads = candidates
                .rows
                .chunks(MAX_TEXT_BATCH)
                .map(|batch| {
                    batch
                        .iter()
                        .map(|document| document.row_id)
                        .collect::<Vec<_>>()
                })
                .map(|rows| confirmer.confirm(rows))
                .collect::<Vec<_>>();
            let answers: Vec<bool> = stream::iter(reads)
                .buffered(TEXT_READS_IN_FLIGHT)
                .try_concat()
                .await?;
            let mut answers = answers.into_iter();
            candidates.rows.retain(|_| answers.next() == Some(true));
            return Ok(candidates);
        };

        let mut answers = HashMap::<u64, bool>::new();
        let mut num_matched = 0usize;
        let mut searched = limit.saturating_mul(2).max(MIN_CANDIDATES);
        loop {
            let mut candidates = self.candidates(Some(searched)).await?;
            let mut confirmed = 0;
            let mut walk = 0;
            while walk < candidates.rows.len() && confirmed < limit {
                match answers.get(&candidates.rows[walk].row_id) {
                    Some(true) => {
                        confirmed += 1;
                        walk += 1;
                    }
                    Some(false) => walk += 1,
                    None => {
                        let rows = candidates.rows[walk..]
                            .iter()
                            .map(|document| document.row_id)
                            .filter(|row_id| !answers.contains_key(row_id))
                            .take(text_batch_size(
                                limit - confirmed,
                                num_matched,
                                answers.len(),
                            ))
                            .collect::<Vec<_>>();
                        let matched = confirmer.confirm(rows.clone()).await?;
                        num_matched += matched.iter().filter(|matched| **matched).count();
                        answers.extend(rows.into_iter().zip(matched));
                    }
                }
            }
            let exhausted = candidates.rows.len() < searched;
            if confirmed == limit || exhausted || searched == usize::MAX {
                candidates
                    .rows
                    .retain(|document| answers.get(&document.row_id) == Some(&true));
                candidates.rows.truncate(limit);
                return Ok(candidates);
            }
            searched = searched.saturating_mul(WIDENING_FACTOR);
        }
    }

    /// The phrase's conjunction, cut at `limit` in the index's order.
    async fn candidates(&self, limit: Option<usize>) -> Result<FtsSearchResults<ScoredDoc>> {
        let mut params = self.params.as_ref().clone();
        params.limit = limit;
        params.phrase_slop = None;
        search_segments(
            &self.indices,
            self.tokens.clone(),
            Arc::new(params),
            Operator::And,
            self.pre_filter.clone(),
            self.metrics.clone(),
            self.base_scorer.clone(),
            None,
            self.memory.clone(),
        )
        .await
    }
}

/// Rows the next text read takes when `needed` matches are still missing:
/// `needed` over the hit rate so far, so a rare phrase reads ahead.
fn text_batch_size(needed: usize, num_matched: usize, num_checked: usize) -> usize {
    needed
        .saturating_mul(num_checked + 1)
        .div_ceil(num_matched + 1)
        .clamp(MIN_TEXT_BATCH, MAX_TEXT_BATCH)
}
