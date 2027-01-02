// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Posting-backed cursor that exposes a `Wand` to the compound collector.

use std::cell::OnceCell;
use std::sync::Arc;

use lance_core::utils::tokio::CpuCancellation;
use lance_core::{Error, Result};
use smallvec::SmallVec;

use crate::metrics::MetricsCollector;
use crate::scalar::inverted::DocInfo;
use crate::scalar::inverted::query::{FtsSearchParams, Operator};
use crate::scalar::inverted::scorer::{MemBM25Scorer, Scorer};

use super::bounds::{CompetitiveFloorMode, conservative_score_sum};
use super::doc_source::WandDocuments;
use super::posting::PostingIterator;
use super::{HeadPosting, TERMINATED_DOC_ID, Wand};

/// Zero-allocation, lazy-scoring leaf cursor for single-term non-phrase
/// compound queries.
///
/// Most leaves in `BooleanQuery`, `BoostQuery`, and `MultiMatch` are single-term
/// `MatchQuery` clauses. Driving the single `PostingIterator` directly avoids
/// `Wand`'s heap/tail machinery and defers frequency decoding, document-length
/// lookup, and BM25 arithmetic until `current_score()` is actually requested
/// (so rejected `MUST` intersections, unmatched `SHOULD` probes, and `MUST_NOT`
/// exclusions never decode frequencies or compute scores).
pub(in crate::scalar::inverted) struct SingleTermCursor<'a, D: WandDocuments> {
    posting: PostingIterator,
    documents: &'a D,
    scorer: Arc<MemBM25Scorer>,
    wand_factor: f32,
    threshold: f32,
    cost: usize,
    global_score_upper_bound: OnceCell<Option<f32>>,
    positioned: bool,
    current_doc_id: Option<u64>,
    current_document_key: Option<u64>,
    shallow: Option<(u64, u64, f32)>,
    comparisons: usize,
    metrics_recorded: bool,
    metrics: &'a dyn MetricsCollector,
    cancellation: CpuCancellation,
}

impl<'a, D: WandDocuments> SingleTermCursor<'a, D> {
    pub(in crate::scalar::inverted) fn new(
        posting: PostingIterator,
        documents: &'a D,
        scorer: Arc<MemBM25Scorer>,
        params: &FtsSearchParams,
        metrics: &'a dyn MetricsCollector,
    ) -> Self {
        debug_assert!(params.phrase_slop.is_none());
        debug_assert!(!posting.has_grouped_terms());
        let cost = posting.cost().min(documents.visible_cost_upper_bound());
        Self {
            posting,
            documents,
            scorer,
            wand_factor: params.wand_factor,
            threshold: 0.0,
            cost,
            global_score_upper_bound: OnceCell::new(),
            positioned: false,
            current_doc_id: None,
            current_document_key: None,
            shallow: None,
            comparisons: 0,
            metrics_recorded: false,
            metrics,
            cancellation: CpuCancellation::current(),
        }
    }

    pub(in crate::scalar::inverted) fn doc(&self) -> Option<u64> {
        self.current_doc_id
    }

    pub(in crate::scalar::inverted) fn document_key(&self) -> Option<u64> {
        self.current_document_key
    }

    fn record_metrics(&mut self) {
        if !self.metrics_recorded {
            self.metrics.record_comparisons(self.comparisons);
            self.metrics_recorded = true;
        }
    }

    fn exhaust(&mut self) -> Option<u64> {
        self.current_doc_id = None;
        self.current_document_key = None;
        self.shallow = None;
        self.record_metrics();
        None
    }

    fn position_at_or_after(&mut self, target: u64) -> Option<u64> {
        self.shallow = None;
        if self.posting.is_compressed() {
            if target > u32::MAX as u64 {
                return self.exhaust();
            }
            if self.posting.current_doc_id().is_some_and(|d| d < target) {
                self.posting.next_doc_id(target, true);
            }
            while let Some(doc_id) = self.posting.current_doc_id() {
                if self.threshold > 0.0
                    && self.posting.block_max_score(&self.scorer) < self.threshold
                {
                    self.posting.skip_current_block();
                    continue;
                }
                self.comparisons += 1;
                if let Some(key) = self.documents.document_key_for_doc_id(doc_id as u32) {
                    self.current_doc_id = Some(doc_id);
                    self.current_document_key = Some(key);
                    return Some(doc_id);
                }
                if doc_id == u32::MAX as u64 {
                    break;
                }
                self.posting.next_doc_id(doc_id + 1, true);
            }
        } else {
            if self.posting.current_doc_id().is_some_and(|d| d < target) {
                self.posting.next(target);
            }
            while let Some(doc) = self.posting.doc() {
                self.comparisons += 1;
                if let Some(key) = self.documents.document_key(&doc) {
                    let doc_id = doc.doc_id();
                    self.current_doc_id = Some(doc_id);
                    self.current_document_key = Some(key);
                    return Some(doc_id);
                }
                let doc_id = doc.doc_id();
                if doc_id == u64::MAX {
                    break;
                }
                self.posting.next(doc_id + 1);
            }
        }
        self.exhaust()
    }

    pub(in crate::scalar::inverted) fn next(&mut self) -> Result<Option<u64>> {
        self.cancellation.check()?;
        if !self.positioned {
            self.positioned = true;
            return Ok(self.position_at_or_after(0));
        }
        let Some(cur) = self.current_doc_id else {
            return Ok(None);
        };
        if cur == u64::MAX {
            return Ok(self.exhaust());
        }
        Ok(self.position_at_or_after(cur + 1))
    }

    pub(in crate::scalar::inverted) fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.positioned && self.current_doc_id.is_some_and(|doc| doc >= target) {
            return Ok(self.current_doc_id);
        }
        self.cancellation.check()?;
        self.positioned = true;
        Ok(self.position_at_or_after(target))
    }

    pub(in crate::scalar::inverted) fn cost(&self) -> usize {
        self.cost
    }

    pub(in crate::scalar::inverted) fn global_score_upper_bound(&self) -> Option<f32> {
        *self.global_score_upper_bound.get_or_init(|| {
            let upper = self.posting.global_upper_bound(&self.scorer);
            (upper.is_finite() && upper >= 0.0).then_some(upper)
        })
    }

    pub(in crate::scalar::inverted) fn current_score(&self) -> Result<f32> {
        if self.current_doc_id.is_none() {
            return Err(Error::internal(
                "posting FTS scorer is not positioned on a document",
            ));
        }
        let doc = self
            .posting
            .doc()
            .ok_or_else(|| Error::internal("posting FTS scorer is not positioned on a document"))?;
        let doc_length = self.documents.doc_length(&doc);
        Ok(self
            .posting
            .score(&self.scorer, doc.frequency(), doc_length))
    }

    pub(in crate::scalar::inverted) fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        if self.posting.current_doc_id().is_none() {
            self.shallow = Some((target, TERMINATED_DOC_ID, 0.0));
            return Ok(TERMINATED_DOC_ID);
        }
        if !self.posting.is_compressed() {
            let upper = self.posting.block_max_score(&self.scorer);
            self.shallow = Some((target, TERMINATED_DOC_ID, upper));
            return Ok(TERMINATED_DOC_ID);
        }
        if target > u32::MAX as u64 {
            self.shallow = Some((target, TERMINATED_DOC_ID, 0.0));
            return Ok(TERMINATED_DOC_ID);
        }
        let saved_block_idx = self.posting.block_idx;
        self.posting.shallow_next(target);
        let (up_to, upper) = if let Some(first) = self.posting.block_first_doc()
            && first > target
        {
            (first - 1, 0.0)
        } else {
            let up_to = self.posting.block_end_doc().max(target);
            let upper = self.posting.block_max_score(&self.scorer);
            (up_to, upper)
        };
        self.posting.block_idx = saved_block_idx;
        self.shallow = Some((target, up_to, upper));
        Ok(up_to)
    }

    pub(in crate::scalar::inverted) fn score_upper_bound(&self, up_to: u64) -> Result<f32> {
        let (target, shallow_up_to, upper) = self.shallow.ok_or_else(|| {
            Error::internal("score bound requires advance_shallow on the posting FTS scorer")
        })?;
        if up_to < target || up_to > shallow_up_to {
            return Err(Error::internal(format!(
                "posting FTS score bound up_to={up_to} is outside shallow range [{target}, {shallow_up_to}]"
            )));
        }
        Ok(upper)
    }

    pub(in crate::scalar::inverted) fn set_min_competitive_score(
        &mut self,
        min_score: f32,
    ) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        let floor = min_score * self.wand_factor;
        if floor > self.threshold {
            self.threshold = floor;
        }
        Ok(())
    }
}

impl<D: WandDocuments> Drop for SingleTermCursor<'_, D> {
    fn drop(&mut self) {
        self.record_metrics();
    }
}

/// Incremental posting-backed scorer used by compound FTS.
///
/// Unlike [`Wand::search`], this cursor does not own a top-k heap. It exposes
/// exact candidates and conservative block bounds to the compound collector,
/// which owns the only competitive score for the whole scorer tree.
pub(in crate::scalar::inverted) struct WandCursor<'a, D: WandDocuments> {
    pub(super) wand: Wand<'a, Arc<MemBM25Scorer>, D>,
    phrase_slop: Option<u32>,
    wand_factor: f32,
    cost: usize,
    global_score_upper_bound: OnceCell<Option<f32>>,
    current_doc: Option<DocInfo>,
    current_document_key: Option<u64>,
    current_score: f32,
    confirmation: Option<bool>,
    shallow: Option<(u64, u64, f32)>,
    comparisons: usize,
    metrics_recorded: bool,
    metrics: &'a dyn MetricsCollector,
}

impl<'a, D: WandDocuments> WandCursor<'a, D> {
    pub(in crate::scalar::inverted) fn new(
        operator: Operator,
        postings: Vec<PostingIterator>,
        documents: &'a D,
        scorer: Arc<MemBM25Scorer>,
        params: &FtsSearchParams,
        metrics: &'a dyn MetricsCollector,
    ) -> Self {
        let cost = match operator {
            Operator::And => postings.iter().map(PostingIterator::cost).min(),
            Operator::Or => Some(
                postings
                    .iter()
                    .map(PostingIterator::cost)
                    .fold(0, usize::saturating_add),
            ),
        }
        .unwrap_or_default()
        .min(documents.visible_cost_upper_bound());
        let mut wand = Wand::new(operator, postings.into_iter(), documents, scorer)
            .with_floor_mode(CompetitiveFloorMode::Inclusive);
        if params.phrase_slop.is_some() {
            wand.score_first_and_enabled = false;
        }
        Self {
            wand,
            phrase_slop: params.phrase_slop,
            wand_factor: params.wand_factor,
            cost,
            global_score_upper_bound: OnceCell::new(),
            current_doc: None,
            current_document_key: None,
            current_score: 0.0,
            confirmation: None,
            shallow: None,
            comparisons: 0,
            metrics_recorded: false,
            metrics,
        }
    }

    pub(in crate::scalar::inverted) fn doc(&self) -> Option<u64> {
        self.current_doc.map(|doc| doc.doc_id())
    }

    pub(in crate::scalar::inverted) fn document_key(&self) -> Option<u64> {
        self.current_document_key
    }

    fn clear_current(&mut self) {
        self.current_doc = None;
        self.current_document_key = None;
        self.current_score = 0.0;
        self.confirmation = None;
        self.shallow = None;
    }

    fn record_metrics(&mut self) {
        if !self.metrics_recorded {
            self.metrics.record_comparisons(self.comparisons);
            self.metrics_recorded = true;
        }
    }

    fn position_next(&mut self) -> Result<Option<u64>> {
        loop {
            let Some((doc, and_score)) = self.wand.next()? else {
                self.clear_current();
                self.record_metrics();
                return Ok(None);
            };
            self.comparisons += 1;
            let doc_id = doc.doc_id();
            let Some(document_key) = self.wand.documents.document_key(&doc) else {
                if self.wand.operator == Operator::Or {
                    self.wand.push_back_leads(doc_id.saturating_add(1));
                }
                continue;
            };
            let doc_length = self.wand.documents.doc_length(&doc);
            self.wand.advance_all_tail(doc_id, None, None);
            let score = if self.wand.and_candidate_score.is_some() {
                and_score
            } else {
                self.wand.score_in_query_order(doc_length)
            };
            self.current_doc = Some(doc);
            self.current_document_key = Some(document_key);
            self.current_score = score;
            self.confirmation = self.phrase_slop.is_none().then_some(true);
            self.shallow = None;
            return Ok(Some(doc_id));
        }
    }

    pub(in crate::scalar::inverted) fn next(&mut self) -> Result<Option<u64>> {
        if let Some(doc) = self.current_doc
            && self.wand.operator == Operator::Or
        {
            self.wand.push_back_leads(doc.doc_id().saturating_add(1));
        }
        self.clear_current();
        self.position_next()
    }

    pub(in crate::scalar::inverted) fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.doc().is_some_and(|doc| doc >= target) {
            return Ok(self.doc());
        }
        self.clear_current();
        self.wand.seek(target);
        self.position_next()
    }

    pub(in crate::scalar::inverted) fn cost(&self) -> usize {
        self.cost
    }

    pub(in crate::scalar::inverted) fn global_score_upper_bound(&self) -> Option<f32> {
        *self
            .global_score_upper_bound
            .get_or_init(|| self.wand.compound_global_score_upper_bound())
    }

    pub(in crate::scalar::inverted) fn current_score(&self) -> Result<f32> {
        self.current_doc
            .map(|_| self.current_score)
            .ok_or_else(|| Error::internal("posting FTS scorer is not positioned on a document"))
    }

    pub(in crate::scalar::inverted) fn matches(&mut self) -> Result<bool> {
        let Some(_) = self.current_doc else {
            return Ok(false);
        };
        if let Some(confirmed) = self.confirmation {
            return Ok(confirmed);
        }
        let phrase_slop = self.phrase_slop.ok_or_else(|| {
            Error::internal("posting FTS scorer requires phrase slop for position confirmation")
        })?;
        let confirmed = self.wand.check_positions(phrase_slop)?;
        self.confirmation = Some(confirmed);
        Ok(confirmed)
    }

    pub(in crate::scalar::inverted) fn match_cost(&self) -> Option<f32> {
        self.phrase_slop.map(|_| self.wand.num_terms.max(1) as f32)
    }

    pub(in crate::scalar::inverted) fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let (up_to, upper) = self.wand.compound_shallow_bound(target);
        self.shallow = Some((target, up_to, upper));
        Ok(up_to)
    }

    pub(in crate::scalar::inverted) fn score_upper_bound(&self, up_to: u64) -> Result<f32> {
        let (target, shallow_up_to, upper) = self.shallow.ok_or_else(|| {
            Error::internal("score bound requires advance_shallow on the posting FTS scorer")
        })?;
        if up_to < target || up_to > shallow_up_to {
            return Err(Error::internal(format!(
                "posting FTS score bound up_to={up_to} is outside shallow range [{target}, {shallow_up_to}]"
            )));
        }
        Ok(upper)
    }

    pub(in crate::scalar::inverted) fn set_min_competitive_score(
        &mut self,
        min_score: f32,
    ) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        let floor = min_score * self.wand_factor;
        if floor > self.wand.threshold {
            if self.wand.score_first_and_enabled && self.wand.threshold <= 0.0 && floor > 0.0 {
                self.wand.up_to = None;
                self.wand.invalidate_score_first_and_window();
            }
            self.wand.threshold = floor;
        }
        Ok(())
    }
}

impl<D: WandDocuments> Drop for WandCursor<'_, D> {
    fn drop(&mut self) {
        self.record_metrics();
    }
}

impl<S: Scorer, D: WandDocuments> Wand<'_, S, D> {
    pub(super) fn compound_global_score_upper_bound(&self) -> Option<f32> {
        if self.lead.len() + self.head.len() + self.tail.len() != self.num_terms {
            return None;
        }
        // Grouped expansions score their terms separately, while their union
        // posting stores one aggregate bound whose f32 rounding is not proven
        // conservative for that exact sum.
        if self.lead.iter().any(|posting| posting.has_grouped_terms())
            || self
                .head
                .iter()
                .any(|posting| posting.posting.has_grouped_terms())
            || self
                .tail
                .iter()
                .any(|posting| posting.posting.has_grouped_terms())
        {
            return None;
        }
        let upper = conservative_score_sum(
            self.lead
                .iter()
                .map(|posting| posting.global_upper_bound(&self.scorer))
                .chain(
                    self.head
                        .iter()
                        .map(|posting| posting.posting.global_upper_bound(&self.scorer)),
                )
                .chain(
                    self.tail
                        .iter()
                        .map(|posting| posting.posting.global_upper_bound(&self.scorer)),
                ),
        );
        (upper.is_finite() && upper >= 0.0).then_some(upper)
    }

    pub(super) fn seek(&mut self, target: u64) {
        self.up_to = None;
        self.and_max_score = f32::INFINITY;
        self.and_last_doc = None;
        self.invalidate_score_first_and_window();
        if self.operator == Operator::And {
            // The split belongs to the window cleared above. A group at or past
            // `target` is not moved below, so its other members come up here.
            if self.is_member_split_active {
                #[cfg(test)]
                for posting in &self.lead {
                    posting.count_seek_with_a_split();
                }
                self.end_member_splits();
            }
            for posting in &mut self.lead {
                if posting.doc().is_some_and(|doc| doc.doc_id() < target) {
                    posting.next(target);
                }
            }
            return;
        }

        self.or_next_target = target;
        // Reuse existing `lead` and `head` buffers in place to avoid per-seek
        // Vec + BinaryHeap allocations on compound query advances.
        self.lead
            .extend(self.head.drain().map(|posting| posting.posting));
        self.lead
            .extend(self.tail.drain().map(|posting| posting.posting));
        self.tail_max_score = 0.0;
        for mut posting in self.lead.drain(..) {
            if posting.current_doc_id().is_some_and(|doc| doc < target) {
                posting.next_doc_id(target, true);
            }
            if posting.current_doc_id().is_some() {
                self.head.push(HeadPosting::new(posting));
            }
        }
    }

    pub(super) fn compound_shallow_bound(&mut self, target: u64) -> (u64, f32) {
        if self.operator == Operator::Or {
            // `update_max_scores` probes `head` entries at their own `doc_id`,
            // which can end before `target` (violating `advance_shallow(target) >= target`
            // for wrappers such as `RowAddressScorer`) and would advance `lead`
            // block anchors ahead of the current document. Fall back to the
            // conservative global bound without mutating cursor state.
            if self.head_doc().is_some_and(|doc| doc < target)
                || self
                    .lead
                    .iter()
                    .any(|posting| posting.current_doc_id().is_some_and(|doc| doc < target))
                || (target > u32::MAX as u64
                    && self
                        .tail
                        .iter()
                        .any(|posting| posting.posting.is_compressed()))
            {
                let upper = self
                    .compound_global_score_upper_bound()
                    .unwrap_or(f32::INFINITY);
                return (TERMINATED_DOC_ID, upper);
            }
            self.update_max_scores(target);
            return (
                self.up_to.unwrap_or(TERMINATED_DOC_ID),
                conservative_score_sum(
                    self.lead
                        .iter()
                        .map(|posting| posting.window_max_score(self.up_to, &self.scorer))
                        .chain(self.head.iter().map(|posting| {
                            posting.posting.window_max_score(self.up_to, &self.scorer)
                        }))
                        .chain(self.tail.iter().map(|posting| posting.upper_bound)),
                ),
            );
        }

        if target > u32::MAX as u64 && self.lead.iter().any(|posting| posting.is_compressed()) {
            return (TERMINATED_DOC_ID, 0.0);
        }

        let saved_block_indices = self.score_first_and_enabled.then(|| {
            self.lead
                .iter()
                .map(|posting| posting.block_idx)
                .collect::<SmallVec<[usize; 8]>>()
        });
        let mut up_to = TERMINATED_DOC_ID;
        for posting in &mut self.lead {
            posting.shallow_next(target);
            up_to = up_to.min(Self::posting_block_up_to(posting, target));
        }
        let upper = conservative_score_sum(
            self.lead
                .iter()
                .map(|posting| posting.block_max_score(&self.scorer)),
        );
        if let Some(saved_block_indices) = saved_block_indices {
            // The returned bound is immutable. Restore the internal shallow
            // anchors so an external probe cannot steer exact iteration or
            // discard a still-valid score-first window.
            for (posting, block_idx) in self.lead.iter_mut().zip(saved_block_indices) {
                posting.block_idx = block_idx;
            }
        }
        (up_to, upper)
    }
}
