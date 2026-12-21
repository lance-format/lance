// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Batch scoring for one required posting and two or three optional postings.

use std::ops::ControlFlow;

use lance_core::Result;
use smallvec::SmallVec;

use crate::metrics::MetricsCollector;
use crate::scalar::inverted::encoding::MAX_POSTING_BLOCK_SIZE;
use crate::scalar::inverted::scorer::MemBM25Scorer;
use crate::scalar::inverted::tokenizer::VALID_BLOCK_SIZES;

use super::bounds::next_up_f32;
use super::{PostingIterator, WandDocuments};

#[cfg(test)]
thread_local! {
    pub(in crate::scalar::inverted) static REVERSED_BATCH: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

pub(in crate::scalar::inverted) fn eligible_required_cost<'a>(
    mut leaves: impl DoubleEndedIterator<Item = &'a [PostingIterator]> + ExactSizeIterator,
) -> Option<usize> {
    if !matches!(leaves.len(), 3 | 4) {
        return None;
    }
    let Some([required]) = leaves.next_back() else {
        return None;
    };
    if !required.is_compressed() || required.has_grouped_terms() {
        return None;
    }
    let required_cost = required.cost();
    let min_optional_cost = required_cost.div_ceil(VALID_BLOCK_SIZES[0]);
    let mut optional_cost = 0usize;
    for postings in leaves {
        let [posting] = postings else {
            return None;
        };
        if !posting.is_compressed() || posting.has_grouped_terms() {
            return None;
        }
        let cost = posting.cost();
        // A SHOULD averaging fewer than one hit per smallest MUST block
        // can keep many windows competitive with a loose upper bound. The
        // scalar cursor can instead seek to its sparse hits.
        if cost < min_optional_cost {
            return None;
        }
        optional_cost = optional_cost.saturating_add(cost);
    }
    // Scalar ReqOpt can seek among sparse SHOULD hits after raising the floor.
    (required_cost <= optional_cost.saturating_mul(2)).then_some(required_cost)
}

type Term<'a> = (&'a mut PostingIterator, &'a MemBM25Scorer);

pub(in crate::scalar::inverted) fn score<'a, D: WandDocuments>(
    documents: &D,
    (required, required_scorer): Term<'a>,
    optional: impl Iterator<Item = Term<'a>>,
    metrics: &dyn MetricsCollector,
    floor: impl Fn() -> f32,
    mut collect: impl FnMut(u64, f32) -> Result<ControlFlow<()>>,
) -> Result<ControlFlow<()>> {
    let mut optional = optional
        .map(|(posting, scorer)| (posting, scorer, None))
        .collect::<SmallVec<[_; 3]>>();
    debug_assert!(matches!(optional.len(), 2 | 3));

    let mut entries = Vec::with_capacity(MAX_POSTING_BLOCK_SIZE);
    let mut targets = Vec::with_capacity(MAX_POSTING_BLOCK_SIZE);
    let mut frequencies = [[0; MAX_POSTING_BLOCK_SIZE]; 3];
    let mut comparisons = 0;

    while let Some(start) = required.current_doc_id() {
        let end = required.block_end_doc();
        let required_bound = required.block_max_score(required_scorer);
        let mut optional_bound = 0.0;
        let mut active = 0u8;
        let mut covers_end = false;
        for (index, (posting, scorer, global)) in optional.iter_mut().enumerate() {
            if posting.current_doc_id().is_some_and(|doc| doc < start) {
                posting.next_doc_id(start, true);
            }
            if posting.current_doc_id().is_some_and(|doc| doc <= end) {
                // Keep a full required block as the batch even if a dense
                // optional posting spans many blocks within it.
                active |= 1 << index;
                covers_end = end <= posting.block_end_doc();
                let upper = if covers_end {
                    posting.block_max_score(*scorer)
                } else {
                    *global.get_or_insert_with(|| posting.global_upper_bound(*scorer))
                };
                optional_bound = next_up_f32(optional_bound + upper);
            }
        }
        let upper = next_up_f32(required_bound + optional_bound);
        let min_score = floor();
        if upper < min_score {
            required.skip_current_block();
            continue;
        }

        if required_bound < min_score && covers_end && active.is_power_of_two() {
            #[cfg(test)]
            REVERSED_BATCH.set(true);
            // A hit on the only active SHOULD is necessary in this interval.
            // With exactly one active SHOULD, covers_end refers to that posting.
            // Its current block supplies every candidate for the MUST to check.
            let index = active.trailing_zeros() as usize;
            optional[index]
                .0
                .take_docs_one_block_upto(end, &mut entries);
            targets.clear();
            targets.extend(entries.iter().map(|&(doc, _)| doc));
            let count = targets.len();
            let matched = &mut frequencies[index][..count];
            required.merge_optional_freqs(&targets, matched);
            // Clear the SHOULD frequency on a MUST miss. The shared floor can
            // only rise, so required_bound stays below it and the scoring loop
            // skips candidates with all SHOULD frequencies cleared.
            for ((_, freq), matched) in entries.iter_mut().zip(matched) {
                std::mem::swap(freq, matched);
                if *freq == 0 {
                    *matched = 0;
                }
            }
            for (other, out) in frequencies[..optional.len()].iter_mut().enumerate() {
                if other != index {
                    out[..count].fill(0);
                }
            }
            // A seek during the merge may already have left this block.
            if required.current_doc_id().is_some_and(|doc| doc <= end) {
                required.skip_current_block();
            }
        } else {
            required.take_docs_one_block_upto(end, &mut entries);
            targets.clear();
            targets.extend(entries.iter().map(|&(doc, _)| doc));
            let count = targets.len();
            for ((posting, _, _), out) in optional.iter_mut().zip(&mut frequencies) {
                posting.merge_optional_freqs(&targets, &mut out[..count]);
            }
        }
        for (index, &(doc, required_freq)) in entries.iter().enumerate() {
            let min_score = floor();
            if upper < min_score {
                break;
            }
            if required_bound < min_score
                && frequencies[..optional.len()]
                    .iter()
                    .all(|freqs| freqs[index] == 0)
            {
                continue;
            }
            let doc_id = doc as u32;
            let Some(key) = documents.document_key_for_doc_id(doc_id) else {
                continue;
            };
            comparisons += 1;
            let length = documents.scoring_num_tokens(doc_id);
            let mut score = 0.0 + required.score(required_scorer, required_freq, length);
            let mut optional_score = 0.0;
            let mut matched = false;
            for ((posting, scorer, _), freqs) in optional.iter().zip(&frequencies) {
                let freq = freqs[index];
                if freq != 0 {
                    matched = true;
                    optional_score += posting.score(*scorer, freq, length);
                }
            }
            if matched {
                score += optional_score;
            }
            if collect(key, score)?.is_break() {
                metrics.record_comparisons(comparisons);
                return Ok(ControlFlow::Break(()));
            }
        }
    }

    metrics.record_comparisons(comparisons);
    Ok(ControlFlow::Continue(()))
}
