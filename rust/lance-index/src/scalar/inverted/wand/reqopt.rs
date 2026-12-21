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
    pub(in crate::scalar::inverted) static MULTI_REVERSED_BATCH: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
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

// A covered posting can supply the whole batch, but only if the
// remaining terms cannot compete without it. Cost chooses among proven
// drivers and never decides whether a document can be skipped.
fn necessary_driver(
    active: u8,
    mut covered: u8,
    floor: f32,
    mut upper_without: impl FnMut(usize) -> f32,
    mut cost: impl FnMut(usize) -> usize,
) -> Option<usize> {
    if active.is_power_of_two() {
        return (covered != 0).then(|| active.trailing_zeros() as usize);
    }
    let mut best = None;
    while covered != 0 {
        let i = covered.trailing_zeros() as usize;
        covered &= covered - 1;
        if upper_without(i) < floor && best.is_none_or(|j| cost(i) < cost(j)) {
            best = Some(i);
        }
    }
    best
}

// A reverse probe can land in a gap in MUST. Compact before joining
// other optional lists, so even a second hit cannot admit that document.
fn intersect_required(
    required: &mut PostingIterator,
    entries: &mut Vec<(u64, u32)>,
    targets: &mut Vec<u64>,
    driver_freqs: &mut [u32],
) {
    required.merge_optional_freqs(targets, &mut driver_freqs[..targets.len()]);
    let mut kept = 0;
    for i in 0..entries.len() {
        let required_freq = driver_freqs[i];
        if required_freq != 0 {
            let (doc, freq) = entries[i];
            entries[kept] = (doc, required_freq);
            targets[kept] = doc;
            driver_freqs[kept] = freq;
            kept += 1;
        }
    }
    entries.truncate(kept);
    targets.truncate(kept);
}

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
        let mut bounds = [0.0; 3];
        let mut optional_bound = 0.0;
        let mut active = 0u8;
        let mut covered = 0u8;
        for (index, (posting, scorer, global)) in optional.iter_mut().enumerate() {
            if posting.current_doc_id().is_some_and(|doc| doc < start) {
                posting.next_doc_id(start, true);
            }
            if posting.current_doc_id().is_some_and(|doc| doc <= end) {
                // Keep a full required block as the batch even if a dense
                // optional posting spans many blocks within it.
                active |= 1 << index;
                let upper = if end <= posting.block_end_doc() {
                    covered |= 1 << index;
                    posting.block_max_score(*scorer)
                } else {
                    *global.get_or_insert_with(|| posting.global_upper_bound(*scorer))
                };
                bounds[index] = upper;
                optional_bound = next_up_f32(optional_bound + upper);
            }
        }
        let upper = next_up_f32(required_bound + optional_bound);
        let min_score = floor();
        if upper < min_score {
            required.skip_current_block();
            continue;
        }

        let driver = if required_bound < min_score {
            necessary_driver(
                active,
                covered,
                min_score,
                |omit| {
                    // Recompute in query order. Subtracting from a rounded sum
                    // is not a conservative upper bound on the remaining terms.
                    let mut rest = 0.0;
                    for (i, &bound) in bounds.iter().enumerate().take(optional.len()) {
                        if i != omit && active & (1 << i) != 0 {
                            rest = next_up_f32(rest + bound);
                        }
                    }
                    next_up_f32(required_bound + rest)
                },
                |i| optional[i].0.cost(),
            )
        } else {
            None
        };

        if let Some(index) = driver {
            #[cfg(test)]
            {
                REVERSED_BATCH.set(true);
                if !active.is_power_of_two() {
                    MULTI_REVERSED_BATCH.set(true);
                }
            }
            optional[index]
                .0
                .take_docs_one_block_upto(end, &mut entries);
        } else {
            required.take_docs_one_block_upto(end, &mut entries);
        }
        targets.clear();
        targets.extend(entries.iter().map(|&(doc, _)| doc));
        if let Some(index) = driver {
            intersect_required(
                required,
                &mut entries,
                &mut targets,
                &mut frequencies[index],
            );
            // A seek during the merge may already have left this window.
            if required.current_doc_id().is_some_and(|doc| doc <= end) {
                required.skip_current_block();
            }
        }
        for (i, ((posting, _, _), out)) in optional.iter_mut().zip(&mut frequencies).enumerate() {
            if driver != Some(i) {
                let out = &mut out[..targets.len()];
                if active & (1 << i) == 0 {
                    out.fill(0);
                } else {
                    posting.merge_optional_freqs(&targets, out);
                }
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

#[cfg(test)]
mod tests {
    use super::necessary_driver;

    #[test]
    fn only_strictly_necessary_covered_lists_can_drive() {
        let choose = |covered, without: [f32; 3]| {
            necessary_driver(0b111, covered, 10.0, |i| without[i], |i| [12, 2, 7][i])
        };
        assert_eq!(choose(0b111, [10.0, 11.0, 10.0]), None);
        assert_eq!(choose(0b101, [10.0, 9.0, 11.0]), None);
        assert_eq!(choose(0b111, [9.0, 10.0, 8.0]), Some(2));
        assert_eq!(choose(0b111, [9.0, 8.0, 7.0]), Some(1));
    }
}
