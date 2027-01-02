// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Batch scoring for one distinct required posting and up to three optional clauses.

use std::ops::ControlFlow;

use lance_core::Result;
use lance_core::utils::tokio::CpuCancellation;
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

pub(in crate::scalar::inverted) const MAX_OPTIONAL_TERMS: usize = 3;

/// Each SHOULD refers to the required term (zero) or a distinct optional
/// posting (one-based). Keep logical order for both bounds and exact sums.
#[derive(Clone, Copy)]
pub(in crate::scalar::inverted) struct Layout {
    required: u8,
    slots: [u8; MAX_OPTIONAL_TERMS],
    len: u8,
    sources: u8,
}

impl Layout {
    pub(in crate::scalar::inverted) fn new(required: usize) -> Self {
        Self {
            required: required as u8,
            slots: [0; MAX_OPTIONAL_TERMS],
            len: 0,
            sources: 0,
        }
    }

    pub(in crate::scalar::inverted) fn push_new(&mut self) {
        self.sources |= 1 << self.len;
        self.slots[self.len as usize] = self.sources.count_ones() as u8;
        self.len += 1;
    }

    pub(in crate::scalar::inverted) fn push_repeat(&mut self, previous: usize) {
        self.slots[self.len as usize] = self.slots[previous];
        self.len += 1;
    }

    pub(in crate::scalar::inverted) fn push_required(&mut self) {
        self.len += 1;
    }

    pub(in crate::scalar::inverted) fn is_source(self, index: usize) -> bool {
        self.sources & (1 << index) != 0
    }

    pub(in crate::scalar::inverted) fn shared(self) -> bool {
        self.required > 1 || self.sources.count_ones() != u32::from(self.len)
    }

    // Do not regroup equal terms or multiply weights. The two subtotals
    // must round exactly as they do in the Boolean scorer. A missing term
    // contributes zero. Bounds follow the same tree with outward rounding.
    #[inline]
    fn sum<const BOUND: bool>(self, values: [f32; MAX_OPTIONAL_TERMS + 1]) -> f32 {
        let add = |a: f32, b: f32| if BOUND { next_up_f32(a + b) } else { a + b };
        let mut required = values[0];
        for _ in 1..self.required {
            required = add(required, values[0]);
        }
        let mut optional = 0.0;
        for &slot in &self.slots[..self.len as usize] {
            optional = add(optional, values[slot as usize]);
        }
        add(required, optional)
    }
}

pub(in crate::scalar::inverted) fn eligible_required_cost<'a>(
    mut leaves: impl DoubleEndedIterator<Item = &'a [PostingIterator]> + ExactSizeIterator,
    layout: Layout,
) -> Option<usize> {
    if leaves.len() != usize::from(layout.required + layout.len) {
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
    for (index, postings) in leaves.enumerate() {
        let [posting] = postings else {
            return None;
        };
        if !posting.is_compressed() || posting.has_grouped_terms() {
            return None;
        }
        if !layout.is_source(index) {
            continue;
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
    // If a SHOULD repeats MUST, their union already covers all required
    // hits. Otherwise count each optional posting only once.
    (layout.slots[..layout.len as usize].contains(&0)
        || required_cost <= optional_cost.saturating_mul(2))
    .then_some(required_cost)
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

pub(in crate::scalar::inverted) fn score<'a, const SHARED: bool, D: WandDocuments>(
    layout: Layout,
    documents: &D,
    (required, required_scorer): Term<'a>,
    optional: impl Iterator<Item = Term<'a>>,
    metrics: &dyn MetricsCollector,
    floor: impl Fn() -> f32,
    mut collect: impl FnMut(u64, f32) -> Result<ControlFlow<()>>,
) -> Result<ControlFlow<()>> {
    let mut optional = optional
        .map(|(posting, scorer)| (posting, scorer, None))
        .collect::<SmallVec<[_; MAX_OPTIONAL_TERMS]>>();
    debug_assert_eq!(optional.len(), layout.sources.count_ones() as usize);

    // A dense optional might have hundreds of blocks per required
    // block. Keep the full forward batch in that case, even when only
    // one optional is active. A global bound is safe across blocks.
    // A small difference in document frequency should not force an
    // otherwise comparable list onto global bounds. Budget up to two
    // optional blocks per required block on average, per source.
    let split_windows = SHARED
        && optional
            .iter()
            .all(|(p, _, _)| p.cost() <= required.cost().saturating_mul(2));
    let mut entries = Vec::with_capacity(MAX_POSTING_BLOCK_SIZE);
    let mut targets = Vec::with_capacity(MAX_POSTING_BLOCK_SIZE);
    let mut frequencies = [[0; MAX_POSTING_BLOCK_SIZE]; MAX_OPTIONAL_TERMS];
    let mut comparisons = 0;

    let cancellation = CpuCancellation::current();
    while let Some(start) = required.current_doc_id() {
        cancellation.check()?;
        let block_end = required.block_end_doc();
        let mut end = block_end;
        let required_bound = required.block_max_score(required_scorer);
        let mut bounds = [0.0; MAX_OPTIONAL_TERMS + 1];
        bounds[0] = required_bound;
        let base_upper = if SHARED {
            layout.sum::<true>(bounds)
        } else {
            required_bound
        };
        let mut optional_bound = 0.0;
        let mut active = 0u8;
        let mut covered = 0u8;
        for (index, (posting, scorer, global)) in optional.iter_mut().enumerate() {
            if posting.current_doc_id().is_some_and(|doc| doc < start) {
                posting.next_doc_id(start, true);
            }
            if posting.current_doc_id().is_some_and(|doc| doc <= end) {
                // Repeated clauses can amplify a loose global bound. Cut
                // their window at the first block end so each physical
                // posting contributes its local bound and at most one block.
                let optional_end = posting.block_end_doc();
                if split_windows {
                    end = end.min(optional_end);
                }
                active |= 1 << index;
                let upper = if end <= optional_end {
                    covered |= 1 << index;
                    posting.block_max_score(*scorer)
                } else {
                    *global.get_or_insert_with(|| posting.global_upper_bound(*scorer))
                };
                bounds[index + 1] = upper;
                if !SHARED {
                    optional_bound = next_up_f32(optional_bound + upper);
                }
            }
        }
        let upper = if SHARED {
            layout.sum::<true>(bounds)
        } else {
            next_up_f32(required_bound + optional_bound)
        };
        let advance = |posting: &mut PostingIterator| {
            if SHARED && end < block_end {
                posting.next_doc_id(end + 1, true);
            } else {
                posting.skip_current_block();
            }
        };
        let min_score = floor();
        if upper < min_score {
            advance(required);
            continue;
        }

        let driver = if (!SHARED || split_windows) && base_upper < min_score {
            necessary_driver(
                active,
                covered,
                min_score,
                |omit| {
                    if SHARED {
                        // Exclude every occurrence of this source. Copies of
                        // MUST are guaranteed and stay in the base score.
                        let mut remaining = bounds;
                        remaining[omit + 1] = 0.0;
                        return layout.sum::<true>(remaining);
                    }
                    // Recompute in query order. Subtracting from a rounded sum
                    // is not a conservative upper bound on the remaining terms.
                    let mut rest = 0.0;
                    for (i, &bound) in bounds[1..].iter().enumerate().take(optional.len()) {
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
                advance(required);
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
            // The physical sources are fixed for this partition. Unused rows
            // stay zero, so a single OR can test for any optional hit without
            // branching on the number or order of the sources.
            if base_upper < min_score
                && frequencies.iter().fold(0, |hits, row| hits | row[index]) == 0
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
            if SHARED {
                let mut values = [0.0; MAX_OPTIONAL_TERMS + 1];
                values[0] = score;
                for (source, ((posting, scorer, _), freqs)) in
                    optional.iter().zip(&frequencies).enumerate()
                {
                    let freq = freqs[index];
                    if freq != 0 {
                        values[source + 1] = posting.score(*scorer, freq, length);
                    }
                }
                score = layout.sum::<false>(values);
            } else {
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
    use super::{Layout, necessary_driver};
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

    #[test]
    fn shared_values_keep_boolean_subtotals_and_occurrence_order() {
        let mut layout = Layout::new(1);
        layout.push_new();
        layout.push_required();
        let values = [1.0, 16_777_216.0, 0.0, 0.0];
        // 1 + (2^24 + 1) rounds differently from (1 + 1) + 2^24.
        assert_eq!(layout.sum::<false>(values), values[1]);
        assert!(layout.sum::<true>(values) >= layout.sum::<false>(values));
        layout.push_repeat(0);
        assert_eq!(layout.sum::<false>(values), 33_554_432.0);
        assert!(layout.sum::<true>(values) >= layout.sum::<false>(values));
    }
}
