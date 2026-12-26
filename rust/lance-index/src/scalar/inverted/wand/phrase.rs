// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Phrase confirmation: exact and sloppy position checks over lead postings.

#[cfg(test)]
use std::cell::Cell;
use std::collections::HashMap;

use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::{Error, Result};
use smallvec::SmallVec;

use crate::scalar::inverted::document_tokenizer::LanceTokenizer;
use crate::scalar::inverted::query::Tokens;
use crate::scalar::inverted::scorer::Scorer;
use crate::scalar::inverted::search_memory::{FtsSearchMemory, reserve_bytes};

use super::Wand;
use super::doc_source::WandDocuments;
use super::posting::{PackedDeltaSeek, PositionCursor, PositionValues, PostingIterator};

impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    fn current_doc_postings(&self) -> Vec<&PostingIterator> {
        if !self.lead.is_empty() {
            return self.lead.iter().map(|posting| posting.as_ref()).collect();
        }

        let Some(target) = self.head_doc() else {
            return Vec::new();
        };
        self.head
            .iter()
            .filter(|posting| posting.doc_id() == target)
            .map(|posting| posting.posting.as_ref())
            .collect()
    }

    pub(super) fn check_positions(&self, slop: u32) -> Result<bool> {
        self.check_positions_with_seeks(slop, None)
    }

    /// Phrase confirmation. `seeks` is aligned with `lead` when a shared or
    /// wide-window caller already copied PackedDelta ranges; `None` is the
    /// original no-seek path.
    pub(super) fn check_positions_with_seeks(
        &self,
        slop: u32,
        seeks: Option<&[Option<PackedDeltaSeek>]>,
    ) -> Result<bool> {
        #[cfg(test)]
        {
            self.phrase_position_checks
                .set(self.phrase_position_checks.get() + 1);
        }
        if slop == 0 {
            if seeks.is_some() {
                return self.exact_lead_positions_match(seeks);
            }
            return self.check_exact_positions();
        }

        let slop = i64::from(slop);
        let postings = if seeks.is_some() {
            self.lead.iter().map(|posting| posting.as_ref()).collect()
        } else {
            self.current_doc_postings()
        };
        let scratch = self.memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            scratch.as_ref(),
            postings.capacity() * size_of::<&PostingIterator>()
                + postings.len() * size_of::<PositionCursor<'_>>(),
        )?;
        let mut position_iters = postings
            .into_iter()
            .enumerate()
            .map(|(index, posting)| {
                posting.position_cursor_with_seek(
                    seeks.and_then(|seeks| seeks.get(index).copied().flatten()),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if position_iters.len() < 2 {
            return Ok(position_iters
                .first()
                .is_some_and(|cursor| cursor.len() > 0));
        }
        position_iters.sort_unstable_by_key(|iter| iter.position_in_query);
        Ok(sloppy_phrase_positions_match(&mut position_iters, slop))
    }

    /// Exact-phrase check for the bulk conjunction path, where every clause
    /// is a parked `lead` iterator. Semantically identical to
    /// [`Self::check_exact_positions`].
    pub(super) fn check_exact_positions_bulk(&self) -> Result<bool> {
        self.check_exact_positions_bulk_with_seeks(None)
    }

    /// Exact-phrase check that may use PackedDelta seeks copied for this call.
    /// `seeks` is aligned with `lead` when present.
    pub(super) fn check_exact_positions_bulk_with_seeks(
        &self,
        seeks: Option<&[Option<PackedDeltaSeek>]>,
    ) -> Result<bool> {
        #[cfg(test)]
        {
            self.phrase_position_checks
                .set(self.phrase_position_checks.get() + 1);
        }
        self.exact_lead_positions_match(seeks)
    }

    fn exact_lead_positions_match(
        &self,
        seeks: Option<&[Option<PackedDeltaSeek>]>,
    ) -> Result<bool> {
        let scratch = self.memory.map(FtsSearchMemory::reservation);
        exact_phrase_positions_match(
            self.lead.len(),
            scratch.as_ref(),
            |index| self.lead[index].doc_frequency().unwrap_or(u32::MAX),
            |index| {
                self.lead[index].position_cursor_with_seek(
                    seeks.and_then(|seeks| seeks.get(index).copied().flatten()),
                )
            },
        )
    }

    pub(super) fn check_exact_positions(&self) -> Result<bool> {
        let postings = self.current_doc_postings();
        let scratch = self.memory.map(FtsSearchMemory::reservation);
        reserve_bytes(
            scratch.as_ref(),
            postings.capacity() * size_of::<&PostingIterator>(),
        )?;
        exact_phrase_positions_match(
            postings.len(),
            scratch.as_ref(),
            |index| postings[index].doc_frequency().unwrap_or(u32::MAX),
            |index| postings[index].position_cursor(),
        )
    }
}

/// The sloppy-phrase check over clause cursors sorted by query position.
///
/// Adjacent relative positions must satisfy `left <= right <= left + slop`.
/// Only the cursor that is too early advances, so a valid prefix may still
/// match a later occurrence of the next term. Shared by
/// [`Wand::check_positions`] and [`PhraseTextMatcher`], so a phrase confirmed
/// on text follows the positional index's semantics.
fn sloppy_phrase_positions_match(position_iters: &mut [PositionCursor<'_>], slop: i64) -> bool {
    let mut i = 0;
    while i + 1 < position_iters.len() {
        let (Some(left), Some(right)) = (
            position_iters[i].relative_position(),
            position_iters[i + 1].relative_position(),
        ) else {
            return false;
        };

        if right < left {
            position_iters[i + 1].advance_to_relative(left);
        } else if right > left + slop {
            position_iters[i].advance_to_relative(right - slop);
            // Moving the left cursor can invalidate the preceding pair.
            i = i.saturating_sub(1);
        } else {
            i += 1;
        }
    }
    true
}

/// Phrase membership decided from a document's text instead of stored positions.
///
/// The text is tokenized the way
/// [`InvertedIndexBuilder`](crate::scalar::inverted::InvertedIndexBuilder)
/// records positions, with the tokenizer of the segment's own parameters, and
/// the clauses' positions go through the same exact and sloppy checks a
/// positional segment runs. Query tokens at one query position (an identifier
/// and its subwords) form one clause, as in an indexed phrase search. This lets
/// a phrase on a segment built without positions be confirmed on the text of
/// the candidates its conjunction returns, with the positional index's answer.
#[derive(Debug, Clone)]
pub struct PhraseTextMatcher {
    /// Query position of each clause, ascending.
    clause_positions: Vec<u32>,
    /// The clauses each query token belongs to.
    token_clauses: HashMap<String, SmallVec<[usize; 2]>>,
    slop: u32,
}

impl PhraseTextMatcher {
    /// Build the matcher for phrase `tokens` (query tokens with their query
    /// positions) and `slop`.
    pub fn new(tokens: &Tokens, slop: u32) -> Self {
        let mut order = (0..tokens.len()).collect::<Vec<_>>();
        order.sort_by_key(|&index| tokens.position(index));
        let mut clause_positions = Vec::with_capacity(tokens.len());
        let mut token_clauses: HashMap<String, SmallVec<[usize; 2]>> =
            HashMap::with_capacity(tokens.len());
        for index in order {
            let position = tokens.position(index);
            if clause_positions.last() != Some(&position) {
                clause_positions.push(position);
            }
            let clause = clause_positions.len() - 1;
            let clauses = token_clauses
                .entry(tokens.get_token(index).to_owned())
                .or_default();
            if !clauses.contains(&clause) {
                clauses.push(clause);
            }
        }
        Self {
            clause_positions,
            token_clauses,
            slop,
        }
    }

    /// Whether `text`, tokenized by `tokenizer` as one indexed document, holds
    /// the phrase. `tokenizer` must be the one the segment was built with.
    pub fn matches(&self, tokenizer: &mut dyn LanceTokenizer, text: &str) -> Result<bool> {
        let mut positions = vec![Vec::new(); self.clause_positions.len()];
        let mut overflow = None;
        tokenizer.for_each_doc_token(text, &mut |token| {
            let Some(clauses) = self.token_clauses.get(token.text.as_str()) else {
                return true;
            };
            let Ok(position) = u32::try_from(token.position) else {
                overflow = Some(token.position);
                return false;
            };
            for &clause in clauses {
                positions[clause].push(position);
            }
            true
        });
        if let Some(position) = overflow {
            return Err(Error::invalid_input(format!(
                "token position {position} of a phrase candidate exceeds u32::MAX"
            )));
        }
        if positions.is_empty() || positions.iter().any(Vec::is_empty) {
            return Ok(false);
        }
        // Members of one clause interleave; a stored clause is merged the same way.
        positions
            .iter_mut()
            .for_each(|clause| clause.sort_unstable());
        if self.slop == 0 {
            let frequencies = positions
                .iter()
                .map(|clause| u32::try_from(clause.len()).unwrap_or(u32::MAX))
                .collect::<Vec<_>>();
            return exact_phrase_positions_match(
                positions.len(),
                None,
                |index| frequencies[index],
                |index| Ok(self.cursor(index, std::mem::take(&mut positions[index]))),
            );
        }
        let mut cursors = positions
            .into_iter()
            .enumerate()
            .map(|(index, clause)| self.cursor(index, clause))
            .collect::<Vec<_>>();
        Ok(sloppy_phrase_positions_match(
            &mut cursors,
            i64::from(self.slop),
        ))
    }

    fn cursor(&self, clause: usize, positions: Vec<u32>) -> PositionCursor<'static> {
        PositionCursor::new(
            PositionValues::Owned(positions),
            self.clause_positions[clause],
        )
    }
}

/// Decode exact-phrase position lists in current-doc frequency order.
///
/// Term frequency equals the position count, so a stopword on this document
/// is decoded last. If the two rarest lists share no phrase base, the rest
/// (typically `"the"` / `"of"`) are never unpacked.
fn exact_phrase_positions_match<'a>(
    num_clauses: usize,
    memory: Option<&MemoryReservation>,
    frequency: impl Fn(usize) -> u32,
    decode: impl FnMut(usize) -> Result<PositionCursor<'a>>,
) -> Result<bool> {
    const MAX_INLINE_CLAUSES: usize = 16;
    if num_clauses == 0 {
        return Ok(false);
    }
    if num_clauses > MAX_INLINE_CLAUSES {
        reserve_bytes(
            memory,
            num_clauses
                * (size_of::<(u32, usize)>()
                    + size_of::<usize>()
                    + size_of::<Option<PositionCursor<'_>>>()),
        )?;
        let mut keyed: Vec<(u32, usize)> = (0..num_clauses)
            .map(|index| (frequency(index), index))
            .collect();
        keyed.sort_unstable();
        let order: Vec<usize> = keyed.into_iter().map(|(_, index)| index).collect();
        let mut cursors: Vec<Option<PositionCursor<'a>>> = (0..num_clauses).map(|_| None).collect();
        return exact_phrase_scan(&order, &mut cursors, decode);
    }
    const {
        assert!(MAX_INLINE_CLAUSES <= 256);
    }
    // Prefetch each clause's frequency once into a packed `u64` (`freq << 8 | index`)
    // so small-slice sorting uses primitive integer comparisons in registers rather
    // than re-reading `PostingIterator` state on every comparator call.
    let mut keyed = [0u64; MAX_INLINE_CLAUSES];
    for (index, slot) in keyed.iter_mut().enumerate().take(num_clauses) {
        *slot = (u64::from(frequency(index)) << 8) | (index as u64);
    }
    keyed[..num_clauses].sort_unstable();
    let mut order = [0usize; MAX_INLINE_CLAUSES];
    for (dst, &packed) in order.iter_mut().zip(&keyed[..num_clauses]) {
        *dst = (packed & 0xff) as usize;
    }
    let mut cursors: [Option<PositionCursor<'a>>; MAX_INLINE_CLAUSES] =
        std::array::from_fn(|_| None);
    exact_phrase_scan(&order[..num_clauses], &mut cursors, decode)
}

fn exact_phrase_scan<'a>(
    order: &[usize],
    cursors: &mut [Option<PositionCursor<'a>>],
    mut decode: impl FnMut(usize) -> Result<PositionCursor<'a>>,
) -> Result<bool> {
    let num_clauses = order.len();
    if num_clauses == 0 {
        return Ok(false);
    }
    let rarest = order[0];
    cursors[rarest] = Some(decode(rarest)?);
    let (n_pos, anchor_offset) = {
        let cursor = cursors[rarest]
            .as_ref()
            .expect("rarest clause cursor was just populated");
        (cursor.len(), cursor.position_in_query)
    };
    if num_clauses == 1 {
        return Ok(n_pos > 0);
    }

    // Every clause's target is `anchor_position - anchor_offset + query_offset`,
    // which is strictly increasing in the anchor. Two consequences the loop
    // below exploits:
    //
    //   * a follower is never searched from the start. Each cursor keeps its own
    //     index and only moves forward, so a failed probe leaves it sitting on
    //     the first position above the target - which is also the smallest
    //     position any *later* anchor can align with.
    //   * the anchor can therefore be jumped straight to that position instead
    //     of stepping over every candidate in between. None of them can match:
    //     their targets all land in the gap the follower was just shown to have.
    //
    // Both moves start from the current index and only move forward, so the
    // per-document cost is bounded by the decoded position counts rather than
    // by their product. The jump is taken only when it skips at least one
    // anchor position, which needs no counter, budget or mode switch: the two
    // regimes (far-apart lists vs interleaved lists) separate themselves.
    let mut anchor_idx = 0usize;
    'anchor: while anchor_idx < n_pos {
        #[cfg(test)]
        {
            count_anchor_steps();
        }
        let anchor_position = cursors[rarest]
            .as_ref()
            .expect("rarest clause cursor was just populated")
            .positions
            .as_slice()[anchor_idx];
        let Some(base) = anchor_position.checked_sub(anchor_offset) else {
            anchor_idx += 1;
            continue 'anchor;
        };
        for &index in &order[1..num_clauses] {
            if cursors[index].is_none() {
                cursors[index] = Some(decode(index)?);
            }
            let query_offset = cursors[index]
                .as_ref()
                .expect("phrase clause cursor was just populated")
                .position_in_query;
            let Some(target) = base.checked_add(query_offset) else {
                return Ok(false);
            };
            let Some(position) = cursors[index]
                .as_mut()
                .expect("phrase clause cursor was just populated")
                .advance_to_at_least(target)
            else {
                // No follower position reaches `target`, and every later anchor
                // only raises it, so no remaining base can align either.
                return Ok(false);
            };
            if position == target {
                continue;
            }
            let next_anchor = position
                .saturating_sub(query_offset)
                .saturating_add(anchor_offset);
            anchor_idx = {
                let anchor_positions = cursors[rarest]
                    .as_ref()
                    .expect("rarest clause cursor was just populated")
                    .positions
                    .as_slice();
                // Only pay for the jump when it actually skips something. If the
                // very next anchor position is already below the bound, the jump
                // would land one step ahead anyway, and a plain step gets there
                // without the extra binary search. This is what separates the
                // two regimes: on disjoint lists the first jump crosses the whole
                // anchor, while on interleaved lists every bound lands one
                // position ahead and the scan degrades to stepping.
                match anchor_positions.get(anchor_idx + 1) {
                    Some(&next_position) if next_position < next_anchor => {
                        anchor_idx
                            + anchor_positions[anchor_idx..].partition_point(|&p| p < next_anchor)
                    }
                    _ => anchor_idx + 1,
                }
            };
            continue 'anchor;
        }
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
thread_local! {
    static PHRASE_ANCHOR_STEPS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    // Test-only: counting anchor steps is off unless a test arms it, because the
    // scan loop runs it once per anchor position. Rustdoc does not document
    // macro invocations, so this is a plain comment.
    static COUNT_ANCHOR_STEPS: Cell<bool> = const { Cell::new(false) };
}

/// Armed per test thread: a process-wide flag would let one parallel test that
/// finishes early switch counting off for another still running.
#[cfg(test)]
fn count_anchor_steps() {
    if COUNT_ANCHOR_STEPS.with(|armed| armed.get()) {
        PHRASE_ANCHOR_STEPS.with(|steps| steps.set(steps.get() + 1));
    }
}

/// Anchor positions visited by the last `exact_phrase_scan`. Test-only: it is
/// the only way to assert that the scan skips without a timing threshold.
#[cfg(test)]
fn take_anchor_steps() -> usize {
    PHRASE_ANCHOR_STEPS.with(|steps| steps.replace(0))
}

/// Run an exact-phrase check with anchor-step counting armed.
#[cfg(test)]
pub(super) fn counted_anchor_steps<F: FnOnce() -> bool>(check: F) -> (bool, usize) {
    COUNT_ANCHOR_STEPS.with(|armed| armed.set(true));
    let _ = take_anchor_steps();
    let matched = check();
    let steps = take_anchor_steps();
    COUNT_ANCHOR_STEPS.with(|armed| armed.set(false));
    (matched, steps)
}
