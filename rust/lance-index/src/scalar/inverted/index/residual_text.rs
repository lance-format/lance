// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::{Error, Result};

use super::{
    InvertedIndex,
    flat_search::{phrase_matches_positions_by, query_position_groups},
};
use crate::scalar::inverted::{
    PreparedBm25Query,
    query::Operator,
    scorer::{B, K1, idf},
    search_memory::{FtsSearchMemory, reserve_bytes, reserve_vec, resize_reservation},
    tokenizer::document_tokenizer::LanceTokenizer,
};
use crate::scalar::lance_format::AdmittedBudgetIdentity;

fn overflow() -> Error {
    Error::backpressure("FTS residual document workspace exceeds its size bound")
}

/// The physical tokenizer's query vocabulary, with one slot per distinct term.
#[doc(hidden)]
pub struct AdmittedFtsVocabulary {
    terms: HashMap<String, usize>,
    slots: Vec<usize>,
    budget: AdmittedBudgetIdentity,
    _lease: MemoryReservation,
}

impl AdmittedFtsVocabulary {
    pub fn try_new<'a>(
        terms: impl ExactSizeIterator<Item = &'a str>,
        memory: &Arc<FtsSearchMemory>,
    ) -> Result<Self> {
        let count = terms.len();
        let collected = {
            let probe = memory.reservation();
            let ptr_bytes = count
                .checked_mul(size_of::<&str>())
                .and_then(|bytes| bytes.checked_add(128))
                .ok_or_else(overflow)?;
            reserve_bytes(Some(&probe), ptr_bytes)?;
            let slice = terms.collect::<Vec<_>>();
            if slice.len() != count {
                return Err(Error::invalid_input(
                    "residual FTS vocabulary iterator reported an inaccurate length",
                ));
            }
            let str_bytes = slice.iter().try_fold(0_usize, |acc, term| {
                acc.checked_add(term.len()).ok_or_else(overflow)
            })?;
            let bytes = count
                .checked_mul(8 * (size_of::<(String, usize)>() + 1) + size_of::<usize>())
                .and_then(|bytes| bytes.checked_add(str_bytes))
                .and_then(|bytes| bytes.checked_add(512))
                .ok_or_else(overflow)?;
            let lease = memory.reservation();
            reserve_bytes(Some(&lease), bytes)?;
            (slice, lease)
        };
        let (slice, lease) = collected;
        let mut unique = HashMap::with_capacity(count);
        let mut slots = Vec::with_capacity(count);
        for term in slice {
            let next = unique.len();
            let slot = match unique.get(term) {
                Some(&existing) => existing,
                None => {
                    unique.insert(term.to_owned(), next);
                    next
                }
            };
            slots.push(slot);
        }
        Ok(Self {
            terms: unique,
            slots,
            budget: memory.budget_identity(),
            _lease: lease,
        })
    }

    pub fn unique_len(&self) -> usize {
        self.terms.len()
    }

    pub(crate) fn matches_budget(&self, memory: &FtsSearchMemory) -> bool {
        self.budget.matches(memory)
    }
}

/// Counts and optional phrase positions from one admitted residual document.
#[doc(hidden)]
pub struct AdmittedFtsDocument<'v> {
    vocabulary: &'v AdmittedFtsVocabulary,
    length: u64,
    counts: Vec<u64>,
    positions: Option<Vec<Vec<u32>>>,
    emitted: usize,
    _lease: MemoryReservation,
}

/// Reusable batch-scoped residual document tokenizer and counter under one lease.
#[doc(hidden)]
pub struct AdmittedResidualScanner<'v> {
    vocabulary: &'v AdmittedFtsVocabulary,
    tokenizer: Box<dyn LanceTokenizer>,
    discount_overlaps: bool,
    counts: Vec<u64>,
    positions: Option<Vec<Vec<u32>>>,
    max_text_len: usize,
    _positions_lease: MemoryReservation,
    _text_lease: MemoryReservation,
    _batch_lease: MemoryReservation,
}

/// Borrowed view of one scanned residual document inside [`AdmittedResidualScanner`].
#[doc(hidden)]
pub struct AdmittedResidualDocView<'a, 'v> {
    vocabulary: &'v AdmittedFtsVocabulary,
    length: u64,
    counts: &'a [u64],
    positions: Option<&'a [Vec<u32>]>,
    emitted: usize,
}

impl InvertedIndex {
    /// Admit a batch-scoped residual tokenizer and reusable count/position buffers
    /// so scanning a page avoids cloning `TextAnalyzer` or re-allocating per row.
    #[doc(hidden)]
    pub fn admitted_residual_scanner<'v>(
        &self,
        vocabulary: &'v AdmittedFtsVocabulary,
        phrase: bool,
        memory: &FtsSearchMemory,
    ) -> Result<AdmittedResidualScanner<'v>> {
        self.validate_admitted_row_documents(memory)?;
        if !vocabulary.matches_budget(memory) {
            return Err(Error::invalid_input(
                "residual FTS vocabulary requires the same budget used to open its index",
            ));
        }
        let batch_lease = memory.reservation();
        let term_bytes = size_of::<u64>() + if phrase { size_of::<Vec<u32>>() } else { 0 };
        reserve_bytes(
            Some(&batch_lease),
            vocabulary
                .terms
                .len()
                .checked_mul(term_bytes)
                .ok_or_else(overflow)?,
        )?;
        let (tokenizer, text_lease) = self.admitted_tokenizer("", memory)?;
        let discount_overlaps = tokenizer.discount_overlaps();
        let counts = vec![0; vocabulary.terms.len()];
        let positions = phrase.then(|| vec![Vec::<u32>::new(); vocabulary.terms.len()]);
        Ok(AdmittedResidualScanner {
            vocabulary,
            tokenizer,
            discount_overlaps,
            counts,
            positions,
            max_text_len: 0,
            _positions_lease: memory.reservation(),
            _text_lease: text_lease,
            _batch_lease: batch_lease,
        })
    }

    /// Use the same document analyzer as the native segment, preserving raw
    /// residual document lengths and sharing phrase positions across aliases.
    #[doc(hidden)]
    pub fn count_residual_document_admitted<'v>(
        &self,
        text: &str,
        vocabulary: &'v AdmittedFtsVocabulary,
        phrase: bool,
        memory: &FtsSearchMemory,
    ) -> Result<AdmittedFtsDocument<'v>> {
        self.validate_admitted_row_documents(memory)?;
        if !vocabulary.matches_budget(memory) {
            return Err(Error::invalid_input(
                "residual FTS vocabulary requires the same budget used to open its index",
            ));
        }
        memory.run_cpu_step_hook();
        let document_lease = memory.reservation();
        let term_bytes = size_of::<u64>() + if phrase { size_of::<Vec<u32>>() } else { 0 };
        reserve_bytes(
            Some(&document_lease),
            vocabulary
                .terms
                .len()
                .checked_mul(term_bytes)
                .ok_or_else(overflow)?,
        )?;
        let (mut tokenizer, _tokenizer_lease) = self.admitted_tokenizer(text, memory)?;
        let mut counts = vec![0; vocabulary.terms.len()];
        let mut positions = phrase.then(|| vec![Vec::<u32>::new(); vocabulary.terms.len()]);
        let discount_overlaps = tokenizer.discount_overlaps();
        let mut stream = tokenizer.token_stream_for_doc(text);
        let mut length = 0;
        let mut emitted = 0_usize;
        let mut previous = None;
        while let Some(token) = stream.try_next().map_err(Error::invalid_input)? {
            emitted = emitted.checked_add(1).ok_or_else(overflow)?;
            if !discount_overlaps || previous != Some(token.position) {
                length += 1;
            }
            previous = Some(token.position);
            if let Some(&term) = vocabulary.terms.get(token.text.as_str()) {
                counts[term] += 1;
                if let Some(positions) = positions.as_mut() {
                    let position = u32::try_from(token.position).map_err(|_| overflow())?;
                    reserve_vec(&mut positions[term], 1, Some(&document_lease))?;
                    positions[term].push(position);
                }
            }
        }
        Ok(AdmittedFtsDocument {
            vocabulary,
            length,
            counts,
            positions,
            emitted,
            _lease: document_lease,
        })
    }
}

impl<'v> AdmittedResidualScanner<'v> {
    pub fn scan_document<'a>(
        &'a mut self,
        text: &str,
        memory: &FtsSearchMemory,
    ) -> Result<AdmittedResidualDocView<'a, 'v>> {
        if !self.vocabulary.matches_budget(memory) {
            return Err(Error::invalid_input(
                "residual FTS vocabulary requires the same budget used to open its index",
            ));
        }
        memory.run_cpu_step_hook();
        if text.len() > self.max_text_len {
            let bytes = text
                .len()
                .checked_mul(512)
                .and_then(|bytes| bytes.checked_add(32 * 1024))
                .ok_or_else(overflow)?;
            resize_reservation(Some(&self._text_lease), bytes)?;
            self.max_text_len = text.len();
        }
        self.counts.fill(0);
        if let Some(positions) = self.positions.as_mut() {
            for term_positions in positions.iter_mut() {
                term_positions.clear();
            }
        }
        let mut stream = self.tokenizer.token_stream_for_doc(text);
        let mut length = 0;
        let mut emitted = 0_usize;
        let mut previous = None;
        while let Some(token) = stream.try_next().map_err(Error::invalid_input)? {
            emitted = emitted.checked_add(1).ok_or_else(overflow)?;
            if !self.discount_overlaps || previous != Some(token.position) {
                length += 1;
            }
            previous = Some(token.position);
            if let Some(&term) = self.vocabulary.terms.get(token.text.as_str()) {
                self.counts[term] += 1;
                if let Some(positions) = self.positions.as_mut() {
                    let position = u32::try_from(token.position).map_err(|_| overflow())?;
                    reserve_vec(&mut positions[term], 1, Some(&self._positions_lease))?;
                    positions[term].push(position);
                }
            }
        }
        Ok(AdmittedResidualDocView {
            vocabulary: self.vocabulary,
            length,
            counts: &self.counts,
            positions: self.positions.as_deref(),
            emitted,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn score_residual_bm25_inner(
    vocabulary: &AdmittedFtsVocabulary,
    length: u64,
    counts: &[u64],
    positions: Option<&[Vec<u32>]>,
    emitted: usize,
    prepared: &PreparedBm25Query,
    operator: Operator,
    phrase_slop: Option<u32>,
    boost: f32,
    memory: &FtsSearchMemory,
) -> Result<Option<f32>> {
    if !prepared.matches_budget(memory) || !vocabulary.matches_budget(memory) {
        return Err(Error::invalid_input(
            "the prepared FTS scorer requires the same budget used to open its index",
        ));
    }
    let tokens = prepared.tokens();
    let slots = &vocabulary.slots;
    if slots.len() != tokens.len()
        || slots
            .iter()
            .enumerate()
            .any(|(position, slot)| vocabulary.terms.get(tokens.get_token(position)) != Some(slot))
        || !boost.is_finite()
        || boost < 0.0
    {
        return Err(Error::invalid_input(
            "residual BM25 scorer has incompatible input",
        ));
    }
    if length == 0 || tokens.is_empty() {
        return Ok(None);
    }
    let workspace = memory.reservation();
    let groups = if operator == Operator::And || phrase_slop.is_some() {
        let bytes = tokens
            .len()
            .checked_mul(8 * (size_of::<Vec<usize>>() + size_of::<usize>()))
            .ok_or_else(overflow)?;
        reserve_bytes(Some(&workspace), bytes)?;
        query_position_groups(tokens, phrase_slop.is_some())
    } else {
        Vec::new()
    };
    if operator == Operator::And
        && !groups
            .iter()
            .all(|group| group.iter().any(|&index| counts[slots[index]] > 0))
    {
        return Ok(None);
    }
    if let Some(slop) = phrase_slop {
        let positions = positions
            .ok_or_else(|| Error::invalid_input("residual phrase scorer requires positions"))?;
        let width = groups.iter().map(Vec::len).max().unwrap_or(0);
        let bytes = emitted
            .checked_mul(width)
            .and_then(|count| count.checked_mul(size_of::<[u32; 8]>()))
            .ok_or_else(overflow)?;
        reserve_bytes(Some(&workspace), bytes)?;
        if !phrase_matches_positions_by(
            tokens,
            &groups,
            |index| positions[slots[index]].as_slice(),
            slop,
        ) {
            return Ok(None);
        }
    }
    let scorer = prepared.scorer();
    let norm = K1 * (1.0 - B + B * length as f32 / scorer.avg_doc_length());
    let mut score = 0.0;
    for (term, &slot) in tokens.as_ref().into_iter().zip(slots) {
        let weight = idf(scorer.num_docs_containing_token(term), scorer.num_docs());
        let frequency = counts[slot] as f32;
        score += weight * (frequency * (K1 + 1.0) / (frequency + norm));
    }
    Ok((score > 0.0).then_some(if boost == 0.0 { 0.0 } else { score * boost }))
}

impl AdmittedResidualDocView<'_, '_> {
    pub fn length(&self) -> u64 {
        self.length
    }

    pub fn frequencies(&self) -> impl ExactSizeIterator<Item = u64> + use<'_> {
        self.vocabulary.slots.iter().map(|slot| self.counts[*slot])
    }

    #[doc(hidden)]
    pub fn score_bm25(
        &self,
        prepared: &PreparedBm25Query,
        operator: Operator,
        phrase_slop: Option<u32>,
        boost: f32,
        memory: &FtsSearchMemory,
    ) -> Result<Option<f32>> {
        score_residual_bm25_inner(
            self.vocabulary,
            self.length,
            self.counts,
            self.positions,
            self.emitted,
            prepared,
            operator,
            phrase_slop,
            boost,
            memory,
        )
    }
}

impl AdmittedFtsDocument<'_> {
    pub fn length(&self) -> u64 {
        self.length
    }

    /// Return the count in the same order as the caller's vocabulary.
    pub fn frequencies(&self) -> impl ExactSizeIterator<Item = u64> + use<'_> {
        self.vocabulary.slots.iter().map(|slot| self.counts[*slot])
    }

    /// Score a Match or Phrase using the complete corpus's prepared statistics.
    #[doc(hidden)]
    pub fn score_bm25(
        &self,
        prepared: &PreparedBm25Query,
        operator: Operator,
        phrase_slop: Option<u32>,
        boost: f32,
        memory: &FtsSearchMemory,
    ) -> Result<Option<f32>> {
        score_residual_bm25_inner(
            self.vocabulary,
            self.length,
            &self.counts,
            self.positions.as_deref(),
            self.emitted,
            prepared,
            operator,
            phrase_slop,
            boost,
            memory,
        )
    }
}
