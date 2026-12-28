// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use datafusion_execution::{SendableRecordBatchStream, memory_pool::MemoryReservation};
use futures::TryStreamExt;
use lance_arrow::iter_str_array;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_select::RowAddrMask;

use super::super::documents::DocId;
use super::super::encoding::MAX_POSTING_BLOCK_SIZE;
use super::super::index::{
    AdmittedFtsVocabulary, CompressedPostingList, PostingList, PostingReadPolicy,
};
use super::super::query::{CombinedFieldsScoring, Operator, Tokens};
use super::super::scorer::CombinedFieldsBM25Scorer;
use super::super::search_memory::{FtsSearchMemory, FtsSearchResults, reserve_bytes};
use super::{
    CombinedFieldColumn, FlatFieldStats, build_combined_bm25_scorer_from_totals, unique_terms,
};
use crate::metrics::MetricsCollector;
use crate::scalar::lance_format::AdmittedBudgetIdentity;

#[derive(Default, Clone, Copy)]
struct TermFrequency {
    frequency: f32,
    present: bool,
}

struct WindowScores {
    spans: Vec<(Range<u64>, usize)>,
    lengths: Vec<f32>,
    source_lengths: Vec<u64>,
    candidates: Vec<bool>,
    frequencies: Vec<TermFrequency>,
    idfs: Vec<f32>,
    _lease: MemoryReservation,
}

fn allocation_size<T>(count: usize) -> Result<usize> {
    count
        .checked_mul(size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| Error::backpressure("admitted BM25F allocation exceeds its size bound"))
}

const SCORER_BYTES_PER_TERM: usize = size_of::<String>() + 8 * (size_of::<(String, usize)>() + 1);
const DEDUP_BYTES_PER_TERM: usize = 8 * (size_of::<&str>() + 1);

fn validate_combined_vocabulary_and_scorer(
    terms: &[String],
    scorer: &CombinedFieldsBM25Scorer,
) -> Result<()> {
    if !scorer.avg_doc_length().is_finite() || scorer.avg_doc_length() < 0.0 {
        return Err(Error::invalid_input(
            "admitted BM25F scorer has an invalid average document length",
        ));
    }
    if scorer.doc_freq().len() != terms.len() {
        return Err(Error::invalid_input(
            "admitted BM25F scorer vocabulary does not match the prepared terms",
        ));
    }
    let mut seen = HashSet::with_capacity(terms.len());
    for term in terms {
        if term.is_empty() || !seen.insert(term.as_str()) {
            return Err(Error::invalid_input(
                "admitted BM25F requires unique non-empty vocabulary terms",
            ));
        }
        let Some(&freq) = scorer.doc_freq().get(term.as_str()) else {
            return Err(Error::invalid_input(
                "admitted BM25F scorer is missing a prepared vocabulary term",
            ));
        };
        if freq > scorer.doc_count() {
            return Err(Error::invalid_input(
                "admitted BM25F scorer document frequency exceeds document count",
            ));
        }
    }
    Ok(())
}

/// The first-seen unique vocabulary and snapshot-global scorer under one lease.
#[doc(hidden)]
pub struct AdmittedCombinedFields {
    terms: Vec<String>,
    scorer: CombinedFieldsBM25Scorer,
    budget: AdmittedBudgetIdentity,
    _lease: MemoryReservation,
}

impl AdmittedCombinedFields {
    pub fn terms(&self) -> &[String] {
        &self.terms
    }

    pub fn scorer(&self) -> &CombinedFieldsBM25Scorer {
        &self.scorer
    }

    /// Rebind verified transport vocabulary and scorer parts under the worker's
    /// enforcing search memory, preserving vocabulary/scorer pairing identity.
    #[doc(hidden)]
    pub fn from_admitted_parts(
        columns: &[CombinedFieldColumn],
        terms: Vec<String>,
        scorer: CombinedFieldsBM25Scorer,
        memory: &FtsSearchMemory,
    ) -> Result<Self> {
        let budget = validate_columns(columns, memory)?;
        let lease = memory.reservation();
        let input_bytes = terms.iter().try_fold(0_usize, |bytes, term| {
            bytes
                .checked_add(term.len())
                .ok_or_else(|| Error::backpressure("BM25F vocabulary length overflows"))
        })?;
        reserve_bytes(Some(&lease), allocation_size::<[u8; 2]>(input_bytes)?)?;
        reserve_bytes(
            Some(&lease),
            allocation_size::<[u8; SCORER_BYTES_PER_TERM]>(terms.len())?,
        )?;
        let check_workspace = memory.reservation();
        reserve_bytes(
            Some(&check_workspace),
            allocation_size::<[u8; DEDUP_BYTES_PER_TERM]>(terms.len())?,
        )?;
        validate_combined_vocabulary_and_scorer(&terms, &scorer)?;
        drop(check_workspace);
        Ok(Self {
            terms,
            scorer,
            budget,
            _lease: lease,
        })
    }

    pub(crate) fn matches_memory(&self, memory: &FtsSearchMemory) -> bool {
        self.budget.matches(memory)
    }
}

fn validate_columns(
    columns: &[CombinedFieldColumn],
    memory: &FtsSearchMemory,
) -> Result<AdmittedBudgetIdentity> {
    let first_index = columns
        .first()
        .and_then(|column| column.indices.first())
        .ok_or_else(|| Error::backpressure("admitted BM25F requires complete indexed coverage"))?;
    let reference = first_index.params();
    for column in columns {
        if column.stale_rows.is_some() || column.indices.is_empty() {
            return Err(Error::backpressure(
                "admitted BM25F requires complete indexed coverage",
            ));
        }
        for index in &column.indices {
            index.validate_admitted_row_documents(memory)?;
            if !reference.same_tokenization(index.params()) {
                return Err(Error::invalid_input(
                    "BM25F indexes must have the same tokenizer",
                ));
            }
        }
    }
    AdmittedBudgetIdentity::from_store(first_index.live_store()?.as_ref())
        .ok_or_else(|| Error::internal("admitted BM25F segment is missing its budget identity"))
}

/// Prepare exact BM25F statistics from every indexed row of a pinned snapshot.
/// The caller holds the admitted tokenizer output and source rosters.
#[doc(hidden)]
pub async fn prepare_combined_fields_admitted(
    columns: &[CombinedFieldColumn],
    tokens: &Tokens,
    memory: &FtsSearchMemory,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<AdmittedCombinedFields> {
    prepare_combined_fields_admitted_with_residual(columns, tokens, None, memory, metrics).await
}

/// Prepare BM25F over disjoint native and residual sources. Residual totals
/// are in field order and the first-seen unique term order of `tokens`.
#[doc(hidden)]
pub async fn prepare_combined_fields_admitted_with_residual(
    columns: &[CombinedFieldColumn],
    tokens: &Tokens,
    residual: Option<&FlatFieldStats>,
    memory: &FtsSearchMemory,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<AdmittedCombinedFields> {
    let budget = validate_columns(columns, memory)?;
    let lease = memory.reservation();
    let workspace = memory.reservation();
    let input_bytes = tokens.into_iter().try_fold(0_usize, |bytes, term| {
        bytes
            .checked_add(term.len())
            .ok_or_else(|| Error::backpressure("BM25F vocabulary length overflows"))
    })?;
    // The terms and scorer each own a copy of each unique string. Allow for
    // table rounding, control bytes and overlap with the previous bucket array.
    reserve_bytes(Some(&lease), allocation_size::<[u8; 2]>(input_bytes)?)?;
    reserve_bytes(
        Some(&lease),
        allocation_size::<[u8; SCORER_BYTES_PER_TERM]>(tokens.len())?,
    )?;
    reserve_bytes(
        Some(&workspace),
        allocation_size::<[u8; DEDUP_BYTES_PER_TERM]>(tokens.len())?,
    )?;
    let terms = unique_terms(tokens);
    if let Some(residual) = residual
        && (residual.doc_counts.len() != columns.len()
            || residual.total_tokens.len() != columns.len()
            || residual.doc_freqs.len() != columns.len()
            || residual.doc_freqs.iter().enumerate().any(|(slot, freqs)| {
                freqs.len() != terms.len()
                    || freqs.iter().any(|&count| count > residual.doc_counts[slot])
            }))
    {
        return Err(Error::invalid_input(
            "residual BM25F statistics shape mismatch",
        ));
    }
    let stats_cells = columns
        .len()
        .checked_mul(terms.len())
        .ok_or_else(|| Error::backpressure("BM25F statistics shape overflows"))?;
    reserve_bytes(Some(&workspace), allocation_size::<usize>(stats_cells)?)?;
    reserve_bytes(
        Some(&workspace),
        allocation_size::<(f32, usize, u64, Vec<usize>)>(columns.len())?,
    )?;

    const STATS_SEGMENT_BATCH: usize = 8;

    let mut weights = Vec::with_capacity(columns.len());
    let mut doc_counts = Vec::with_capacity(columns.len());
    let mut total_tokens = Vec::with_capacity(columns.len());
    let mut doc_freqs = Vec::with_capacity(columns.len());
    let terms_slice = terms.as_slice();
    for (slot, column) in columns.iter().enumerate() {
        let mut column_docs = residual.map_or(0, |stats| stats.doc_counts[slot]);
        let mut column_tokens = residual.map_or(0, |stats| stats.total_tokens[slot]);
        let mut frequencies = residual.map_or_else(
            || vec![0; terms.len()],
            |stats| stats.doc_freqs[slot].clone(),
        );
        for seg_chunk in column.indices.chunks(STATS_SEGMENT_BATCH) {
            if seg_chunk.is_empty() {
                continue;
            }
            let make_seg_fut = |index: Arc<super::super::InvertedIndex>| async move {
                let mut seg_freqs = vec![0; terms_slice.len()];
                let (tokens, docs) = index
                    .accumulate_bm25_stats_admitted(terms_slice, &mut seg_freqs, memory, metrics)
                    .await?;
                Result::Ok((tokens, docs, seg_freqs))
            };
            let fut_bytes = {
                let sample = make_seg_fut(seg_chunk[0].clone());
                size_of_val(&sample)
            };
            let seg_cells = seg_chunk
                .len()
                .checked_mul(terms_slice.len())
                .ok_or_else(|| Error::backpressure("BM25F segment statistics shape overflows"))?;
            let per_seg_container = fut_bytes
                .checked_mul(3)
                .and_then(|bytes| bytes.checked_add(size_of::<(u64, usize, Vec<usize>)>()))
                .and_then(|bytes| bytes.checked_add(128))
                .ok_or_else(|| Error::backpressure("BM25F segment future batch size overflows"))?;
            let container_bytes = seg_chunk
                .len()
                .checked_mul(per_seg_container)
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .ok_or_else(|| {
                    Error::backpressure("BM25F segment future batch exceeds size bound")
                })?;
            let chunk_lease = memory.reservation();
            reserve_bytes(Some(&chunk_lease), allocation_size::<usize>(seg_cells)?)?;
            reserve_bytes(Some(&chunk_lease), container_bytes)?;

            let mut seg_futs = Vec::with_capacity(seg_chunk.len());
            for index in seg_chunk {
                seg_futs.push(make_seg_fut(index.clone()));
            }
            let seg_totals = futures::future::try_join_all(seg_futs).await?;
            for (tokens, docs, seg_freqs) in seg_totals {
                column_docs = column_docs
                    .checked_add(docs)
                    .ok_or_else(|| Error::index("BM25F column document total overflows"))?;
                column_tokens = column_tokens
                    .checked_add(tokens)
                    .ok_or_else(|| Error::index("BM25F column token total overflows"))?;
                for (dst, src) in frequencies.iter_mut().zip(seg_freqs) {
                    *dst = dst
                        .checked_add(src)
                        .ok_or_else(|| Error::index("BM25F term document frequency overflows"))?;
                }
            }
        }
        weights.push(column.weight);
        doc_counts.push(column_docs);
        total_tokens.push(column_tokens);
        doc_freqs.push(frequencies);
    }
    let scorer = build_combined_bm25_scorer_from_totals(
        &weights,
        &doc_counts,
        &total_tokens,
        &terms,
        &doc_freqs,
    )?;
    Ok(AdmittedCombinedFields {
        terms,
        scorer,
        budget,
        _lease: lease,
    })
}

impl WindowScores {
    fn new(
        windows: &[Range<u64>],
        rows: usize,
        terms: &[String],
        scorer: &CombinedFieldsBM25Scorer,
        memory: &FtsSearchMemory,
    ) -> Result<Self> {
        let cells = rows
            .checked_mul(terms.len())
            .ok_or_else(|| Error::backpressure("BM25F row and term count overflows"))?;
        let lease = memory.reservation();
        reserve_bytes(
            Some(&lease),
            allocation_size::<(Range<u64>, usize)>(windows.len())?,
        )?;
        reserve_bytes(Some(&lease), allocation_size::<f32>(rows)?)?;
        reserve_bytes(Some(&lease), allocation_size::<u64>(rows)?)?;
        reserve_bytes(Some(&lease), allocation_size::<bool>(rows)?)?;
        reserve_bytes(Some(&lease), allocation_size::<f32>(terms.len())?)?;
        reserve_bytes(Some(&lease), allocation_size::<TermFrequency>(cells)?)?;
        // Two decoder vectors, each at most one posting block, including the
        // transient overlap if the tail and full block use different capacity.
        reserve_bytes(
            Some(&lease),
            allocation_size::<u32>(4 * MAX_POSTING_BLOCK_SIZE)?,
        )?;
        let mut spans = Vec::with_capacity(windows.len());
        let mut offset = 0_usize;
        for window in windows {
            if !window.is_empty() {
                spans.push((window.clone(), offset));
                offset += (window.end - window.start) as usize;
            }
        }
        Ok(Self {
            spans,
            lengths: vec![0.0; rows],
            source_lengths: vec![0; rows],
            candidates: vec![false; rows],
            frequencies: vec![TermFrequency::default(); cells],
            idfs: terms.iter().map(|term| scorer.query_weight(term)).collect(),
            _lease: lease,
        })
    }

    #[inline]
    fn row_index(&self, address: u64) -> Option<usize> {
        let idx = self
            .spans
            .partition_point(|(range, _)| range.end <= address);
        let (range, base) = self.spans.get(idx)?;
        (address >= range.start).then(|| base + (address - range.start) as usize)
    }
}

/// Score every matching row in one physical fragment window of a pinned corpus.
///
/// The caller supplies the first-seen unique vocabulary and the scorer built
/// from the whole pinned corpus before candidate filtering. No leaf limit is
/// applied, so these batches can feed a compound query before its cursor cut.
/// All segments must use the supplied admission context. Callers retain the
/// reservations for the vocabulary, scorer, mask and opened segment roster.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn combined_fields_score_window_admitted(
    columns: &[CombinedFieldColumn],
    terms: &[String],
    scorer: &CombinedFieldsBM25Scorer,
    scoring: impl Into<CombinedFieldsScoring>,
    window: Range<u64>,
    mask: &Arc<RowAddrMask>,
    metrics: &dyn MetricsCollector,
    memory: &FtsSearchMemory,
) -> Result<FtsSearchResults<(u64, f32)>> {
    if !terms.is_empty() {
        let check_workspace = memory.reservation();
        reserve_bytes(
            Some(&check_workspace),
            allocation_size::<[u8; DEDUP_BYTES_PER_TERM]>(terms.len())?,
        )?;
        validate_combined_vocabulary_and_scorer(terms, scorer)?;
    }
    score_windows_inner(
        columns,
        terms,
        scorer,
        scoring,
        std::slice::from_ref(&window),
        mask,
        metrics,
        memory,
        None,
        None,
    )
    .await
}

/// Blend residual text for the selected columns with native postings before
/// scoring, enforcing both budget identity and prepared vocabulary/scorer pairing.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn combined_fields_score_window_admitted_with_residual(
    columns: &[CombinedFieldColumn],
    prepared: &AdmittedCombinedFields,
    scoring: impl Into<CombinedFieldsScoring>,
    window: Range<u64>,
    mask: &Arc<RowAddrMask>,
    metrics: &dyn MetricsCollector,
    memory: &Arc<FtsSearchMemory>,
    residual: Option<&mut [Option<SendableRecordBatchStream>]>,
) -> Result<FtsSearchResults<(u64, f32)>> {
    if !prepared.matches_memory(memory.as_ref()) {
        return Err(Error::invalid_input(
            "the prepared BM25F scorer requires the same budget used to open its index",
        ));
    }
    score_windows_inner(
        columns,
        prepared.terms(),
        prepared.scorer(),
        scoring,
        std::slice::from_ref(&window),
        mask,
        metrics,
        memory.as_ref(),
        Some(memory),
        residual.map(ResidualWindowSources::Single),
    )
    .await
}

/// Score multiple sorted, non-overlapping single-fragment windows that share
/// the same column source assignment in one pass over each native partition.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn combined_fields_score_windows_admitted_with_residual(
    columns: &[CombinedFieldColumn],
    prepared: &AdmittedCombinedFields,
    scoring: impl Into<CombinedFieldsScoring>,
    windows: &[Range<u64>],
    mask: &Arc<RowAddrMask>,
    metrics: &dyn MetricsCollector,
    memory: &Arc<FtsSearchMemory>,
    residual: Option<&mut [Vec<Option<SendableRecordBatchStream>>]>,
) -> Result<FtsSearchResults<(u64, f32)>> {
    if !prepared.matches_memory(memory.as_ref()) {
        return Err(Error::invalid_input(
            "the prepared BM25F scorer requires the same budget used to open its index",
        ));
    }
    score_windows_inner(
        columns,
        prepared.terms(),
        prepared.scorer(),
        scoring,
        windows,
        mask,
        metrics,
        memory.as_ref(),
        Some(memory),
        residual.map(ResidualWindowSources::Multi),
    )
    .await
}

enum ResidualWindowSources<'a> {
    Single(&'a mut [Option<SendableRecordBatchStream>]),
    Multi(&'a mut [Vec<Option<SendableRecordBatchStream>>]),
}

impl ResidualWindowSources<'_> {
    fn validate(&self, columns: usize, windows: usize) -> Result<()> {
        match self {
            Self::Single(sources) if sources.len() == columns && windows == 1 => Ok(()),
            Self::Multi(sources)
                if sources.len() == columns && sources.iter().all(|col| col.len() == windows) =>
            {
                Ok(())
            }
            _ => Err(Error::invalid_input(
                "residual BM25F window sources do not match columns",
            )),
        }
    }

    fn take_column_window(
        &mut self,
        slot: usize,
        window_idx: usize,
    ) -> Option<SendableRecordBatchStream> {
        match self {
            Self::Single(sources) if window_idx == 0 => sources[slot].take(),
            Self::Single(_) => None,
            Self::Multi(sources) => sources[slot][window_idx].take(),
        }
    }

    fn column_has_residual(&self, slot: usize) -> bool {
        match self {
            Self::Single(sources) => sources[slot].is_some(),
            Self::Multi(sources) => sources[slot].iter().any(Option::is_some),
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn score_windows_inner(
    columns: &[CombinedFieldColumn],
    terms: &[String],
    scorer: &CombinedFieldsBM25Scorer,
    scoring: impl Into<CombinedFieldsScoring>,
    windows: &[Range<u64>],
    mask: &Arc<RowAddrMask>,
    metrics: &dyn MetricsCollector,
    memory: &FtsSearchMemory,
    memory_arc: Option<&Arc<FtsSearchMemory>>,
    mut residual: Option<ResidualWindowSources<'_>>,
) -> Result<FtsSearchResults<(u64, f32)>> {
    let mut prev_end = None;
    let mut total_rows = 0_usize;
    for window in windows {
        if window.start > window.end
            || (!window.is_empty()
                && RowAddress::from(window.start).fragment_id()
                    != RowAddress::from(window.end - 1).fragment_id())
        {
            return Err(Error::invalid_input(
                "BM25F requires single physical fragment windows",
            ));
        }
        if !window.is_empty() {
            if prev_end.is_some_and(|end| window.start < end) {
                return Err(Error::invalid_input(
                    "BM25F windows must be sorted and non-overlapping",
                ));
            }
            prev_end = Some(window.end);
            let rows = usize::try_from(window.end - window.start)
                .map_err(|_| Error::backpressure("BM25F window does not fit in usize"))?;
            total_rows = total_rows
                .checked_add(rows)
                .ok_or_else(|| Error::backpressure("BM25F windows do not fit in usize"))?;
        }
    }
    if let Some(sources) = &residual {
        sources.validate(columns.len(), windows.len())?;
    }
    if total_rows == 0 || terms.is_empty() {
        return Ok(FtsSearchResults::new(Some(memory)));
    }
    let scoring = scoring.into();
    validate_columns(columns, memory)?;

    let mut scratch = WindowScores::new(windows, total_rows, terms, scorer, memory)?;
    let io_stats = metrics.io_stats().map(|stats| stats.recorder());
    for (slot, column) in columns.iter().enumerate() {
        let weight = column.weight;
        if residual
            .as_ref()
            .is_some_and(|sources| sources.column_has_residual(slot))
        {
            let mem_arc = memory_arc.ok_or_else(|| {
                Error::internal("residual BM25F window requires shared search memory")
            })?;
            let mut base_row = 0_usize;
            for (win_idx, window) in windows.iter().enumerate() {
                if window.is_empty() {
                    continue;
                }
                let win_rows = (window.end - window.start) as usize;
                let text = residual
                    .as_mut()
                    .and_then(|sources| sources.take_column_window(slot, win_idx))
                    .ok_or_else(|| {
                        Error::invalid_input(
                            "mixed BM25F windows cannot mix native and residual sources in one batch",
                        )
                    })?;
                scratch = add_residual_column(
                    scratch,
                    text,
                    column,
                    terms,
                    window.clone(),
                    base_row,
                    mask,
                    mem_arc,
                )
                .await?;
                base_row += win_rows;
            }
            continue;
        }
        for index in &column.indices {
            let allowed = index.allowed_rows().cloned();
            let select_all = mask.is_select_all()
                && allowed
                    .as_ref()
                    .is_none_or(|allowed_mask| allowed_mask.is_select_all());
            for (part_idx, partition) in index.partitions.iter().enumerate() {
                let docs = partition.docs.modern().ok_or_else(|| {
                    Error::backpressure("admitted BM25F requires native document lengths")
                })?;
                let (projection, lengths) = futures::try_join!(
                    docs.address_projection_with_io_stats(io_stats.clone()),
                    docs.lengths_with_io_stats(io_stats.clone()),
                )?;
                let init_candidates = part_idx == 0;
                let mask_for_candidates = (init_candidates && !select_all).then(|| mask.clone());
                let allowed_for_candidates = (init_candidates && !select_all)
                    .then(|| allowed.clone())
                    .flatten();
                let (ready, projection, has_candidates) = spawn_cpu(move || {
                    if init_candidates {
                        if let Some(mask_ref) = mask_for_candidates.as_deref() {
                            for (range, base) in &scratch.spans {
                                for (offset, address) in range.clone().enumerate() {
                                    scratch.candidates[base + offset] = mask_ref.selected(address)
                                        && allowed_for_candidates.as_deref().is_none_or(
                                            |allowed_ref| allowed_ref.selected(address),
                                        );
                                }
                            }
                        } else {
                            scratch.candidates.fill(true);
                        }
                    }
                    let mut has_candidates = false;
                    {
                        let WindowScores {
                            spans,
                            candidates,
                            source_lengths,
                            ..
                        } = &mut scratch;
                        for (range, base) in spans.iter() {
                            projection.visit_address_window(range.clone(), |address, doc_id| {
                                let row = base + (address - range.start) as usize;
                                if candidates[row] {
                                    has_candidates = true;
                                    source_lengths[row] += u64::from(lengths.exact(doc_id));
                                }
                            })?;
                        }
                    }
                    if has_candidates {
                        for (blended, exact) in
                            scratch.lengths.iter_mut().zip(&mut scratch.source_lengths)
                        {
                            *blended += weight * std::mem::take(exact) as f32;
                        }
                    }
                    Result::Ok((scratch, projection, has_candidates))
                })
                .await?;
                scratch = ready;
                if !has_candidates {
                    continue;
                }

                const POSTING_TERM_BATCH: usize = 8;
                let term_count = terms.len();
                let mut term_cursor = 0_usize;
                while term_cursor < term_count {
                    let mut batch_tokens = [(0_usize, 0_u32); POSTING_TERM_BATCH];
                    let mut batch_len = 0_usize;
                    while term_cursor < term_count && batch_len < POSTING_TERM_BATCH {
                        let ordinal = term_cursor;
                        term_cursor += 1;
                        if let Some(token_id) = partition.tokens.get(&terms[ordinal]) {
                            batch_tokens[batch_len] = (ordinal, token_id);
                            batch_len += 1;
                        }
                    }
                    if batch_len == 0 {
                        continue;
                    }
                    let make_load_fut = |(ordinal, token_id): (usize, u32)| async move {
                        let posting = partition
                            .inverted_list
                            .posting_list_with_policy(
                                token_id,
                                false,
                                metrics,
                                PostingReadPolicy::CacheAwareExact,
                            )
                            .await?;
                        Result::Ok((ordinal, posting))
                    };
                    let fut_bytes = {
                        let sample = make_load_fut(batch_tokens[0]);
                        size_of_val(&sample)
                    };
                    let per_term_bytes = fut_bytes
                        .checked_mul(3)
                        .and_then(|bytes| bytes.checked_add(size_of::<(usize, PostingList)>()))
                        .and_then(|bytes| {
                            bytes.checked_add(size_of::<(usize, CompressedPostingList)>())
                        })
                        .and_then(|bytes| bytes.checked_add(256))
                        .ok_or_else(|| {
                            Error::backpressure("admitted BM25F posting batch size overflows")
                        })?;
                    let batch_bytes = batch_len
                        .checked_mul(per_term_bytes)
                        .filter(|&bytes| bytes <= isize::MAX as usize)
                        .ok_or_else(|| {
                            Error::backpressure("admitted BM25F posting batch exceeds size bound")
                        })?;
                    let chunk_lease = memory.reservation();
                    reserve_bytes(Some(&chunk_lease), batch_bytes)?;

                    let mut load_futs = Vec::with_capacity(batch_len);
                    for &entry in &batch_tokens[..batch_len] {
                        load_futs.push(make_load_fut(entry));
                    }
                    let loaded = futures::future::try_join_all(load_futs).await?;
                    let mut compressed = Vec::with_capacity(loaded.len());
                    for (ordinal, posting) in loaded {
                        if posting.is_empty() {
                            continue;
                        }
                        let PostingList::Compressed(posting) = posting else {
                            return Err(Error::backpressure(
                                "admitted BM25F requires compressed postings",
                            ));
                        };
                        compressed.push((ordinal, posting));
                    }
                    if compressed.is_empty() {
                        continue;
                    }
                    let projection = projection.clone();
                    scratch = spawn_cpu(move || {
                        let _keep = chunk_lease;
                        for (ordinal, posting) in compressed {
                            for (doc_id, frequency, _) in posting.iter() {
                                if let Some(address) = projection.address(DocId::new(doc_id))
                                    && let Some(row) = scratch.row_index(address)
                                {
                                    if !scratch.candidates[row] {
                                        continue;
                                    }
                                    let cell = &mut scratch.frequencies[row * term_count + ordinal];
                                    cell.frequency += weight * frequency as f32;
                                    cell.present = true;
                                }
                            }
                        }
                        Result::Ok(scratch)
                    })
                    .await?;
                }
            }
        }
    }

    let result_lease = memory.reservation();
    reserve_bytes(
        Some(&result_lease),
        allocation_size::<(u64, f32)>(total_rows)?,
    )?;
    let average = scorer.avg_doc_length();
    spawn_cpu(move || {
        let WindowScores {
            spans,
            lengths,
            frequencies,
            idfs,
            _lease,
            ..
        } = scratch;
        let mut result = Vec::with_capacity(total_rows);
        for (range, base) in spans {
            for offset in 0..(range.end - range.start) as usize {
                let row = base + offset;
                let row_freqs = &frequencies[row * idfs.len()..(row + 1) * idfs.len()];
                let matched = match scoring.operator {
                    Operator::And => row_freqs.iter().all(|cell| cell.frequency > 0.0),
                    Operator::Or => row_freqs.iter().any(|cell| cell.present),
                };
                if matched {
                    let length = lengths[row];
                    let score = idfs
                        .iter()
                        .zip(row_freqs)
                        .map(|(&idf, cell)| {
                            idf * CombinedFieldsBM25Scorer::doc_weight_at_average(
                                average,
                                cell.frequency,
                                length,
                            )
                        })
                        .sum();
                    result.push((range.start + offset as u64, scoring.scale_score(score)?));
                }
            }
        }
        Result::Ok(FtsSearchResults::from_reserved(result, Some(result_lease)))
    })
    .await
}

#[allow(clippy::too_many_arguments)]
async fn add_residual_column(
    mut scratch: WindowScores,
    mut text: SendableRecordBatchStream,
    column: &CombinedFieldColumn,
    terms: &[String],
    window: Range<u64>,
    base_row: usize,
    mask: &Arc<RowAddrMask>,
    memory: &Arc<FtsSearchMemory>,
) -> Result<WindowScores> {
    let vocabulary = Arc::new(AdmittedFtsVocabulary::try_new(
        terms.iter().map(String::as_str),
        memory,
    )?);
    let analyzer = column.indices[0].clone();
    let weight = column.weight;
    let term_count = terms.len();
    let window_start = window.start;
    let mut address = window.start;
    while let Some(batch) = text.try_next().await? {
        if batch.num_columns() != 1
            || !matches!(
                batch.column(0).data_type(),
                arrow_schema::DataType::Utf8 | arrow_schema::DataType::LargeUtf8
            )
            || batch.num_rows() as u64 > window.end - address
        {
            return Err(Error::execution("invalid residual BM25F window batch"));
        }
        let batch_start = address;
        address += batch.num_rows() as u64;
        let analyzer = analyzer.clone();
        let vocabulary = vocabulary.clone();
        let mask = mask.clone();
        let memory = memory.clone();
        scratch = spawn_cpu(move || {
            let mut scanner =
                analyzer.admitted_residual_scanner(vocabulary.as_ref(), false, memory.as_ref())?;
            for (cur, value) in (batch_start..).zip(iter_str_array(batch.column(0).as_ref())) {
                let row = base_row + (cur - window_start) as usize;
                let selected = mask.selected(cur);
                if let Some(value) = value.filter(|_| selected) {
                    let document = scanner.scan_document(value, memory.as_ref())?;
                    scratch.lengths[row] += weight * document.length() as f32;
                    let start = row * term_count;
                    for (cell, frequency) in scratch.frequencies[start..start + term_count]
                        .iter_mut()
                        .zip(document.frequencies())
                    {
                        cell.frequency += weight * frequency as f32;
                        cell.present |= frequency != 0;
                    }
                }
            }
            Result::Ok(scratch)
        })
        .await?;
    }
    if address != window.end {
        return Err(Error::execution(
            "residual BM25F window ended before its last row",
        ));
    }
    Ok(scratch)
}
