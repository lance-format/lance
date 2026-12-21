// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use lance_select::RowAddrMask;

use super::super::documents::DocId;
use super::super::encoding::MAX_POSTING_BLOCK_SIZE;
use super::super::index::{PostingList, PostingReadPolicy};
use super::super::query::{CombinedFieldsScoring, Operator, Tokens};
use super::super::scorer::CombinedFieldsBM25Scorer;
use super::super::search_memory::{FtsSearchMemory, FtsSearchResults, reserve_bytes};
use super::{CombinedFieldColumn, build_combined_bm25_scorer_from_totals, unique_terms};
use crate::metrics::MetricsCollector;

#[derive(Default, Clone, Copy)]
struct TermFrequency {
    frequency: f32,
    present: bool,
}

struct WindowScores {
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

/// The first-seen unique vocabulary and snapshot-global scorer under one lease.
#[doc(hidden)]
pub struct AdmittedCombinedFields {
    terms: Vec<String>,
    scorer: CombinedFieldsBM25Scorer,
    _lease: MemoryReservation,
}

impl AdmittedCombinedFields {
    pub fn terms(&self) -> &[String] {
        &self.terms
    }

    pub fn scorer(&self) -> &CombinedFieldsBM25Scorer {
        &self.scorer
    }
}

fn validate_columns(columns: &[CombinedFieldColumn], memory: &FtsSearchMemory) -> Result<()> {
    let reference = columns
        .first()
        .and_then(|column| column.indices.first())
        .ok_or_else(|| Error::backpressure("admitted BM25F requires complete indexed coverage"))?
        .params();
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
    Ok(())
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
    validate_columns(columns, memory)?;
    let lease = memory.reservation();
    let workspace = memory.reservation();
    let input_bytes = tokens.into_iter().try_fold(0_usize, |bytes, term| {
        bytes
            .checked_add(term.len())
            .ok_or_else(|| Error::backpressure("BM25F vocabulary length overflows"))
    })?;
    // The terms and scorer each own a copy of each unique string. Allow for
    // table rounding, control bytes and overlap with the previous bucket array.
    const SCORER_BYTES_PER_TERM: usize =
        size_of::<String>() + 8 * (size_of::<(String, usize)>() + 1);
    const DEDUP_BYTES_PER_TERM: usize = 8 * (size_of::<&str>() + 1);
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
    let stats_cells = columns
        .len()
        .checked_mul(terms.len())
        .ok_or_else(|| Error::backpressure("BM25F statistics shape overflows"))?;
    reserve_bytes(Some(&workspace), allocation_size::<usize>(stats_cells)?)?;
    reserve_bytes(
        Some(&workspace),
        allocation_size::<(f32, usize, u64, Vec<usize>)>(columns.len())?,
    )?;

    let mut weights = Vec::with_capacity(columns.len());
    let mut doc_counts = Vec::with_capacity(columns.len());
    let mut total_tokens = Vec::with_capacity(columns.len());
    let mut doc_freqs = Vec::with_capacity(columns.len());
    for column in columns {
        let mut column_docs = 0_usize;
        let mut column_tokens = 0_u64;
        let mut frequencies = vec![0; terms.len()];
        for index in &column.indices {
            let (tokens, docs) = index
                .accumulate_bm25_stats_admitted(&terms, &mut frequencies, memory, metrics)
                .await?;
            column_docs = column_docs
                .checked_add(docs)
                .ok_or_else(|| Error::index("BM25F column document total overflows"))?;
            column_tokens = column_tokens
                .checked_add(tokens)
                .ok_or_else(|| Error::index("BM25F column token total overflows"))?;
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
        _lease: lease,
    })
}

impl WindowScores {
    fn new(
        rows: usize,
        terms: &[String],
        scorer: &CombinedFieldsBM25Scorer,
        memory: &FtsSearchMemory,
    ) -> Result<Self> {
        let cells = rows
            .checked_mul(terms.len())
            .ok_or_else(|| Error::backpressure("BM25F row and term count overflows"))?;
        let lease = memory.reservation();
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
        Ok(Self {
            lengths: vec![0.0; rows],
            source_lengths: vec![0; rows],
            candidates: vec![false; rows],
            frequencies: vec![TermFrequency::default(); cells],
            idfs: terms.iter().map(|term| scorer.query_weight(term)).collect(),
            _lease: lease,
        })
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
    if window.start > window.end
        || (!window.is_empty()
            && RowAddress::from(window.start).fragment_id()
                != RowAddress::from(window.end - 1).fragment_id())
    {
        return Err(Error::invalid_input(
            "BM25F requires a single physical fragment window",
        ));
    }
    if window.is_empty() || terms.is_empty() {
        return Ok(FtsSearchResults::new(Some(memory)));
    }
    let scoring = scoring.into();
    validate_columns(columns, memory)?;

    let count = usize::try_from(window.end - window.start)
        .map_err(|_| Error::backpressure("BM25F window does not fit in usize"))?;
    let _permit = memory.admit_partition().await;
    let mut scratch = WindowScores::new(count, terms, scorer, memory)?;
    let io_stats = metrics.io_stats().map(|stats| stats.recorder());
    let start = window.start;
    for column in columns {
        let weight = column.weight;
        for index in &column.indices {
            let allowed = index.allowed_rows();
            for (selected, address) in scratch.candidates.iter_mut().zip(window.clone()) {
                *selected = mask.selected(address)
                    && allowed.is_none_or(|allowed| allowed.selected(address));
            }
            for partition in &index.partitions {
                let docs = partition.docs.modern().ok_or_else(|| {
                    Error::backpressure("admitted BM25F requires native document lengths")
                })?;
                let projection = docs
                    .address_projection_with_io_stats(io_stats.clone())
                    .await?;
                let lengths = docs.lengths_with_io_stats(io_stats.clone()).await?;
                let range = window.clone();
                let (ready, projection, has_candidates) = spawn_cpu(move || {
                    let mut has_candidates = false;
                    projection.visit_address_window(range, |address, doc_id| {
                        let row = (address - start) as usize;
                        if scratch.candidates[row] {
                            has_candidates = true;
                            scratch.source_lengths[row] += u64::from(lengths.exact(doc_id));
                        }
                    })?;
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

                let term_count = terms.len();
                for (ordinal, term) in terms.iter().enumerate() {
                    let Some(token_id) = partition.tokens.get(term) else {
                        continue;
                    };
                    let posting = partition
                        .inverted_list
                        .posting_list_with_policy(
                            token_id,
                            false,
                            metrics,
                            PostingReadPolicy::CacheAwareExact,
                        )
                        .await?;
                    if posting.is_empty() {
                        continue;
                    }
                    let PostingList::Compressed(posting) = posting else {
                        return Err(Error::backpressure(
                            "admitted BM25F requires compressed postings",
                        ));
                    };
                    let range = window.clone();
                    let projection = projection.clone();
                    scratch = spawn_cpu(move || {
                        for (doc_id, frequency, _) in posting.iter() {
                            if let Some(address) = projection.address(DocId::new(doc_id))
                                && range.contains(&address)
                            {
                                let row = (address - start) as usize;
                                if !scratch.candidates[row] {
                                    continue;
                                }
                                let cell = &mut scratch.frequencies[row * term_count + ordinal];
                                cell.frequency += weight * frequency as f32;
                                cell.present = true;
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
    reserve_bytes(Some(&result_lease), allocation_size::<(u64, f32)>(count)?)?;
    let average = scorer.avg_doc_length();
    spawn_cpu(move || {
        let WindowScores {
            lengths,
            frequencies,
            idfs,
            _lease,
            ..
        } = scratch;
        let mut result = Vec::with_capacity(count);
        for (row, frequencies) in frequencies.chunks_exact(idfs.len()).enumerate() {
            let matched = match scoring.operator {
                Operator::And => frequencies.iter().all(|cell| cell.frequency > 0.0),
                Operator::Or => frequencies.iter().any(|cell| cell.present),
            };
            if matched {
                let length = lengths[row];
                let score = idfs
                    .iter()
                    .zip(frequencies)
                    .map(|(&idf, cell)| {
                        idf * CombinedFieldsBM25Scorer::doc_weight_at_average(
                            average,
                            cell.frequency,
                            length,
                        )
                    })
                    .sum();
                result.push((start + row as u64, scoring.scale_score(score)?));
            }
        }
        Result::Ok(FtsSearchResults::from_reserved(result, Some(result_lease)))
    })
    .await
}
