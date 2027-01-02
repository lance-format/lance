// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The indexed `combined_fields` entry point: load every term's postings across
//! the target columns, merge them into the shared row-id space, and rank them
//! with MAXSCORE.

use std::cmp::Reverse;
use std::future::Future;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};
use lance_select::RowAddrMask;
use roaring::RoaringBitmap;
use tokio::sync::Semaphore;

use super::super::documents::AddressKeyedDocuments;
use super::super::query::{
    CombinedFieldsScoring, FtsSearchParams, FtsStableRowIdFn, FtsStableRowIdResolver, Tokens,
};
use super::super::scorer::CombinedFieldsBM25Scorer;
use super::cursor::{LoadedSource, MaterializedTerm, build_materialized_term};
use super::maxscore::{combined_maxscore, combined_maxscore_with_row_order};
use super::{CombinedFieldColumn, unique_terms};
use crate::metrics::MetricsCollector;
use crate::prefilter::PreFilter;
use crate::vector::graph::OrderedFloat;

/// Minimum non-dominant posting entries across query terms before splitting
/// term materialization across multiple `spawn_cpu` tasks. Below this threshold,
/// the extra Tokio↔`lance-cpu` handoff outweighs parallelization gains.
const MIN_PARALLEL_POSTING_ENTRIES: usize = 4_096;

type LengthSource = (
    f32,
    AddressKeyedDocuments,
    Arc<RowAddrMask>,
    Option<(u64, u64)>,
);

fn score_combined_cursors(
    cursors: &mut [MaterializedTerm],
    length_sources: &[LengthSource],
    limit: usize,
    scoring: CombinedFieldsScoring,
    scorer: &CombinedFieldsBM25Scorer,
    stable_row_id: Option<FtsStableRowIdFn>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    // A segment that may not report `row_id` can still hold a stale length for it.
    // Skip partitions whose closed `[min_addr, max_addr]` range cannot contain
    // `row_id` before probing `AddressDocIdLookup`. Candidates arrive in
    // ascending `row_id` order, so per-source run hints amortize `DisjointRuns`
    // probes to O(1).
    let run_hints: Vec<std::cell::Cell<usize>> =
        vec![std::cell::Cell::new(0); length_sources.len()];
    let dl_prime = |row_id: u64| -> f32 {
        let mut sum = 0.0_f32;
        for ((weight, docs, mask, bounds), hint_cell) in length_sources.iter().zip(&run_hints) {
            if let Some((min_addr, max_addr)) = *bounds
                && (row_id < min_addr || row_id > max_addr)
            {
                continue;
            }
            if mask.selected(row_id) {
                let mut hint = hint_cell.get();
                sum += weight * docs.doc_length_at_with_hint(row_id, &mut hint) as f32;
                hint_cell.set(hint);
            }
        }
        sum
    };
    if let Some(stable_row_id) = stable_row_id {
        let (top, _) = combined_maxscore_with_row_order(
            cursors,
            dl_prime,
            limit,
            scoring,
            scorer,
            true,
            |stored| Ok(stable_row_id(stored)?.map(|id| (id, stored))),
        )?;
        Ok(top
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(doc)| (doc.row_id.0.1, doc.score.0))
            .unzip())
    } else {
        let (top, _) = combined_maxscore(cursors, dl_prime, limit, scoring, scorer)?;
        Ok(top
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(doc)| (doc.row_id.0, doc.score.0))
            .unzip())
    }
}

/// Dispatch term chunks lazily with at most `max_in_flight` concurrent tasks,
/// preserving canonical `0..items.len()` output order.
async fn materialize_terms_bounded<T, R, F, Fut>(
    items: Vec<T>,
    chunk_size: usize,
    max_in_flight: usize,
    run_chunk: F,
) -> Result<Vec<R>>
where
    F: Fn(Vec<T>) -> Fut,
    Fut: Future<Output = Result<Vec<R>>>,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let num_items = items.len();
    let chunk_size = chunk_size.clamp(1, num_items);
    let max_in_flight = max_in_flight.max(1);
    let chunk_results: Vec<Vec<R>> = stream::iter(items)
        .chunks(chunk_size)
        .map(run_chunk)
        .buffered(max_in_flight)
        .try_collect()
        .await?;
    let mut out = Vec::with_capacity(num_items);
    for chunk in chunk_results {
        out.extend(chunk);
    }
    Ok(out)
}

/// A scored candidate ordered the way callers read results: `score DESC, row_id
/// ASC`, the same order the single-column path imposes in
/// `classify_wand_exactness_certificate`.
///
/// [`ScoredDoc`](super::super::builder::ScoredDoc) compares on score alone, which
/// is not enough for the bounded heap [`combined_maxscore`] collects into: among
/// equal scores it evicts whichever row the heap happens to hold at the bottom, so
/// rows that belong in the top-k are dropped and no later sort can bring them
/// back. A fully covered plan returns this search's output directly, with no
/// `SortExec` above it, so the order and the membership both have to be settled
/// here.
///
/// `row_id` is stored reversed so that the derived lexicographic ordering ranks a
/// higher row id lower. The heap's smallest element is then the lowest score with
/// the highest row id, which is exactly the candidate a full heap should evict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RankedDoc<K = u64> {
    pub(super) score: OrderedFloat,
    pub(super) row_id: Reverse<K>,
}

impl<K> RankedDoc<K> {
    pub(super) fn new(row_id: K, score: f32) -> Self {
        Self {
            score: OrderedFloat(score),
            row_id: Reverse(row_id),
        }
    }
}

/// Exact cross-field BM25F search over the target columns.
///
/// Loads each query term's postings across every column and partition, then
/// ranks them with `combined_maxscore`, which skips candidates that cannot reach
/// the running k-th score. The top-k equals that of an exhaustive scan.
///
/// Results come back ordered by `score DESC, row_id ASC`, which is a total order,
/// so the same data always yields the same top-k even when scores tie.
///
/// `operator` applies across the virtual field: `And` keeps only docs where
/// every query term appears in at least one column; `Or` keeps docs matching
/// any term. Per-column `boost` is folded into `tf'`.
pub async fn combined_fields_search(
    columns: &[CombinedFieldColumn],
    tokens: &Tokens,
    params: &FtsSearchParams,
    scoring: impl Into<CombinedFieldsScoring>,
    scorer: &CombinedFieldsBM25Scorer,
    prefilter: Arc<dyn PreFilter>,
    metrics: &dyn MetricsCollector,
) -> Result<(Vec<u64>, Vec<f32>)> {
    combined_fields_search_impl(
        columns,
        tokens,
        params,
        scoring.into(),
        scorer,
        prefilter,
        metrics,
        None,
    )
    .await
}

/// Apply stable row ID ordering in the BM25F collector and return stored identifiers.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn combined_fields_search_with_stable_row_ids(
    columns: &[CombinedFieldColumn],
    tokens: &Tokens,
    params: &FtsSearchParams,
    scoring: impl Into<CombinedFieldsScoring>,
    scorer: &CombinedFieldsBM25Scorer,
    prefilter: Arc<dyn PreFilter>,
    metrics: &dyn MetricsCollector,
    stable_row_id: FtsStableRowIdResolver,
) -> Result<(Vec<u64>, Vec<f32>)> {
    combined_fields_search_impl(
        columns,
        tokens,
        params,
        scoring.into(),
        scorer,
        prefilter,
        metrics,
        Some(stable_row_id),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn combined_fields_search_impl(
    columns: &[CombinedFieldColumn],
    tokens: &Tokens,
    params: &FtsSearchParams,
    scoring: CombinedFieldsScoring,
    scorer: &CombinedFieldsBM25Scorer,
    prefilter: Arc<dyn PreFilter>,
    metrics: &dyn MetricsCollector,
    stable_resolver: Option<FtsStableRowIdResolver>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    for column in columns {
        for index in &column.indices {
            index.ensure_live()?;
        }
    }
    if columns
        .iter()
        .flat_map(|column| &column.indices)
        .any(|index| {
            index.store_ref().is_some_and(|store| {
                crate::scalar::lance_format::index_payload_budget(store).is_some()
            })
        })
    {
        return Err(Error::backpressure(
            "admitted BM25F requires a bounded row window",
        ));
    }
    let terms = unique_terms(tokens);
    let limit = params.limit.unwrap_or(usize::MAX);
    if terms.is_empty() || limit == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mask = prefilter.mask();

    // Load every partition's docs and matching term postings with bounded I/O
    // concurrency, then assemble `loaded` and `length_sources` in canonical
    // column → index → partition order so `dl'` and `tf'` float sums remain
    // bit-identical to the sequential load order.
    //
    // Mirror `combined/stats.rs`: bound leaf I/O calls across all columns,
    // segments, partitions, and terms to `io_cap`. Permits are strictly leaf-
    // scoped around storage/cache calls (never held while awaiting another
    // permit), so even `io_cap == 1` is deadlock-free. (On cold modern
    // partitions `address_keyed_with_io_stats` internally joins lengths and
    // address projection, so raw cold-doc reads are bounded by `<= 2 * io_cap`
    // while warm-docs posting reads are strictly `<= io_cap`.)
    let io_cap = columns
        .iter()
        .flat_map(|col| col.indices.iter())
        .map(|index| index.store_ref().map_or(1, |store| store.io_parallelism()))
        .min()
        .unwrap_or(1)
        .clamp(1, Semaphore::MAX_PERMITS);
    let permits = Semaphore::new(io_cap);
    let permits = &permits;
    let io_stats = metrics.io_stats().map(|s| s.recorder());
    let mut partition_tasks = Vec::new();
    let mut has_matching_terms = false;
    for column in columns {
        let weight = column.weight;
        for index in &column.indices {
            let mask_seg = index.restrict_mask(mask.clone());
            for partition in index.partitions.iter() {
                let mask_part = mask_seg.clone();
                let partition = partition.clone();
                let io_stats = io_stats.clone();
                let is_legacy = partition.is_legacy();
                let term_token_ids: Vec<(usize, u32)> = terms
                    .iter()
                    .enumerate()
                    .filter_map(|(term_index, term)| {
                        partition.tokens.get(term).map(|tid| (term_index, tid))
                    })
                    .collect();
                has_matching_terms |= !term_token_ids.is_empty();
                partition_tasks.push(async move {
                    let docs_fut = {
                        let partition = partition.clone();
                        async move {
                            let _permit = permits
                                .acquire()
                                .await
                                .expect("combined_fields I/O semaphore closed");
                            partition.docs.address_keyed_with_io_stats(io_stats).await
                        }
                    };
                    let postings_fut = async move {
                        if term_token_ids.is_empty() {
                            return Result::Ok(Vec::new());
                        }
                        let posting_futs =
                            term_token_ids.into_iter().map(|(term_index, token_id)| {
                                let partition = partition.clone();
                                async move {
                                    let _permit = permits
                                        .acquire()
                                        .await
                                        .expect("combined_fields I/O semaphore closed");
                                    let posting = partition
                                        .inverted_list
                                        .posting_list(token_id, false, metrics)
                                        .await?;
                                    Result::Ok((term_index, posting))
                                }
                            });
                        stream::iter(posting_futs)
                            .buffer_unordered(io_cap)
                            .try_collect::<Vec<_>>()
                            .await
                    };
                    let (docs, postings) = tokio::try_join!(docs_fut, postings_fut)?;
                    Result::Ok((weight, docs, is_legacy, mask_part, postings))
                });
            }
        }
    }
    // No partition can contribute a candidate. The futures are still unpolled,
    // so return before loading document addresses or lengths. For a hit, even
    // partitions without matching terms may contribute to the blended length.
    if !has_matching_terms {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut partition_results = stream::iter(partition_tasks)
        .buffered(io_cap)
        .try_collect::<Vec<_>>()
        .await?;
    let stable_row_id = if let Some(resolver) = stable_resolver {
        let fragments = if resolver.needs_fragment_scope() {
            let (fragments, ready_partitions) = {
                let _fragment_guard = super::super::index::scheduling::MODERN_SEARCHES.enter();
                spawn_cpu(move || {
                    let mut fragments = RoaringBitmap::new();
                    for (_, docs, _, mask, postings) in &partition_results {
                        if postings.iter().any(|(_, posting)| !posting.is_empty()) {
                            docs.extend_candidate_fragments(mask.as_ref(), &mut fragments);
                        }
                    }
                    Result::Ok((fragments, partition_results))
                })
                .await?
            };
            partition_results = ready_partitions;
            fragments
        } else {
            RoaringBitmap::new()
        };
        Some(resolver.prepare(fragments).await?)
    } else {
        None
    };

    let mut loaded: Vec<Vec<LoadedSource>> = (0..terms.len()).map(|_| Vec::new()).collect();
    let mut length_sources = Vec::with_capacity(partition_results.len());
    for (weight, docs, is_legacy, mask_part, postings) in partition_results {
        for (term_index, posting) in postings {
            loaded[term_index].push(LoadedSource {
                weight,
                docs: docs.clone(),
                is_legacy,
                posting,
                mask: mask_part.clone(),
            });
        }
        let bounds = docs.address_bounds();
        length_sources.push((weight, docs, mask_part, bounds));
    }

    let (total_entries, max_term_entries) =
        loaded.iter().fold((0usize, 0usize), |(tot, mx), srcs| {
            let n = srcs
                .iter()
                .map(|s| s.posting.len())
                .fold(0usize, usize::saturating_add);
            (tot.saturating_add(n), mx.max(n))
        });
    let parallelizable_entries = total_entries.saturating_sub(max_term_entries);

    let scorer = Arc::new(scorer.clone());
    // Scope concurrency tracking strictly to the CPU materialization + MAXSCORE
    // phase (after all posting/doc-length/stable-id async I/O completes).
    let search_guard = super::super::index::scheduling::MODERN_SEARCHES.enter();
    let workers = get_num_compute_intensive_cpus().max(1);
    let (chunk_size, max_in_flight) = search_guard.combined_term_scheduling(terms.len(), workers);
    if chunk_size >= terms.len() || parallelizable_entries < MIN_PARALLEL_POSTING_ENTRIES {
        spawn_cpu(move || {
            let mut cursors: Vec<MaterializedTerm> = terms
                .iter()
                .zip(loaded)
                .map(|(term, sources)| build_materialized_term(term, sources, &scorer))
                .collect();
            score_combined_cursors(
                &mut cursors,
                &length_sources,
                limit,
                scoring,
                &scorer,
                stable_row_id,
            )
        })
        .await
    } else {
        let term_inputs: Vec<(String, Vec<LoadedSource>)> = terms.into_iter().zip(loaded).collect();
        let mut cursors =
            materialize_terms_bounded(term_inputs, chunk_size, max_in_flight, |chunk| {
                let scorer = Arc::clone(&scorer);
                async move {
                    spawn_cpu(move || {
                        Ok::<_, Error>(
                            chunk
                                .into_iter()
                                .map(|(term, sources)| {
                                    build_materialized_term(&term, sources, &scorer)
                                })
                                .collect::<Vec<_>>(),
                        )
                    })
                    .await
                }
            })
            .await?;
        spawn_cpu(move || {
            score_combined_cursors(
                &mut cursors,
                &length_sources,
                limit,
                scoring,
                &scorer,
                stable_row_id,
            )
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::index::InvertedListFormatVersion;
    use super::super::super::query::Operator;
    use super::super::super::scorer::idf;
    use super::super::super::tokenizer::document_tokenizer::DocType;
    use super::super::stats::{CombinedCorpusStats, build_combined_bm25_scorer};
    use super::super::testing::{
        ElementRows, as_row_documents, combined_columns, combined_top_k, element_document_index,
    };
    use super::*;
    use crate::metrics::NoOpMetricsCollector;
    use crate::prefilter::NoFilter;
    use lance_io::scheduler::IoStats;
    use rstest::rstest;

    /// `title` is a `List<String>` where row 0 holds ten `"alpha"` elements, row 1
    /// one `"beta"`, and rows 2..10 one `"gamma"`; `body` holds one `"zzz"` per
    /// row. Row 0 matches `"alpha"` ten times over, so it must win
    /// `"alpha beta"` at `limit = 1`.
    ///
    /// With document-granularity statistics it does not: `docCount'` counts the
    /// 19 title elements instead of the 10 rows and `docFreq'("alpha")` counts 10
    /// element postings instead of 1 row, which collapses `alpha`'s `idf'` and
    /// inflates `beta`'s enough to invert the ranking (row 1 at ~2.2984569). Row
    /// granularity restores row 0 at ~3.1963050, bit-identical to the same data
    /// indexed one document per row.
    #[rstest]
    #[case::v1(InvertedListFormatVersion::V1)]
    #[case::v2(InvertedListFormatVersion::V2)]
    #[tokio::test]
    async fn test_combined_fields_scores_legacy_list_elements_by_row(
        #[case] format_version: InvertedListFormatVersion,
    ) {
        let vocab = ["alpha", "beta", "gamma", "zzz"];
        let mut title: ElementRows = vec![vec![vec!["alpha"]; 10], vec![vec!["beta"]]];
        title.extend((2..10).map(|_| vec![vec!["gamma"]]));
        let body: ElementRows = (0..10).map(|_| vec![vec!["zzz"]]).collect();

        let (title_index, _title_dir) =
            element_document_index(format_version, &vocab, &title).await;
        let (body_index, _body_dir) = element_document_index(format_version, &vocab, &body).await;

        // Precondition: the fixture really is element-per-document, or the test
        // covers nothing.
        let title_docs = title_index.partitions[0]
            .docs
            .address_keyed()
            .await
            .unwrap();
        assert_eq!(title_docs.len(), 19, "one document per title list element");
        assert_eq!(title_docs.num_distinct_rows(), 10);

        // The single-column path reads document granularity; only the cross-field
        // path reads row granularity.
        let terms = ["alpha".to_owned(), "beta".to_owned()];
        assert_eq!(
            title_index
                .bm25_stats_for_terms(&terms, None)
                .await
                .unwrap(),
            (19, 19, vec![10, 1]),
            "document-granularity statistics must keep counting elements",
        );
        assert_eq!(
            title_index
                .bm25_row_stats_for_terms(&terms, None, None)
                .await
                .unwrap(),
            (19, 10, vec![1, 1]),
            "row-granularity statistics must count distinct row ids",
        );

        let legacy = combined_top_k(
            &combined_columns(vec![title_index, body_index]),
            &["alpha", "beta"],
            1,
        )
        .await;
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].0, 0, "row 0 matches `alpha` ten times over");
        assert!(
            (legacy[0].1 - 3.196_305).abs() < 1e-5,
            "unexpected score {}",
            legacy[0].1
        );

        // Reindexing the same data one document per row must agree bit for bit.
        let (row_title, _row_title_dir) = element_document_index(
            InvertedListFormatVersion::V3,
            &vocab,
            &as_row_documents(&title),
        )
        .await;
        let (row_body, _row_body_dir) = element_document_index(
            InvertedListFormatVersion::V3,
            &vocab,
            &as_row_documents(&body),
        )
        .await;
        let rebuilt = combined_top_k(
            &combined_columns(vec![row_title, row_body]),
            &["alpha", "beta"],
            1,
        )
        .await;
        assert_eq!(
            legacy
                .iter()
                .map(|(row_id, score)| (*row_id, score.to_bits()))
                .collect::<Vec<_>>(),
            rebuilt
                .iter()
                .map(|(row_id, score)| (*row_id, score.to_bits()))
                .collect::<Vec<_>>(),
            "legacy index must score like the same data reindexed per row",
        );
    }

    /// The single-column path stays at document granularity. It reads
    /// [`InvertedIndex::bm25_stats_for_terms`] via `build_global_bm25_scorer` and
    /// wand scores one posting per document, so a legacy list index is
    /// self-consistent there: `docCount` and `docFreq` count elements, `tf` is one
    /// element's frequency and `dl` one element's length. V1/V2 are released
    /// stable formats, so these `(row_id, score)` bits pin that behavior; moving
    /// it is a separate compatibility decision.
    ///
    /// The element domain also shows through in the results: row 0's ten `"alpha"`
    /// documents surface as ten separate hits at the same row id.
    #[rstest]
    #[case::v1(InvertedListFormatVersion::V1)]
    #[case::v2(InvertedListFormatVersion::V2)]
    #[tokio::test]
    async fn test_single_column_search_keeps_element_granularity(
        #[case] format_version: InvertedListFormatVersion,
    ) {
        let vocab = ["alpha", "beta", "gamma"];
        let mut title: ElementRows = vec![vec![vec!["alpha"]; 10], vec![vec!["beta"]]];
        title.extend((2..10).map(|_| vec![vec!["gamma"]]));
        let (index, _dir) = element_document_index(format_version, &vocab, &title).await;

        let terms = ["alpha".to_owned(), "beta".to_owned()];
        assert_eq!(
            index.bm25_stats_for_terms(&terms, None).await.unwrap(),
            (19, 19, vec![10, 1]),
            "the single-column path's statistics stay at document granularity",
        );

        let tokens = Arc::new(Tokens::new(terms.to_vec(), DocType::Text));
        let params = Arc::new(FtsSearchParams::new().with_limit(Some(4)));
        let scorer = crate::scalar::inverted::build_global_bm25_scorer(
            std::slice::from_ref(&index),
            &tokens,
            &params,
            None,
        )
        .await
        .unwrap();
        let (row_ids, scores) = index
            .bm25_search(
                tokens,
                params,
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                Some(&scorer),
            )
            .await
            .unwrap();
        // `beta` (row 1) leads on its inflated element-level idf, and row 0
        // repeats once per matching element: the element domain showing through
        // in the hits themselves.
        assert_eq!(row_ids, vec![1, 0, 0, 0]);
        // Every element is one token long and `avgdl` is the element average
        // (19 tokens / 19 documents), so `doc_weight` is exactly 1 and each score
        // is the bare element-granularity `idf`: `ln(1 + (19 - df + 0.5)/(df + 0.5))`
        // with df = 1 for `beta` and df = 10 for `alpha`.
        assert_eq!(
            scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            vec![0x4025_c6f0, 0x3f24_f495, 0x3f24_f495, 0x3f24_f495],
        );
        assert_eq!(scores[0].to_bits(), idf(1, 19).to_bits());
        assert_eq!(scores[1].to_bits(), idf(10, 19).to_bits());
    }

    /// One legacy element-per-document column and one modern row-per-document
    /// column in the same query. `docCount'` and `docFreq'` are a `max_f` across
    /// columns, so a column left at element granularity poisons the blend even
    /// when the other column is fine. The whole query must score as if the legacy
    /// column had been reindexed per row.
    #[tokio::test]
    async fn test_combined_fields_mixes_legacy_and_modern_columns() {
        let vocab = ["alpha", "beta"];
        let legacy_rows: ElementRows = vec![
            vec![vec!["alpha"]; 6],
            vec![vec!["beta"]],
            vec![vec!["beta"]],
            vec![vec!["beta"]],
        ];
        let modern_rows: ElementRows = (0..4).map(|_| vec![vec!["alpha", "beta"]]).collect();

        let (legacy, _legacy_dir) =
            element_document_index(InvertedListFormatVersion::V2, &vocab, &legacy_rows).await;
        let (modern, _modern_dir) =
            element_document_index(InvertedListFormatVersion::V3, &vocab, &modern_rows).await;

        let terms = ["alpha".to_owned(), "beta".to_owned()];
        assert_eq!(
            legacy.bm25_stats_for_terms(&terms, None).await.unwrap(),
            (9, 9, vec![6, 3]),
            "the fixture must still be element-per-document",
        );
        assert_eq!(
            legacy
                .bm25_row_stats_for_terms(&terms, None, None)
                .await
                .unwrap(),
            (9, 4, vec![1, 3]),
        );
        assert_eq!(
            modern
                .bm25_row_stats_for_terms(&terms, None, None)
                .await
                .unwrap(),
            modern.bm25_stats_for_terms(&terms, None).await.unwrap(),
            "a row-per-document index must be untouched",
        );

        let columns = combined_columns(vec![legacy, modern.clone()]);
        let mixed = combined_top_k(&columns, &["alpha", "beta"], 4).await;
        // `docCount'` is the 4 rows, not the legacy column's 9 elements.
        let scorer = build_combined_bm25_scorer(
            &columns,
            &Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text),
            CombinedCorpusStats::IndexOnly,
            None,
        )
        .await
        .unwrap();
        assert_eq!(scorer.doc_count(), 4);

        let (rebuilt_legacy, _rebuilt_dir) = element_document_index(
            InvertedListFormatVersion::V3,
            &vocab,
            &as_row_documents(&legacy_rows),
        )
        .await;
        let rebuilt = combined_top_k(
            &combined_columns(vec![rebuilt_legacy, modern]),
            &["alpha", "beta"],
            4,
        )
        .await;
        assert_eq!(mixed.len(), 4);
        assert_eq!(
            mixed
                .iter()
                .map(|(row_id, score)| (*row_id, score.to_bits()))
                .collect::<Vec<_>>(),
            rebuilt
                .iter()
                .map(|(row_id, score)| (*row_id, score.to_bits()))
                .collect::<Vec<_>>(),
        );
    }

    #[derive(Default)]
    struct ReadMetrics(IoStats);

    impl MetricsCollector for ReadMetrics {
        fn record_parts_loaded(&self, _: usize) {}
        fn record_index_loads(&self, _: usize) {}
        fn record_comparisons(&self, _: usize) {}
        fn io_stats(&self) -> Option<IoStats> {
            Some(self.0.clone())
        }
    }

    #[tokio::test]
    async fn test_combined_fields_dictionary_miss_skips_document_reads() {
        let title_docs = vec![vec![vec!["needle"]]; 10_000];
        let body_docs = vec![vec![vec!["longer body text"]]; 10_000];
        let (title, _title_dir) =
            element_document_index(InvertedListFormatVersion::V3, &["needle"], &title_docs).await;
        let (body, _body_dir) =
            element_document_index(InvertedListFormatVersion::V3, &["body"], &body_docs).await;
        let columns = combined_columns(vec![title, body]);
        let params = FtsSearchParams::new().with_limit(Some(10));
        let tokens = Tokens::new(vec!["absent".to_owned()], DocType::Text);
        let scorer =
            build_combined_bm25_scorer(&columns, &tokens, CombinedCorpusStats::IndexOnly, None)
                .await
                .unwrap();
        // Measure the indexed search stage after opening dictionaries and building
        // the scorer. The absent term must not trigger any document-column I/O.
        let metrics = ReadMetrics::default();
        let (ids, scores) = combined_fields_search(
            &columns,
            &tokens,
            &params,
            Operator::Or,
            &scorer,
            Arc::new(NoFilter),
            &metrics,
        )
        .await
        .unwrap();
        assert!(ids.is_empty() && scores.is_empty());
        let stats = metrics.0.snapshot();
        assert_eq!(
            stats.bytes_read, 0,
            "dictionary miss should not load documents"
        );
        assert_eq!(stats.requests, 0, "dictionary miss should not issue reads");
    }

    #[tokio::test]
    async fn test_materialize_terms_bounded_respects_concurrency_limit_and_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        // `max_in_flight = 1`: strictly sequential, canonical order preserved.
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let out = materialize_terms_bounded((0usize..8).collect(), 2, 1, |chunk| {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            async move {
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(chunk.into_iter().map(|v| v * 10).collect())
            }
        })
        .await
        .unwrap();
        assert_eq!(out, vec![0, 10, 20, 30, 40, 50, 60, 70]);
        assert_eq!(peak.load(Ordering::SeqCst), 1);

        // `max_in_flight = 2` across 5 chunks: concurrency stays in [2, 2] and
        // out-of-order completion still yields exact canonical input order.
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let out = materialize_terms_bounded((0usize..10).collect(), 2, 2, |chunk| {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            async move {
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(cur, Ordering::SeqCst);
                let delay = if chunk[0].is_multiple_of(4) { 25 } else { 5 };
                tokio::time::sleep(Duration::from_millis(delay)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(chunk)
            }
        })
        .await
        .unwrap();
        assert_eq!(out, (0usize..10).collect::<Vec<_>>());
        assert_eq!(peak.load(Ordering::SeqCst), 2);

        // Edge cases: empty input, zero chunk_size/max_in_flight, and oversized chunk_size.
        let empty: Vec<usize> =
            materialize_terms_bounded(Vec::<usize>::new(), 0, 0, |c| async move { Ok(c) })
                .await
                .unwrap();
        assert!(empty.is_empty());
        let oversized =
            materialize_terms_bounded(vec![1usize, 2, 3], usize::MAX, 0, |c| async move { Ok(c) })
                .await
                .unwrap();
        assert_eq!(oversized, vec![1, 2, 3]);

        // Early error propagation stops dispatching trailing chunks and surfaces the error.
        let started = Arc::new(AtomicUsize::new(0));
        let err = materialize_terms_bounded((0usize..8).collect(), 2, 1, |chunk| {
            let started = Arc::clone(&started);
            async move {
                started.fetch_add(1, Ordering::SeqCst);
                if chunk[0] == 2 {
                    Err(Error::internal("injected chunk error".to_owned()))
                } else {
                    Ok(chunk)
                }
            }
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("injected chunk error"));
        assert_eq!(started.load(Ordering::SeqCst), 2);
    }

    type StoreWrapper = Arc<
        dyn Fn(Arc<dyn crate::scalar::IndexStore>) -> Arc<dyn crate::scalar::IndexStore>
            + Send
            + Sync,
    >;

    async fn build_multi_partition_v3_segment(
        partition_rows: &[Vec<(u64, Vec<&str>)>],
        store_wrapper: Option<StoreWrapper>,
    ) -> (
        Arc<super::super::super::index::InvertedIndex>,
        lance_core::utils::tempfile::TempObjDir,
    ) {
        use super::super::super::builder::{InnerBuilder, PositionRecorder};
        use super::super::super::index::{
            FTS_FORMAT_VERSION_KEY, InvertedIndex, METADATA_FILE, POSTING_BLOCK_SIZE_KEY,
            POSTING_TAIL_CODEC_KEY, PostingListBuilder, PostingTailCodec, TOKEN_SET_FORMAT_KEY,
            TokenSetFormat,
        };
        use super::super::super::tokenizer::{InvertedIndexParams, LEGACY_BLOCK_SIZE};
        use crate::scalar::IndexStore;
        use crate::scalar::lance_format::LanceIndexStore;
        use lance_core::cache::LanceCache;
        use lance_core::utils::tempfile::TempObjDir;
        use lance_io::storage::Storage;
        use std::collections::HashMap;

        let tmpdir = TempObjDir::default();
        let raw_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut part_ids = Vec::with_capacity(partition_rows.len());
        for (part_idx, rows) in partition_rows.iter().enumerate() {
            let part_id = part_idx as u64;
            part_ids.push(part_id);
            let mut builder = InnerBuilder::new(part_id, false, TokenSetFormat::default());
            let mut postings_by_term: HashMap<&str, Vec<(u32, u32)>> = HashMap::new();
            for (local_id, (row_addr, words)) in rows.iter().enumerate() {
                builder.docs.append(*row_addr, words.len() as u32);
                let mut counts: HashMap<&str, u32> = HashMap::new();
                for &word in words {
                    *counts.entry(word).or_insert(0) += 1;
                }
                for (word, freq) in counts {
                    postings_by_term
                        .entry(word)
                        .or_default()
                        .push((local_id as u32, freq));
                }
            }
            let mut sorted_terms: Vec<&str> = postings_by_term.keys().copied().collect();
            sorted_terms.sort_unstable();
            for term in sorted_terms {
                builder.tokens.get_or_add(term);
                let mut pl = PostingListBuilder::new(false);
                for (doc_id, freq) in postings_by_term.remove(term).unwrap() {
                    pl.add(doc_id, PositionRecorder::Count(freq));
                }
                builder.posting_lists.push(pl);
            }
            builder.write(raw_store.as_ref()).await.unwrap();
        }
        let params = InvertedIndexParams::default()
            .block_size(LEGACY_BLOCK_SIZE)
            .unwrap();
        let metadata = HashMap::from([
            (
                "partitions".to_owned(),
                serde_json::to_string(&part_ids).unwrap(),
            ),
            ("params".to_owned(), serde_json::to_string(&params).unwrap()),
            (
                TOKEN_SET_FORMAT_KEY.to_owned(),
                TokenSetFormat::default().to_string(),
            ),
            (
                POSTING_TAIL_CODEC_KEY.to_owned(),
                PostingTailCodec::Fixed32.as_str().to_owned(),
            ),
            (
                FTS_FORMAT_VERSION_KEY.to_owned(),
                InvertedListFormatVersion::V3.index_version().to_string(),
            ),
            (
                POSTING_BLOCK_SIZE_KEY.to_owned(),
                LEGACY_BLOCK_SIZE.to_string(),
            ),
        ]);
        let mut writer = raw_store
            .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
            .await
            .unwrap();
        writer.finish_with_metadata(metadata).await.unwrap();

        let cache = LanceCache::no_cache();
        let index = match store_wrapper {
            Some(wrap) => {
                InvertedIndex::load_with_dictionary_budget_for_test(
                    wrap(raw_store),
                    &cache,
                    64 << 20,
                    true,
                )
                .await
            }
            None => InvertedIndex::load(raw_store, None, &cache).await,
        }
        .unwrap();
        (index, tmpdir)
    }

    #[tokio::test]
    async fn test_combined_fields_chunked_and_concurrent_bit_exact() {
        use futures::FutureExt;
        use lance_core::utils::tokio::with_compute_concurrency;
        use std::num::NonZeroUsize;
        use std::sync::Mutex;

        // Build 3 columns with non-power-of-two weights >= 1.0 (1.1, 1.3, 1.7),
        // multi-segment on col0 (2 segments) and 2 partitions per segment, with
        // enough dense postings (1,800 rows across 4 common terms) to exceed
        // MIN_PARALLEL_POSTING_ENTRIES (4,096) on the multi-term queries while
        // also supporting below-threshold skewed/small queries.
        let num_rows = 1_800u64;
        let term_names: Vec<String> = (0..20).map(|i| format!("term{i}")).collect();
        let make_col_partitions = |col_idx: usize, row_range: std::ops::Range<u64>| {
            let mid = (row_range.start + row_range.end) / 2;
            let mut p0 = Vec::new();
            let mut p1 = Vec::new();
            for row in row_range {
                // Place rows in two distinct fragments so `fragments` bitmap is non-trivial.
                let row_addr = ((row / 900) << 32) | (row % 900);
                let mut words: Vec<&str> = Vec::new();
                // 4 dense terms (t0..t3) guarantee parallelizable_entries > 4,096.
                for (t_idx, name) in term_names.iter().enumerate().take(4) {
                    if (row as usize + col_idx + t_idx).is_multiple_of(2) || row < 24 {
                        words.push(name.as_str());
                        if (row as usize + t_idx).is_multiple_of(5) {
                            words.push(name.as_str());
                        }
                    }
                }
                // Sparse terms t4..t19 exercise wide 20-term queries and skewed queries.
                for (t_idx, name) in term_names.iter().enumerate().skip(4) {
                    if (row as usize + col_idx * 3 + t_idx * 7).is_multiple_of(29) {
                        words.push(name.as_str());
                    }
                }
                if words.is_empty() {
                    words.push("filler");
                }
                if row < mid {
                    p0.push((row_addr, words));
                } else {
                    p1.push((row_addr, words));
                }
            }
            vec![p0, p1]
        };

        let (col0_seg0, _d0) =
            build_multi_partition_v3_segment(&make_col_partitions(0, 0..900), None).await;
        let (col0_seg1, _d1) =
            build_multi_partition_v3_segment(&make_col_partitions(0, 900..num_rows), None).await;
        let (col1_seg0, _d2) =
            build_multi_partition_v3_segment(&make_col_partitions(1, 0..num_rows), None).await;
        let (col2_seg0, _d3) =
            build_multi_partition_v3_segment(&make_col_partitions(2, 0..num_rows), None).await;

        let columns = Arc::new(vec![
            CombinedFieldColumn {
                column: "c0".to_owned(),
                weight: 1.1_f32,
                indices: vec![col0_seg0, col0_seg1],
                stale_rows: None,
            },
            CombinedFieldColumn {
                column: "c1".to_owned(),
                weight: 1.3_f32,
                indices: vec![col1_seg0],
                stale_rows: None,
            },
            CombinedFieldColumn {
                column: "c2".to_owned(),
                weight: 1.7_f32,
                indices: vec![col2_seg0],
                stale_rows: None,
            },
        ]);

        let to_bits = |(ids, scores): (Vec<u64>, Vec<f32>)| -> Vec<(u64, u32)> {
            ids.into_iter()
                .zip(scores.into_iter().map(f32::to_bits))
                .collect()
        };

        // 1) Above-threshold 4-term + partial dictionary miss (Or & And)
        // 2) Above-threshold 20-term wide query (Or)
        // 3) Below-threshold skewed query (1 dense + 3 sparse terms, Or)
        let query_cases: Vec<(Vec<String>, Operator)> = vec![
            (
                vec![
                    "term0".to_owned(),
                    "term1".to_owned(),
                    "term2".to_owned(),
                    "term3".to_owned(),
                    "missing_term".to_owned(),
                ],
                Operator::Or,
            ),
            (
                vec![
                    "term0".to_owned(),
                    "term1".to_owned(),
                    "term2".to_owned(),
                    "term3".to_owned(),
                ],
                Operator::And,
            ),
            (term_names.clone(), Operator::Or),
            (
                vec![
                    "term0".to_owned(),
                    "term10".to_owned(),
                    "term15".to_owned(),
                    "term19".to_owned(),
                ],
                Operator::Or,
            ),
        ];

        for (query_terms, op) in query_cases {
            let tokens = Arc::new(Tokens::new(query_terms, DocType::Text));
            let scorer = Arc::new(
                build_combined_bm25_scorer(
                    columns.as_ref(),
                    tokens.as_ref(),
                    CombinedCorpusStats::IndexOnly,
                    None,
                )
                .await
                .unwrap(),
            );
            let params = Arc::new(FtsSearchParams::new().with_limit(Some(12)));

            // Baseline via deterministic single-worker fast path (`workers = 1`).
            let baseline = to_bits(
                with_compute_concurrency(
                    NonZeroUsize::new(1).unwrap(),
                    combined_fields_search(
                        columns.as_ref(),
                        tokens.as_ref(),
                        params.as_ref(),
                        op,
                        scorer.as_ref(),
                        Arc::new(NoFilter),
                        &NoOpMetricsCollector,
                    ),
                )
                .await
                .unwrap(),
            );
            assert_eq!(baseline.len(), 12);

            // Multi-chunk path (`workers = 2`) and unconstrained path must match bit-for-bit.
            let two_worker = to_bits(
                with_compute_concurrency(
                    NonZeroUsize::new(2).unwrap(),
                    combined_fields_search(
                        columns.as_ref(),
                        tokens.as_ref(),
                        params.as_ref(),
                        op,
                        scorer.as_ref(),
                        Arc::new(NoFilter),
                        &NoOpMetricsCollector,
                    ),
                )
                .await
                .unwrap(),
            );
            assert_eq!(two_worker, baseline);

            let unconstrained = to_bits(
                combined_fields_search(
                    columns.as_ref(),
                    tokens.as_ref(),
                    params.as_ref(),
                    op,
                    scorer.as_ref(),
                    Arc::new(NoFilter),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap(),
            );
            assert_eq!(unconstrained, baseline);

            // 32 concurrent searches must all agree bit-for-bit.
            let tasks = (0..32).map(|_| {
                let columns = Arc::clone(&columns);
                let tokens = Arc::clone(&tokens);
                let params = Arc::clone(&params);
                let scorer = Arc::clone(&scorer);
                tokio::spawn(async move {
                    combined_fields_search(
                        columns.as_ref(),
                        tokens.as_ref(),
                        params.as_ref(),
                        op,
                        scorer.as_ref(),
                        Arc::new(NoFilter),
                        &NoOpMetricsCollector,
                    )
                    .await
                })
            });
            for res in futures::future::try_join_all(tasks).await.unwrap() {
                assert_eq!(to_bits(res.unwrap()), baseline);
            }
        }

        // Verify `combined_fields_search_with_stable_row_ids` with a non-monotonic
        // (reversed) stable-ID mapping across both fast path and multi-chunk path,
        // and verify `prepare` receives both candidate fragments `{0, 1}`.
        let tokens = Tokens::new(
            vec![
                "term0".to_owned(),
                "term1".to_owned(),
                "term2".to_owned(),
                "term3".to_owned(),
            ],
            DocType::Text,
        );
        let scorer = build_combined_bm25_scorer(
            columns.as_ref(),
            &tokens,
            CombinedCorpusStats::IndexOnly,
            None,
        )
        .await
        .unwrap();
        let params = FtsSearchParams::new().with_limit(Some(12));
        let make_resolver = |seen: Arc<Mutex<RoaringBitmap>>| {
            FtsStableRowIdResolver::RowAddresses(Arc::new(move |fragments| {
                *seen.lock().unwrap() = fragments;
                async {
                    let lookup: FtsStableRowIdFn = Arc::new(|addr| Ok(Some(u64::MAX - addr)));
                    Ok(lookup)
                }
                .boxed()
            }))
        };
        let seen_1 = Arc::new(Mutex::new(RoaringBitmap::new()));
        let stable_1 = to_bits(
            with_compute_concurrency(
                NonZeroUsize::new(1).unwrap(),
                combined_fields_search_with_stable_row_ids(
                    columns.as_ref(),
                    &tokens,
                    &params,
                    Operator::Or,
                    &scorer,
                    Arc::new(NoFilter),
                    &NoOpMetricsCollector,
                    make_resolver(Arc::clone(&seen_1)),
                ),
            )
            .await
            .unwrap(),
        );
        let seen_2 = Arc::new(Mutex::new(RoaringBitmap::new()));
        let stable_2 = to_bits(
            with_compute_concurrency(
                NonZeroUsize::new(2).unwrap(),
                combined_fields_search_with_stable_row_ids(
                    columns.as_ref(),
                    &tokens,
                    &params,
                    Operator::Or,
                    &scorer,
                    Arc::new(NoFilter),
                    &NoOpMetricsCollector,
                    make_resolver(Arc::clone(&seen_2)),
                ),
            )
            .await
            .unwrap(),
        );
        assert_eq!(stable_1.len(), 12);
        assert_eq!(stable_1, stable_2);
        assert_eq!(*seen_1.lock().unwrap(), RoaringBitmap::from_iter([0u32, 1]));
        assert_eq!(*seen_2.lock().unwrap(), RoaringBitmap::from_iter([0u32, 1]));
    }

    #[tokio::test]
    async fn test_combined_fields_io_bounded_and_deadlock_free() {
        use crate::scalar::{IndexReader, IndexStore};
        use lance_core::deepsize::DeepSizeOf;
        use lance_derive::async_trait;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        #[derive(Default, Debug)]
        struct ProbeRecorder {
            in_flight: AtomicUsize,
            max_in_flight: AtomicUsize,
            reads: AtomicUsize,
        }

        struct ProbeReader {
            inner: Arc<dyn IndexReader>,
            recorder: Arc<ProbeRecorder>,
            delay: Duration,
        }

        #[async_trait]
        impl IndexReader for ProbeReader {
            async fn read_record_batch(
                &self,
                n: u64,
                batch_size: u64,
            ) -> Result<arrow_array::RecordBatch> {
                self.inner.read_record_batch(n, batch_size).await
            }
            async fn read_range(
                &self,
                range: std::ops::Range<usize>,
                projection: Option<&[&str]>,
            ) -> Result<arrow_array::RecordBatch> {
                self.recorder.reads.fetch_add(1, Ordering::Relaxed);
                let cur = self.recorder.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.recorder.max_in_flight.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(self.delay).await;
                let res = self.inner.read_range(range, projection).await;
                self.recorder.in_flight.fetch_sub(1, Ordering::SeqCst);
                res
            }
            async fn read_ranges(
                &self,
                ranges: &[std::ops::Range<usize>],
                projection: Option<&[&str]>,
            ) -> Result<arrow_array::RecordBatch> {
                self.recorder.reads.fetch_add(1, Ordering::Relaxed);
                let cur = self.recorder.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.recorder.max_in_flight.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(self.delay).await;
                let res = self.inner.read_ranges(ranges, projection).await;
                self.recorder.in_flight.fetch_sub(1, Ordering::SeqCst);
                res
            }
            async fn num_batches(&self, batch_size: u64) -> u32 {
                self.inner.num_batches(batch_size).await
            }
            fn num_rows(&self) -> usize {
                self.inner.num_rows()
            }
            fn schema(&self) -> &lance_core::datatypes::Schema {
                self.inner.schema()
            }
        }

        #[derive(Debug)]
        struct ProbeStore {
            inner: Arc<dyn IndexStore>,
            recorder: Arc<ProbeRecorder>,
            io_parallelism: usize,
            delay: Duration,
        }

        impl DeepSizeOf for ProbeStore {
            fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
                self.inner.deep_size_of_children(context)
            }
        }

        #[async_trait]
        impl IndexStore for ProbeStore {
            fn as_any(&self) -> &dyn std::any::Any {
                self.inner.as_any()
            }
            fn clone_arc(&self) -> Arc<dyn IndexStore> {
                Arc::new(Self {
                    inner: Arc::clone(&self.inner),
                    recorder: Arc::clone(&self.recorder),
                    io_parallelism: self.io_parallelism,
                    delay: self.delay,
                })
            }
            fn io_parallelism(&self) -> usize {
                self.io_parallelism
            }
            fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
                Arc::new(Self {
                    inner: self.inner.with_io_priority(io_priority),
                    recorder: Arc::clone(&self.recorder),
                    io_parallelism: self.io_parallelism,
                    delay: self.delay,
                })
            }
            fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
                Arc::new(Self {
                    inner: self.inner.with_io_buffer_size(bytes),
                    recorder: Arc::clone(&self.recorder),
                    io_parallelism: self.io_parallelism,
                    delay: self.delay,
                })
            }
            async fn new_index_file(
                &self,
                name: &str,
                schema: Arc<arrow_schema::Schema>,
            ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
                self.inner.new_index_file(name, schema).await
            }
            async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
                let reader = self.inner.open_index_file(name).await?;
                if name.ends_with(crate::scalar::inverted::INVERT_LIST_FILE) {
                    Ok(Arc::new(ProbeReader {
                        inner: reader,
                        recorder: Arc::clone(&self.recorder),
                        delay: self.delay,
                    }))
                } else {
                    Ok(reader)
                }
            }
            async fn copy_index_file(
                &self,
                name: &str,
                dest_store: &dyn IndexStore,
            ) -> Result<crate::scalar::IndexFile> {
                self.inner.copy_index_file(name, dest_store).await
            }
            async fn copy_index_file_to(
                &self,
                name: &str,
                new_name: &str,
                dest_store: &dyn IndexStore,
            ) -> Result<crate::scalar::IndexFile> {
                self.inner
                    .copy_index_file_to(name, new_name, dest_store)
                    .await
            }
            async fn rename_index_file(
                &self,
                name: &str,
                new_name: &str,
            ) -> Result<crate::scalar::IndexFile> {
                self.inner.rename_index_file(name, new_name).await
            }
            async fn delete_index_file(&self, name: &str) -> Result<()> {
                self.inner.delete_index_file(name).await
            }
            async fn list_files_with_sizes(&self) -> Result<Vec<crate::scalar::IndexFile>> {
                self.inner.list_files_with_sizes().await
            }
        }

        let make_rows = || {
            vec![
                vec![
                    (0u64, vec!["alpha", "beta", "gamma", "delta"]),
                    (1u64, vec!["alpha", "gamma"]),
                ],
                vec![
                    (2u64, vec!["beta", "delta"]),
                    (3u64, vec!["alpha", "beta", "delta"]),
                ],
                vec![
                    (4u64, vec!["gamma", "delta"]),
                    (5u64, vec!["alpha", "beta", "gamma"]),
                ],
            ]
        };

        let tokens = Tokens::new(
            vec![
                "alpha".to_owned(),
                "beta".to_owned(),
                "gamma".to_owned(),
                "delta".to_owned(),
            ],
            DocType::Text,
        );
        let params = FtsSearchParams::new().with_limit(Some(6));

        // Case 1: io_parallelism = 1 must never deadlock and caps posting reads at 1.
        let rec1 = Arc::new(ProbeRecorder::default());
        let wrap1: StoreWrapper = {
            let rec = Arc::clone(&rec1);
            Arc::new(move |inner| {
                Arc::new(ProbeStore {
                    inner,
                    recorder: Arc::clone(&rec),
                    io_parallelism: 1,
                    delay: Duration::from_millis(10),
                })
            })
        };
        let (idx1_a, _t1a) =
            build_multi_partition_v3_segment(&make_rows(), Some(Arc::clone(&wrap1))).await;
        let (idx1_b, _t1b) = build_multi_partition_v3_segment(&make_rows(), Some(wrap1)).await;
        let cols1 = combined_columns(vec![idx1_a, idx1_b]);
        let scorer1 =
            build_combined_bm25_scorer(&cols1, &tokens, CombinedCorpusStats::IndexOnly, None)
                .await
                .unwrap();
        // Reset recorder after scorer build so we strictly measure search I/O.
        rec1.max_in_flight.store(0, Ordering::SeqCst);
        rec1.reads.store(0, Ordering::SeqCst);
        let (ids1, _) = tokio::time::timeout(
            Duration::from_secs(10),
            combined_fields_search(
                &cols1,
                &tokens,
                &params,
                Operator::Or,
                &scorer1,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            ),
        )
        .await
        .expect("io_cap=1 search must not deadlock")
        .unwrap();
        assert_eq!(ids1.len(), 6);
        assert!(rec1.reads.load(Ordering::Relaxed) > 0);
        assert_eq!(rec1.max_in_flight.load(Ordering::SeqCst), 1);

        // Case 2: heterogeneous columns min(8, 2) = 2 (placing 8 first ensures
        // we take the min across all columns, not just the first) caps posting
        // reads at 2 and runs concurrently.
        let rec2 = Arc::new(ProbeRecorder::default());
        let wrap_par = |par: usize| -> StoreWrapper {
            let rec = Arc::clone(&rec2);
            Arc::new(move |inner| {
                Arc::new(ProbeStore {
                    inner,
                    recorder: Arc::clone(&rec),
                    io_parallelism: par,
                    delay: Duration::from_millis(15),
                })
            })
        };
        let (idx2_a, _t2a) =
            build_multi_partition_v3_segment(&make_rows(), Some(wrap_par(8))).await;
        let (idx2_b, _t2b) =
            build_multi_partition_v3_segment(&make_rows(), Some(wrap_par(2))).await;
        let cols2 = combined_columns(vec![idx2_a, idx2_b]);
        let scorer2 =
            build_combined_bm25_scorer(&cols2, &tokens, CombinedCorpusStats::IndexOnly, None)
                .await
                .unwrap();
        rec2.max_in_flight.store(0, Ordering::SeqCst);
        rec2.reads.store(0, Ordering::SeqCst);
        let (ids2, _) = tokio::time::timeout(
            Duration::from_secs(10),
            combined_fields_search(
                &cols2,
                &tokens,
                &params,
                Operator::Or,
                &scorer2,
                Arc::new(NoFilter),
                &NoOpMetricsCollector,
            ),
        )
        .await
        .expect("io_cap=2 search must not deadlock")
        .unwrap();
        assert_eq!(ids2.len(), 6);
        assert!(rec2.reads.load(Ordering::Relaxed) > 0);
        let peak2 = rec2.max_in_flight.load(Ordering::SeqCst);
        assert_eq!(
            peak2, 2,
            "expected concurrent posting reads bounded to min(8, 2) = 2, got {peak2}"
        );
    }
}
