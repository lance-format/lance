// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The indexed `combined_fields` entry point: load every term's postings across
//! the target columns, merge them into the shared row-id space, and rank them
//! with MAXSCORE.

use std::cmp::Reverse;
use std::sync::Arc;

use futures::future::try_join_all;
use lance_core::utils::tokio::spawn_cpu;
use lance_core::{Error, Result};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::super::query::{CombinedFieldsScoring, FtsSearchParams, FtsStableRowIdResolver, Tokens};
use super::super::scorer::CombinedFieldsBM25Scorer;
use super::cursor::{LoadedSource, MaterializedTerm, build_materialized_term};
use super::maxscore::{combined_maxscore, combined_maxscore_with_row_order};
use super::{CombinedFieldColumn, unique_terms};
use crate::metrics::MetricsCollector;
use crate::prefilter::PreFilter;
use crate::vector::graph::OrderedFloat;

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
    if columns
        .iter()
        .flat_map(|column| &column.indices)
        .any(|index| {
            crate::scalar::lance_format::index_payload_budget(index.store.as_ref()).is_some()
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

    // Load every partition's docs and matching term postings concurrently,
    // then assemble `loaded` and `length_sources` in canonical
    // column → index → partition order so `dl'` and `tf'` float sums remain
    // bit-identical to the sequential load order.
    let io_stats = metrics.io_stats().map(|s| s.recorder());
    let mut partition_tasks = Vec::new();
    let mut has_matching_terms = false;
    for column in columns {
        let weight = column.weight;
        for index in &column.indices {
            let mask_seg = index.restrict_mask(mask.clone());
            for partition in &index.partitions {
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
                    let posting_futs = term_token_ids.into_iter().map(|(term_index, token_id)| {
                        let partition = partition.clone();
                        async move {
                            let posting = partition
                                .inverted_list
                                .posting_list(token_id, false, metrics)
                                .await?;
                            Result::Ok((term_index, posting))
                        }
                    });
                    let (docs, postings) = tokio::try_join!(
                        partition.docs.address_keyed_with_io_stats(io_stats),
                        try_join_all(posting_futs),
                    )?;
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
    let mut partition_results = try_join_all(partition_tasks).await?;
    let stable_row_id = if let Some(resolver) = stable_resolver {
        let fragments = if resolver.needs_fragment_scope() {
            let (fragments, ready_partitions) = spawn_cpu(move || {
                let mut fragments = RoaringBitmap::new();
                for (_, docs, _, mask, postings) in &partition_results {
                    if postings.iter().any(|(_, posting)| !posting.is_empty()) {
                        docs.extend_candidate_fragments(mask.as_ref(), &mut fragments);
                    }
                }
                Result::Ok((fragments, partition_results))
            })
            .await?;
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

    let scorer = Arc::new(scorer.clone());
    spawn_cpu(move || {
        // A segment that may not report `row_id` can still hold a stale length for it.
        // Skip partitions whose closed `[min_addr, max_addr]` range cannot contain
        // `row_id` before probing `AddressDocIdLookup`.
        let dl_prime = |row_id: u64| -> f32 {
            let mut sum = 0.0_f32;
            for (weight, docs, mask, bounds) in &length_sources {
                if let Some((min_addr, max_addr)) = *bounds
                    && (row_id < min_addr || row_id > max_addr)
                {
                    continue;
                }
                if mask.selected(row_id) {
                    sum += weight * docs.doc_length_at(row_id) as f32;
                }
            }
            sum
        };
        let mut cursors: Vec<MaterializedTerm> = if terms.len() > 1 {
            terms
                .par_iter()
                .zip(loaded.into_par_iter())
                .map(|(term, sources)| build_materialized_term(term, sources, &scorer))
                .collect()
        } else {
            terms
                .iter()
                .zip(loaded)
                .map(|(term, sources)| build_materialized_term(term, sources, &scorer))
                .collect()
        };
        if let Some(stable_row_id) = stable_row_id {
            let (top, _) = combined_maxscore_with_row_order(
                &mut cursors,
                dl_prime,
                limit,
                scoring,
                &scorer,
                true,
                |stored| Ok(stable_row_id(stored)?.map(|id| (id, stored))),
            )?;
            Ok(top
                .into_sorted_vec()
                .into_iter()
                .map(|Reverse(doc)| (doc.row_id.0.1, doc.score.0))
                .unzip())
        } else {
            let (top, _) = combined_maxscore(&mut cursors, dl_prime, limit, scoring, &scorer)?;
            Ok(top
                .into_sorted_vec()
                .into_iter()
                .map(|Reverse(doc)| (doc.row_id.0, doc.score.0))
                .unzip())
        }
    })
    .await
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
}
