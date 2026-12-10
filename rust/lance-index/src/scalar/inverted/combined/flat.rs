// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The unindexed `combined_fields` plan: blend the scanned column values into
//! `dl'`/`tf'` and score the rows no target column's index covers.

use std::sync::Arc;

use arrow::array::{Float32Builder, UInt64Builder};
use arrow_array::{ArrayRef, RecordBatch};
use datafusion_execution::SendableRecordBatchStream;
use datafusion_physical_plan::metrics::Time;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::{FutureExt, stream};
use lance_core::error::DataFusionResult;
use lance_core::utils::tokio::spawn_cpu;
use lance_select::RowAddrMask;

use super::super::index::{
    BlendedRows, FTS_SCHEMA, collect_flat_stats_multi, slice_into_batches,
    tokenize_and_blend_multi, tokenize_blend_and_score_multi,
};
use super::super::query::{CombinedFieldsScoring, Operator, Tokens};
use super::super::scorer::CombinedFieldsBM25Scorer;
use super::super::tokenizer::document_tokenizer::LanceTokenizer;
use super::stats::{CombinedCorpusStats, FlatFieldStats, build_combined_bm25_scorer};
use super::{CombinedFieldColumn, unique_terms};
use crate::metrics::MetricsCollector;

/// Exact cross-field BM25F search over rows that no index fully covers, scored
/// straight from their column values. Together with the indexed
/// [`combined_fields_search`](super::combined_fields_search) this covers the
/// whole dataset, with the same term deduplication and `operator` semantics.
///
/// - `input` carries `_rowid` plus every target column; `doc_col_indices` locates
///   them, in `columns` order.
/// - `stats_masks[column]` selects the rows folded into that column's corpus
///   statistics, so a row indexed for some columns is not counted twice.
/// - `emit_mask`, when set, selects the rows to emit from an unfiltered `input`.
/// - `flat_covers_whole_corpus` selects [`CombinedCorpusStats::FlatOnly`].
/// - `metrics` receives only the scorer build's index reads.
///
/// Returns the scorer alongside the stream. The whole input is consumed before
/// the first output batch, so an indexed sibling can score against the same
/// statistics.
#[allow(clippy::too_many_arguments)]
pub async fn flat_combined_fields_search_stream(
    input: SendableRecordBatchStream,
    columns: &[CombinedFieldColumn],
    doc_col_indices: Vec<usize>,
    stats_masks: &[Arc<RowAddrMask>],
    emit_mask: Option<Arc<RowAddrMask>>,
    flat_covers_whole_corpus: bool,
    tokens: &Tokens,
    tokenizer: Box<dyn LanceTokenizer>,
    scoring: impl Into<CombinedFieldsScoring>,
    target_batch_size: usize,
    elapsed_compute: Option<Time>,
    metrics: Option<&dyn MetricsCollector>,
) -> DataFusionResult<(SendableRecordBatchStream, Arc<CombinedFieldsBM25Scorer>)> {
    let scoring = scoring.into();
    let terms = unique_terms(tokens);
    debug_assert_eq!(doc_col_indices.len(), columns.len());
    debug_assert_eq!(stats_masks.len(), columns.len());
    // A query that tokenizes to nothing matches nothing, as on the indexed path.
    // The scorer is still returned, because an indexed sibling waits for it.
    if terms.is_empty() || columns.is_empty() {
        let empty = FlatFieldStats::zeros(columns.len(), 0);
        let scorer = Arc::new(
            build_combined_bm25_scorer(
                columns,
                tokens,
                CombinedCorpusStats::for_flat_scan(&empty, flat_covers_whole_corpus),
                metrics,
            )
            .boxed()
            .await?,
        );
        return Ok((
            Box::pin(RecordBatchStreamAdapter::new(
                FTS_SCHEMA.clone(),
                stream::empty::<DataFusionResult<RecordBatch>>(),
            )),
            scorer,
        ));
    }

    let input_schema = input.schema();
    // `tf'` is one value per deduplicated term, so the counter must see the same
    // deduplicated list the indexed scan scores.
    let unique_tokens = Arc::new(Tokens::new(terms.clone(), tokens.token_type().clone()));
    // Same thresholds as the single-column flat path: tokenization is CPU-bound,
    // so batches are accumulated before a task is dispatched.
    const ACCUMULATE_BYTES: usize = 256 * 1024;
    const SLICE_BYTES: usize = 512 * 1024;
    let chunked = lance_arrow::stream::rechunk_stream_by_size(
        input,
        input_schema,
        ACCUMULATE_BYTES,
        SLICE_BYTES,
    );

    let weights: Vec<f32> = columns.iter().map(|column| column.weight).collect();
    let (blended, flat_stats) = tokenize_and_blend_multi(
        chunked,
        tokenizer,
        unique_tokens,
        Arc::new(doc_col_indices),
        Arc::new(weights),
        Arc::new(stats_masks.to_vec()),
        emit_mask,
        scoring.operator == Operator::And,
        elapsed_compute.clone(),
    )
    .await?;

    // Time the scorer build and the scoring loop together.
    let post_await_start = std::time::Instant::now();
    let scorer = Arc::new(
        build_combined_bm25_scorer(
            columns,
            tokens,
            CombinedCorpusStats::for_flat_scan(&flat_stats, flat_covers_whole_corpus),
            metrics,
        )
        .boxed()
        .await?,
    );
    // `rows x terms` synchronous work, offloaded like the indexed scoring loop so a
    // large flat scan cannot hold a DataFusion worker.
    let scores = {
        let terms_for_scoring = terms.clone();
        let scorer_for_scoring = scorer.clone();
        spawn_cpu(move || {
            flat_combined_score(
                &terms_for_scoring,
                blended,
                scorer_for_scoring.as_ref(),
                scoring,
            )
        })
        .await?
    };

    let batches = slice_into_batches(scores, target_batch_size);
    if let Some(t) = &elapsed_compute {
        t.add_duration(post_await_start.elapsed());
    }
    Ok((
        Box::pin(RecordBatchStreamAdapter::new(
            FTS_SCHEMA.clone(),
            stream::iter(batches),
        )),
        scorer,
    ))
}

/// Collect per-column flat corpus statistics (`doc_counts`, `total_tokens`,
/// `doc_freqs`) for a `combined_fields` stream without retaining candidate rows.
///
/// Intended for distributed Phase-1 statistics collection over unindexed or
/// partially indexed fragments before blending a global [`CombinedFieldsBM25Scorer`].
#[allow(clippy::too_many_arguments)]
pub async fn collect_flat_combined_field_stats(
    input: SendableRecordBatchStream,
    doc_col_indices: Vec<usize>,
    stats_masks: &[Arc<RowAddrMask>],
    tokens: &Tokens,
    tokenizer: Box<dyn LanceTokenizer>,
    elapsed_compute: Option<Time>,
) -> DataFusionResult<FlatFieldStats> {
    let terms = unique_terms(tokens);
    debug_assert_eq!(doc_col_indices.len(), stats_masks.len());
    if doc_col_indices.is_empty() {
        return Ok(FlatFieldStats::zeros(0, terms.len()));
    }
    let input_schema = input.schema();
    let unique_tokens = Arc::new(Tokens::new(terms, tokens.token_type().clone()));
    const ACCUMULATE_BYTES: usize = 256 * 1024;
    const SLICE_BYTES: usize = 512 * 1024;
    let chunked = lance_arrow::stream::rechunk_stream_by_size(
        input,
        input_schema,
        ACCUMULATE_BYTES,
        SLICE_BYTES,
    );
    collect_flat_stats_multi(
        chunked,
        tokenizer,
        unique_tokens,
        Arc::new(doc_col_indices),
        Arc::new(stats_masks.to_vec()),
        elapsed_compute,
    )
    .await
}

/// Stream-score a flat `combined_fields` scan against a precomputed
/// [`CombinedFieldsBM25Scorer`], avoiding whole-corpus buffering.
///
/// Produces bit-identical `(ROW_ID, SCORE)` results to
/// [`flat_combined_fields_search_stream`] when given the same blended scorer.
#[allow(clippy::too_many_arguments)]
pub fn flat_combined_fields_search_with_scorer_stream(
    input: SendableRecordBatchStream,
    weights: Vec<f32>,
    doc_col_indices: Vec<usize>,
    emit_mask: Option<Arc<RowAddrMask>>,
    tokens: &Tokens,
    tokenizer: Box<dyn LanceTokenizer>,
    scoring: impl Into<CombinedFieldsScoring>,
    scorer: Arc<CombinedFieldsBM25Scorer>,
    target_batch_size: usize,
    elapsed_compute: Option<Time>,
) -> SendableRecordBatchStream {
    let terms = unique_terms(tokens);
    debug_assert_eq!(doc_col_indices.len(), weights.len());
    if terms.is_empty() || weights.is_empty() || scorer.doc_count() == 0 {
        return Box::pin(RecordBatchStreamAdapter::new(
            FTS_SCHEMA.clone(),
            stream::empty::<DataFusionResult<RecordBatch>>(),
        ));
    }
    let input_schema = input.schema();
    let unique_tokens = Arc::new(Tokens::new(terms.clone(), tokens.token_type().clone()));
    const ACCUMULATE_BYTES: usize = 256 * 1024;
    const SLICE_BYTES: usize = 512 * 1024;
    let chunked = lance_arrow::stream::rechunk_stream_by_size(
        input,
        input_schema,
        ACCUMULATE_BYTES,
        SLICE_BYTES,
    );
    tokenize_blend_and_score_multi(
        chunked,
        tokenizer,
        unique_tokens,
        Arc::new(terms),
        Arc::new(doc_col_indices),
        Arc::new(weights),
        emit_mask,
        scoring.into(),
        scorer,
        target_batch_size,
        elapsed_compute,
    )
}

/// Score every retained flat row from its blended `dl'`/`tf'`, emitting
/// `(ROW_ID, SCORE)` in [`FTS_SCHEMA`]. Rows the emit mask rejects or that miss
/// the query terms were already dropped by [`tokenize_and_blend_multi`].
///
/// Takes the chunks by value and drops each one as it is scored, so the blend and
/// the output arrays are never both fully resident.
fn flat_combined_score(
    terms: &[String],
    blended: Vec<BlendedRows>,
    scorer: &CombinedFieldsBM25Scorer,
    scoring: CombinedFieldsScoring,
) -> DataFusionResult<RecordBatch> {
    let num_terms = terms.len();
    let num_rows = blended.iter().map(|chunk| chunk.row_ids.len()).sum();
    let mut row_ids = UInt64Builder::with_capacity(num_rows);
    let mut scores = Float32Builder::with_capacity(num_rows);
    for chunk in blended {
        for (row, (input_row_id, dl_prime)) in
            chunk.row_ids.iter().zip(&chunk.doc_lengths).enumerate()
        {
            let tf_prime = &chunk.term_freqs[row * num_terms..(row + 1) * num_terms];
            let score: f32 = terms
                .iter()
                .zip(tf_prime)
                .map(|(term, tf)| scorer.query_weight(term) * scorer.doc_weight(*tf, *dl_prime))
                .sum();
            if score > 0.0 {
                row_ids.append_value(*input_row_id);
                scores.append_value(scoring.scale_score(score)?);
            }
        }
    }

    Ok(RecordBatch::try_new(
        FTS_SCHEMA.clone(),
        vec![
            Arc::new(row_ids.finish()) as ArrayRef,
            Arc::new(scores.finish()) as ArrayRef,
        ],
    )?)
}

#[cfg(test)]
mod tests {
    use super::super::super::tokenizer::InvertedIndexParams;
    use super::super::super::tokenizer::document_tokenizer::DocType;
    use super::super::testing::{flat_columns, flat_input, flat_scores};
    use super::*;
    use lance_select::RowAddrTreeMap;

    /// Golden `(row_id, score)` for the flat BM25F scan, compared bit-for-bit.
    ///
    /// The blend `dl' = Σ_f w_f·dl_f` and `tf'_t = Σ_f w_f·tf_f,t` accumulates in
    /// f32, which is not associative, and the corpus statistics it feeds are
    /// derived from the same rows. Any change to how or where the per-column
    /// contributions are summed has to leave these exact bits alone, so they are
    /// pinned here rather than compared with a tolerance.
    ///
    /// The fixture exercises the parts that a plausible rewrite gets wrong:
    /// non-unit and unequal weights, a row empty in one column but not the other,
    /// a null, a row empty everywhere (dropped), and a `stats_masks` entry that
    /// keeps one row out of one column's corpus totals.
    #[tokio::test]
    async fn test_flat_combined_fields_golden_scores() {
        let row_ids: Vec<u64> = (0..7).collect();
        let docs = vec![
            vec![
                Some("cat"),
                Some("dog cat"),
                None,
                Some("bird"),
                Some("cat cat dog"),
                Some(""),
                Some("cat dog bird"),
            ],
            vec![
                Some("dog"),
                None,
                Some("cat dog dog"),
                Some("fish"),
                Some("cat"),
                Some(""),
                Some("bird bird"),
            ],
        ];
        let weights = [1.0f32, 2.5];
        let columns = flat_columns(&weights);
        let tokens = Tokens::new(vec!["cat".to_string(), "dog".to_string()], DocType::Text);
        let tokenizer = InvertedIndexParams::default().build().unwrap();
        // Column 1 must not fold row 4 into its corpus totals (its index already
        // holds that row); column 0 folds everything.
        let stats_masks = vec![
            Arc::new(RowAddrMask::all_rows()),
            Arc::new(RowAddrMask::all_rows().also_block(RowAddrTreeMap::from_iter([4u64]))),
        ];

        let stream = flat_combined_fields_search_stream(
            flat_input(&row_ids, &docs, 1),
            &columns,
            vec![1, 2],
            &stats_masks,
            /*emit_mask=*/ None,
            /*flat_covers_whole_corpus=*/ false,
            &tokens,
            tokenizer,
            Operator::Or,
            3,
            None,
            None,
        )
        .await
        .unwrap()
        .0;
        let (batch_sizes, scored) = flat_scores(stream).await;

        // Row 5 is empty in both columns, so it never reaches the scorer, and row 3
        // ("bird" / "fish") carries no query term, so it scores 0 and is dropped.
        // `target_batch_size` of 3 splits the 5 survivors into 3 + 2.
        assert_eq!(batch_sizes, vec![3, 2]);
        assert_eq!(
            scored,
            vec![
                (0, 0x3f9b_c3cf),
                (1, 0x3f8f_0e96),
                (2, 0x3fa6_8e68),
                (4, 0x3f84_f2a6),
                (6, 0x3f32_7287),
            ]
        );

        // Phase-1 stats + build_combined_bm25_scorer_from_totals + streaming
        // pre-scored flat search must produce bit-identical scores.
        let collected = collect_flat_combined_field_stats(
            flat_input(&row_ids, &docs, 2),
            vec![1, 2],
            &stats_masks,
            &tokens,
            InvertedIndexParams::default().build().unwrap(),
            None,
        )
        .await
        .unwrap();
        let scorer = Arc::new(
            super::super::stats::build_combined_bm25_scorer_from_totals(
                &weights,
                &collected.doc_counts,
                &collected.total_tokens,
                &["cat".to_string(), "dog".to_string()],
                &collected.doc_freqs,
            )
            .unwrap(),
        );
        let streamed = flat_combined_fields_search_with_scorer_stream(
            flat_input(&row_ids, &docs, 2),
            weights.to_vec(),
            vec![1, 2],
            None,
            &tokens,
            InvertedIndexParams::default().build().unwrap(),
            Operator::Or,
            scorer,
            3,
            None,
        );
        let (_, streamed_scored) = flat_scores(streamed).await;
        assert_eq!(streamed_scored, scored);
    }

    /// The retained per-row payload must not grow with the number of target
    /// columns. That independence is the whole point of blending during
    /// tokenization: a `combined_fields` query over a wide column list routes the
    /// entire dataset down this path as soon as one column's index is stale, and
    /// the accumulation lives until the corpus statistics are complete.
    ///
    /// The input arrives as several batches, so this also covers the per-batch
    /// statistics fold and that the retained rows stay in scan order across chunks.
    #[tokio::test]
    async fn test_flat_combined_fields_retention_is_independent_of_column_count() {
        let row_ids: Vec<u64> = (0..64).collect();
        let column = vec![Some("cat dog bird"); 64];
        let tokens = Arc::new(Tokens::new(
            vec!["cat".to_string(), "dog".to_string(), "bird".to_string()],
            DocType::Text,
        ));
        let num_terms = tokens.len();

        let mut footprints = Vec::new();
        for num_columns in 1..=4usize {
            let docs = vec![column.clone(); num_columns];
            let (chunks, stats) = tokenize_and_blend_multi(
                flat_input(&row_ids, &docs, 5),
                InvertedIndexParams::default().build().unwrap(),
                tokens.clone(),
                Arc::new((1..=num_columns).collect()),
                Arc::new(vec![1.0; num_columns]),
                Arc::new(
                    (0..num_columns)
                        .map(|_| Arc::new(RowAddrMask::all_rows()))
                        .collect(),
                ),
                /*emit_mask=*/ None,
                /*require_all_terms=*/ false,
                None,
            )
            .await
            .unwrap();

            let retained: usize = chunks
                .iter()
                .map(|chunk| {
                    chunk.row_ids.len() * size_of::<u64>()
                        + (chunk.doc_lengths.len() + chunk.term_freqs.len()) * size_of::<f32>()
                })
                .sum();
            let retained_row_ids: Vec<u64> = chunks
                .iter()
                .flat_map(|chunk| &chunk.row_ids)
                .copied()
                .collect();
            assert!(chunks.len() > 1, "expected several chunks to fold");
            assert_eq!(retained_row_ids, row_ids);
            let rows = retained_row_ids.len();
            // 8 bytes of row id plus `dl'` and one `tf'` per term, all f32.
            assert_eq!(retained, rows * (8 + 4 * (1 + num_terms)));
            footprints.push(retained);

            // Every column sees the same three-token doc, so the statistics scale
            // with the column count while the retained payload does not.
            assert_eq!(stats.doc_counts, vec![rows; num_columns]);
            assert_eq!(stats.total_tokens, vec![3 * rows as u64; num_columns]);
            assert_eq!(stats.doc_freqs, vec![vec![rows; num_terms]; num_columns]);
        }
        assert!(footprints.windows(2).all(|pair| pair[0] == pair[1]));
    }

    /// Only the rows that can score are retained, but every non-empty row still
    /// counts toward the corpus statistics, whether or not it is retained.
    #[rstest::rstest]
    #[case::or_keeps_any_match(None, false, vec![0, 1, 2])]
    #[case::and_keeps_full_matches(None, true, vec![2])]
    #[case::emit_mask_drops_rejected_rows(Some(1), false, vec![0, 2])]
    #[tokio::test]
    async fn test_flat_combined_fields_retains_only_scorable_rows(
        #[case] blocked_row: Option<u64>,
        #[case] require_all_terms: bool,
        #[case] expected_row_ids: Vec<u64>,
    ) {
        let row_ids: Vec<u64> = (0..4).collect();
        let docs = vec![
            vec![Some("cat"), Some("bird"), Some("cat"), Some("bird")],
            vec![Some("fish"), Some("dog"), Some("dog"), Some("fish")],
        ];
        let tokens = Arc::new(Tokens::new(
            vec!["cat".to_string(), "dog".to_string()],
            DocType::Text,
        ));
        let emit_mask = blocked_row.map(|row| {
            Arc::new(RowAddrMask::all_rows().also_block(RowAddrTreeMap::from_iter([row])))
        });
        let (chunks, stats) = tokenize_and_blend_multi(
            flat_input(&row_ids, &docs, 2),
            InvertedIndexParams::default().build().unwrap(),
            tokens,
            Arc::new(vec![1, 2]),
            Arc::new(vec![1.0, 1.0]),
            Arc::new(vec![
                Arc::new(RowAddrMask::all_rows()),
                Arc::new(RowAddrMask::all_rows()),
            ]),
            emit_mask,
            require_all_terms,
            None,
        )
        .await
        .unwrap();

        let retained: Vec<u64> = chunks
            .iter()
            .flat_map(|chunk| &chunk.row_ids)
            .copied()
            .collect();
        assert_eq!(retained, expected_row_ids);
        let num_terms = 2;
        for chunk in &chunks {
            assert_eq!(chunk.doc_lengths.len(), chunk.row_ids.len());
            assert_eq!(chunk.term_freqs.len(), chunk.row_ids.len() * num_terms);
        }
        // Row 3 matches nothing and is never retained, but still counts.
        assert_eq!(stats.doc_counts, vec![4, 4]);
        assert_eq!(stats.doc_freqs, vec![vec![2, 0], vec![0, 2]]);
    }

    /// A flat scan can legitimately see no batches at all (every scanned fragment
    /// empty, or a prefilter that keeps nothing). The statistics fold still owes the
    /// caller a scorer, so it reports all-zero totals rather than nothing.
    #[tokio::test]
    async fn test_flat_combined_fields_empty_scan_still_builds_a_scorer() {
        let docs = vec![Vec::<Option<&str>>::new(), Vec::new()];
        let stream = flat_combined_fields_search_stream(
            flat_input(&[], &docs, 1),
            &flat_columns(&[1.0, 2.5]),
            vec![1, 2],
            &[
                Arc::new(RowAddrMask::all_rows()),
                Arc::new(RowAddrMask::all_rows()),
            ],
            /*emit_mask=*/ None,
            /*flat_covers_whole_corpus=*/ false,
            &Tokens::new(vec!["cat".to_string()], DocType::Text),
            InvertedIndexParams::default().build().unwrap(),
            Operator::Or,
            16,
            None,
            None,
        )
        .await
        .unwrap()
        .0;

        let (batch_sizes, scored) = flat_scores(stream).await;
        assert!(batch_sizes.is_empty());
        assert!(scored.is_empty());
    }
}
