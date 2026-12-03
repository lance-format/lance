// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

/// `(row_id, doc_index, score)` per hit of a list-element FTS scan.
async fn element_fts_results(
    dataset: &Dataset,
    query: FtsQuery,
    limit: Option<i64>,
) -> Vec<(u64, u32, f32)> {
    fts_hit_rows(dataset, query, limit)
        .await
        .into_iter()
        .map(|(row_id, coordinates, score)| {
            assert_eq!(
                coordinates.len(),
                1,
                "a list-element FTS hit carries one coordinate"
            );
            (row_id, coordinates[0], score)
        })
        .collect()
}

/// Panics unless every hit scores the same, so the tiebreak alone orders them.
fn assert_tied_scores<T>(hits: &[T], score: impl Fn(&T) -> f32) {
    let top_score = score(&hits[0]);
    assert!(
        hits.iter().all(|hit| (score(hit) - top_score).abs() < 1e-6),
        "premise: every document must tie on score"
    );
}

#[tokio::test]
async fn test_match_query_tie_is_a_stable_prefix_across_limits() {
    // A match query has no compound scorer, so the top-k comes from the WAND
    // collector, the cross-partition merge, and `search_prepared_segments`.

    // The tie band is capped at `limit + SCORE_FLOOR_BUFFER` candidates, so the
    // 128 buffer sets it for limits 1 and 5 and the limit sets it for 129 and 200.
    const NUM_ROWS: usize = 384;
    let dataset = tied_single_term_dataset(NUM_ROWS, 128).await;

    let query: FtsQuery = MatchQuery::new("common".to_owned())
        .with_column(Some("text".to_owned()))
        .into();
    let exhaustive = compound_fts_results(&dataset, query.clone(), None).await;
    assert_eq!(exhaustive.len(), NUM_ROWS);
    assert_tied_scores(&exhaustive, |(_, score)| *score);
    let row_ids = exhaustive
        .iter()
        .map(|(row_id, _)| *row_id)
        .collect::<Vec<_>>();
    let mut ascending = row_ids.clone();
    ascending.sort_unstable();
    assert_eq!(row_ids, ascending, "tied hits must come back by row_id ASC");

    assert_compound_fts_top_k(&dataset, query.clone(), &[1, 5, 129, 200]).await;

    const PAGE: usize = 50;
    let mut paged: Vec<u64> = Vec::new();
    for offset in (0..200).step_by(PAGE) {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(Some(PAGE as i64), Some(offset as i64))
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        paged.extend(batch[ROW_ID].as_primitive::<UInt64Type>().values().iter());
    }
    assert_eq!(
        paged,
        row_ids[..200],
        "pages must tile the result without gaps"
    );

    assert!(
        compound_fts_results(&dataset, query.clone(), Some(0))
            .await
            .is_empty()
    );
}

#[tokio::test]
async fn test_match_query_tie_is_a_stable_prefix_with_unindexed_rows() {
    // Rows appended after indexing are scored on the flat path, so top-k merges
    // indexed and flat hits. Limit 4 cuts inside the 16 indexed rows; limits 17
    // and 30 cut inside the appended rows.
    const INDEXED_ROWS: usize = 16;
    const APPENDED_ROWS: usize = 16;
    let batch = arrow_array::record_batch!(("text", Utf8, vec!["common"; INDEXED_ROWS])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", false).await;
    let appended =
        arrow_array::record_batch!(("text", Utf8, vec!["common"; APPENDED_ROWS])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            Some(WriteParams {
                max_rows_per_file: 8,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let query: FtsQuery = MatchQuery::new("common".to_owned())
        .with_column(Some("text".to_owned()))
        .into();
    let exhaustive = compound_fts_results(&dataset, query.clone(), None).await;
    assert_eq!(exhaustive.len(), INDEXED_ROWS + APPENDED_ROWS);
    assert_compound_fts_top_k(&dataset, query.clone(), &[1, 4, 17, 30]).await;
}

#[tokio::test]
async fn test_match_query_zero_score_tie_is_a_stable_prefix_when_all_rows_are_indexed() {
    // With every row indexed the indexed leaf is the whole plan, so its order is
    // the index collector's order over pre-boost scores. A zero boost makes the
    // final scores equal, so the plan has to order the kept rows by row_id.
    let batch =
        arrow_array::record_batch!(("text", Utf8, vec!["common filler filler filler", "common"]))
            .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", false).await;

    let row_ids = |hits: &[(u64, f32)]| hits.iter().map(|(row_id, _)| *row_id).collect::<Vec<_>>();
    let query = compound_match_query("common", "text", 0.0);

    let top_two = compound_fts_results(&dataset, query.clone(), Some(2)).await;
    assert_tied_scores(&top_two, |(_, score)| *score);
    assert_eq!(row_ids(&top_two), vec![0, 1]);

    let top_one = compound_fts_results(&dataset, query.clone(), Some(1)).await;
    assert_eq!(
        top_one,
        top_two[..1],
        "top-1 must be the first hit of top-2"
    );

    let mut paged = Vec::new();
    for offset in 0..2 {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(Some(1), Some(offset))
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        paged.extend(
            batch[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        );
    }
    assert_eq!(
        paged,
        vec![0, 1],
        "pages of one row tile the ordered result"
    );
}

/// An offset with no limit gives the leaves no candidate budget, so the plan has
/// to order the source before `GlobalLimitExec` skips into it. A zero boost puts
/// the leaf order and the final order apart, and the pages then overlap.
#[rstest]
#[case::zero_boost(0.0)]
#[case::unit_boost(1.0)]
#[tokio::test]
async fn test_match_query_offset_only_pages_tile_an_ordered_result(#[case] boost: f32) {
    let batch =
        arrow_array::record_batch!(("text", Utf8, vec!["common filler filler filler", "common"]))
            .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", false).await;

    let query = compound_match_query("common", "text", boost);
    let ordered = compound_fts_results(&dataset, query.clone(), Some(2)).await;
    if boost == 0.0 {
        assert_tied_scores(&ordered, |(_, score)| *score);
        assert_eq!(
            ordered
                .iter()
                .map(|(row_id, _)| *row_id)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    for offset in 0..2 {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(None, Some(offset))
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
        let scores = batch[SCORE_COL].as_primitive::<Float32Type>().values();
        let page = (0..batch.num_rows())
            .map(|row| (row_ids[row], scores[row]))
            .collect::<Vec<_>>();
        assert_eq!(
            scored_row_bits(&page),
            scored_row_bits(&ordered[offset as usize..]),
            "the page from offset {offset} must be the tail of the ordered result"
        );
    }
}

#[rstest]
#[case::zero_boost(0.0, 0)]
#[case::underflow_boost(f32::from_bits(1), 0)]
#[case::overflow_boost(f32::MAX, 40)]
#[tokio::test]
async fn test_match_query_zero_score_tie_is_a_stable_prefix_with_an_unindexed_row(
    #[case] boost: f32,
    #[case] filler_rows: usize,
) {
    // A zero boost or a positive boost that underflows/overflows distinct raw
    // BM25 scores into one equal final score leaves the tiebreak to order them.
    // The appended row is scored outside the index, so top-k merges an indexed
    // arm with an unindexed one.
    let mut indexed_texts = vec!["common filler filler filler", "common"];
    indexed_texts.resize(2 + filler_rows, "zebra zebra zebra zebra");
    let indexed = arrow_array::record_batch!(("text", Utf8, indexed_texts)).unwrap();
    let schema = indexed.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![indexed].into_iter().map(Ok), schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    create_fragmented_fts_index(&mut dataset, "text", false).await;
    let appended = arrow_array::record_batch!(("text", Utf8, vec!["common"])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            None,
        )
        .await
        .unwrap();

    // A row id combines its fragment id with the row offset in that fragment,
    // so the appended row's id is not its position in the dataset. Read it.
    let appended_row_id = {
        let mut scan = dataset.scan();
        scan.with_row_id();
        let rows = scan.try_into_batch().await.unwrap();
        rows[ROW_ID]
            .as_primitive::<UInt64Type>()
            .value(rows.num_rows() - 1)
    };
    let expected = vec![0, 1, appended_row_id];

    let query = compound_match_query("common", "text", boost);
    let row_ids = |hits: &[(u64, f32)]| hits.iter().map(|(row_id, _)| *row_id).collect::<Vec<_>>();

    let top_two = compound_fts_results(&dataset, query.clone(), Some(2)).await;
    assert!(
        top_two.iter().all(|(_, score)| *score == top_two[0].1),
        "premise: boost {boost:e} must collapse both scores to one equal value: {top_two:?}"
    );
    assert_eq!(row_ids(&top_two), expected[..2]);

    let top_three = compound_fts_results(&dataset, query.clone(), Some(3)).await;
    assert_eq!(row_ids(&top_three), expected);

    let mut paged = Vec::new();
    for offset in 0..3 {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(Some(1), Some(offset))
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        paged.extend(
            batch[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        );
    }
    assert_eq!(
        paged, expected,
        "pages of one row must tile the ordered result"
    );

    // The same dataset with an offset and no fetch: each page is the tail of the
    // ordered result from its offset.
    for offset in 0..3 {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap()
            .limit(None, Some(offset))
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let page = batch[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(
            page,
            expected[offset as usize..],
            "the page from offset {offset} must be the tail of the ordered result"
        );
    }
}

/// A boost of 0.0 scores every hit alike, and the tie order picks the page. Each
/// fragment holds its worst-scoring document at its lowest row address.
#[tokio::test]
async fn test_match_query_zero_boost_orders_by_row_id_and_bounds_the_leaf_walk() {
    const ROWS: usize = 128;
    const LIMIT: i64 = 5;

    // Fragment 0 is indexed and owns the lowest row addresses, fragment 1 is left
    // unindexed so its hits arrive through the flat arm, and fragment 2 is
    // indexed and owns the highest. In each fragment only the first row carries
    // filler terms, so a fragment's lowest address is its worst BM25 hit.
    let fragment = || {
        let texts = std::iter::once("common filler filler filler".to_string())
            .chain(std::iter::repeat_n("common".to_string(), ROWS - 1))
            .collect::<Vec<_>>();
        arrow_array::record_batch!(("text", Utf8, texts)).unwrap()
    };
    let batches = vec![fragment(), fragment(), fragment()];
    let schema = batches[0].schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: ROWS,
            max_rows_per_group: ROWS,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragment_ids = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    create_fragmented_fts_index_with_groups(
        &mut dataset,
        "text",
        false,
        vec![vec![fragment_ids[0]], vec![fragment_ids[2]]],
    )
    .await;

    // Tied results page through in row address order.
    let mut scan = dataset.scan();
    scan.with_row_id();
    let expected = scan.try_into_batch().await.unwrap()[ROW_ID]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();

    let query = compound_match_query("common", "text", 0.0);
    let row_ids = |hits: &[(u64, f32)]| hits.iter().map(|(row_id, _)| *row_id).collect::<Vec<_>>();

    // Premise: BM25 order and address order disagree.
    let scored = compound_fts_results(
        &dataset,
        compound_match_query("common", "text", 1.0),
        Some(LIMIT),
    )
    .await;
    assert_ne!(
        row_ids(&scored)[0],
        expected[0],
        "premise: the best BM25 hit must not be the lowest row address, got {scored:?}"
    );

    for limit in [1_i64, LIMIT, (ROWS + 2) as i64] {
        let hits = compound_fts_results(&dataset, query.clone(), Some(limit)).await;
        assert_tied_scores(&hits, |(_, score)| *score);
        assert_eq!(
            row_ids(&hits),
            expected[..limit as usize],
            "a zero-boost page at limit {limit} must be the first row addresses, indexed and unindexed"
        );
    }

    // The leaf keeps its limit and stops at the k-th row address.
    let stats = Arc::new(Mutex::new(None));
    let captured = stats.clone();
    let mut scan = dataset.scan();
    scan.with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .limit(Some(LIMIT), None)
        .unwrap()
        .scan_stats_callback(Arc::new(move |summary| {
            *captured.lock().unwrap() = Some(summary.clone());
        }));
    let page = scan.try_into_batch().await.unwrap();
    assert_eq!(page.num_rows(), LIMIT as usize);
    let summary = stats.lock().unwrap().take().unwrap();
    assert!(
        summary.index_comparisons <= 2 * (LIMIT as usize + 1),
        "a zero-boost leaf must stop at the k-th row address, got {} comparisons for {} matches per indexed fragment",
        summary.index_comparisons,
        ROWS
    );
}

#[tokio::test]
async fn test_match_query_tie_is_a_stable_prefix_without_an_index() {
    // With no FTS index every hit is scored on the flat path, and the leaf top-k
    // is a `SortExec` over an unordered scan. Limits 9 and 33 span more than one
    // of the eight fragments.
    const NUM_ROWS: usize = 64;
    let batch = arrow_array::record_batch!(("text", Utf8, vec!["common"; NUM_ROWS])).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 8);

    let query: FtsQuery = MatchQuery::new("common".to_owned())
        .with_column(Some("text".to_owned()))
        .into();
    // An unlimited flat plan has no top-k, so it returns the tied hits unordered.
    let mut expected = fts_hit_rows(&dataset, query.clone(), None).await;
    assert_eq!(expected.len(), NUM_ROWS);
    assert_tied_scores(&expected, |(_, _, score)| *score);
    expected.sort_unstable_by_key(|(row_id, _, _)| *row_id);

    assert_fts_top_k_prefix(&dataset, query.clone(), &[1, 9, 33], &expected).await;
}

fn tag_lists(rows: &[&[&str]]) -> ArrayRef {
    let mut builder = GenericListBuilder::<i32, _>::new(GenericStringBuilder::<i32>::new());
    for row in rows {
        for value in *row {
            builder.values().append_value(value);
        }
        builder.append(true);
    }
    Arc::new(builder.finish())
}

#[tokio::test]
async fn test_element_fts_tie_is_a_stable_prefix_with_unindexed_rows() {
    // Every element repeats the query term, so hits tie on score. A row_id
    // covers three results, so `doc_index` orders them, on the union of indexed
    // and flat hits as well.
    let indexed = RecordBatch::try_from_iter(vec![(
        "tags",
        tag_lists(&[&["alpha", "alpha", "alpha"], &["alpha", "alpha", "alpha"]]),
    )])
    .unwrap();
    let schema = indexed.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![indexed].into_iter().map(Ok), schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement),
            true,
        )
        .await
        .unwrap();
    let appended =
        RecordBatch::try_from_iter(vec![("tags", tag_lists(&[&["alpha", "alpha", "alpha"]]))])
            .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![appended].into_iter().map(Ok), schema),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let query: FtsQuery = MatchQuery::new("alpha".to_owned())
        .with_column(Some("tags".to_owned()))
        .with_document_granularity(DocumentGranularity::ListElement)
        .into();
    let exhaustive = element_fts_results(&dataset, query.clone(), None).await;
    assert_eq!(exhaustive.len(), 9, "three elements in each of three rows");
    assert_tied_scores(&exhaustive, |(_, _, score)| *score);
    let keys = exhaustive
        .iter()
        .map(|(row_id, doc_index, _)| (*row_id, *doc_index))
        .collect::<Vec<_>>();
    let mut ascending = keys.clone();
    ascending.sort_unstable();
    assert_eq!(
        keys, ascending,
        "tied element hits must come back by (row_id, doc_index) ASC"
    );

    assert_compound_fts_top_k(&dataset, query.clone(), &[1, 2, 4, 7]).await;
}
