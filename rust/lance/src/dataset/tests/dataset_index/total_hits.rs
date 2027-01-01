// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::scanner::{
    HitRelation, MetadataAccessError, MetadataExecutionError, MetadataRequest, TotalHits,
    TrackTotalHits,
};
use std::num::NonZeroU64;

/// Normalize only the order of rows having exactly the same score. A changed
/// score rank, a missing row, and an extra occurrence remain observable.
fn normalize_ranked_rows(batches: &[RecordBatch]) -> Vec<(u32, i32)> {
    let mut rows = Vec::new();
    for batch in batches {
        let scores = batch
            .column_by_name(SCORE_COL)
            .unwrap()
            .as_primitive::<Float32Type>();
        let ids = batch
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>();
        rows.extend(
            scores
                .values()
                .iter()
                .zip(ids.values())
                .map(|(score, id)| (score.to_bits(), *id)),
        );
    }
    for group in rows.chunk_by_mut(|a, b| a.0 == b.0) {
        group.sort_unstable_by_key(|row| row.1);
    }
    rows
}

#[rstest]
#[tokio::test]
async fn fts_total_hits_visible_text_oracle(#[values(false, true)] stable: bool) {
    let mut dataset = restricted_match_dataset(
        &[
            vec![
                (0, Some("red red")),
                (1, Some("red blue")),
                (2, Some("gone")),
            ],
            vec![(3, Some("blue")), (4, Some("red blue")), (5, None)],
        ],
        0,
        stable,
    )
    .await;
    create_fragmented_fts_index(&mut dataset, "text", false).await;
    dataset.delete("id = 2").await.unwrap();
    let tail = arrow_array::record_batch!(
        ("id", Int32, [6, 7]),
        ("text", Utf8, [Some("tail"), Some("blue")])
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
            None,
        )
        .await
        .unwrap();

    // Calculate expected values from a full unranked walk of this pinned view.
    // The fixture vocabulary consists entirely of lowercase, non-stop words.
    let rows = dataset.scan().try_into_batch().await.unwrap();
    let ids = rows
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>();
    let texts = rows.column_by_name("text").unwrap().as_string::<i32>();
    for (query_text, minimum_id, limit, offset) in [
        ("red red", None, 1, 0),
        ("red blue", None, 1, 20),
        ("red blue", None, 8, 0),
        ("tail", None, 0, 0),
        ("red tail", None, 1, 0),
        ("gone", None, 1, 0),
        ("red blue", Some(4), 1, 0),
        ("red blue", Some(30), 1, 0),
    ] {
        let expected = ids
            .values()
            .iter()
            .zip(texts.iter())
            .filter(|(id, text)| {
                minimum_id.is_none_or(|min_id| **id >= min_id)
                    && text.is_some_and(|text| {
                        text.split_whitespace()
                            .any(|term| query_text.split_whitespace().any(|q| q == term))
                    })
            })
            .count() as u64;
        let mut scan = dataset.scan();
        let query = if query_text == "red tail" {
            let should = query_text.split_whitespace().map(|term| {
                (
                    Occur::Should,
                    MatchQuery::new(term.into())
                        .with_column(Some("text".into()))
                        .into(),
                )
            });
            FullTextSearchQuery::new_query(BooleanQuery::new(should).into())
        } else {
            FullTextSearchQuery::new(query_text.to_owned())
                .with_column("text".into())
                .unwrap()
        };
        scan.full_text_search(query).unwrap();
        if let Some(minimum_id) = minimum_id {
            scan.filter(&format!("id >= {minimum_id}"))
                .unwrap()
                .prefilter(true);
        }
        scan.limit(Some(limit), Some(offset)).unwrap();
        let legacy = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let modes = [
            TrackTotalHits::Exact,
            TrackTotalHits::UpTo(NonZeroU64::new(expected.saturating_sub(1).max(1)).unwrap()),
            TrackTotalHits::UpTo(NonZeroU64::new(expected.max(1)).unwrap()),
            TrackTotalHits::UpTo(NonZeroU64::new(expected + 1).unwrap()),
        ];
        for mode in modes {
            let mut result = scan
                .try_into_stream_with_metadata(MetadataRequest { total_hits: mode })
                .await
                .unwrap();
            assert!(matches!(
                result.metadata(),
                Err(MetadataAccessError::Pending)
            ));
            let batches = result.by_ref().try_collect::<Vec<_>>().await.unwrap();
            assert_eq!(
                normalize_ranked_rows(&legacy),
                normalize_ranked_rows(&batches),
                "{query_text}"
            );
            let total = match mode {
                TrackTotalHits::UpTo(cap) if expected >= cap.get() => TotalHits {
                    value: cap.get(),
                    relation: HitRelation::GreaterThanOrEqual,
                },
                _ => TotalHits {
                    value: expected,
                    relation: HitRelation::Exact,
                },
            };
            assert_eq!(
                result.metadata().unwrap().total_hits,
                Some(total),
                "{query_text}"
            );
        }
    }
}

#[tokio::test]
async fn fts_total_hits_rejects_unproven_predicates_before_stream() {
    let dataset = restricted_match_dataset(&[vec![(1, Some("red blue"))]], 1, false).await;
    let red = MatchQuery::new("red".into()).with_column(Some("text".into()));
    let excluded: FtsQuery = BooleanQuery::new([
        (Occur::Should, red.clone().into()),
        (Occur::MustNot, red.clone().into()),
    ])
    .into();
    for query in [
        red.clone().with_operator(Operator::And).into(),
        red.clone().with_fuzziness(Some(1)).into(),
        PhraseQuery::new("red blue".into())
            .with_column(Some("text".into()))
            .into(),
        excluded,
    ] {
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new_query(query))
            .unwrap();
        let result = scan
            .try_into_stream_with_metadata(MetadataRequest {
                total_hits: TrackTotalHits::Exact,
            })
            .await;
        assert!(matches!(
            result,
            Err(MetadataExecutionError::UnsupportedMetadata(_))
        ));
    }
    let mut scan = dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new_query(red.into()))
        .unwrap()
        .filter("id > 0")
        .unwrap()
        .prefilter(false);
    assert!(matches!(
        scan.try_into_stream_with_metadata(MetadataRequest {
            total_hits: TrackTotalHits::Exact
        })
        .await,
        Err(MetadataExecutionError::UnsupportedMetadata(_))
    ));
    scan.filter("_score > 0").unwrap().prefilter(true);
    assert!(matches!(
        scan.try_into_stream_with_metadata(
            MetadataRequest::new().track_total_hits(TrackTotalHits::Exact)
        )
        .await,
        Err(MetadataExecutionError::UnsupportedMetadata(_))
    ));
}

/// Query membership from the producing snapshot's visible text, including the
/// stable or physical row identity that a ranked result must actually return.
async fn matching_row_ids(view: &Dataset, term: &str) -> Vec<u64> {
    let batch = view
        .scan()
        .project(&["text"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let mut matches = batch["text"]
        .as_string::<i32>()
        .iter()
        .zip(batch[ROW_ID].as_primitive::<UInt64Type>().values())
        .filter_map(|(text, id)| {
            text.is_some_and(|text| text.split_whitespace().any(|word| word == term))
                .then_some(*id)
        })
        .collect::<Vec<_>>();
    matches.sort_unstable();
    matches
}

async fn assert_fts_membership_and_total(view: &Dataset, term: &str) {
    let expected = matching_row_ids(view, term).await;
    let query = FullTextSearchQuery::new(term.to_owned())
        .with_column("text".into())
        .unwrap();
    let mut scan = view.scan();
    scan.full_text_search(query).unwrap().with_row_id();
    for mode in [
        TrackTotalHits::Exact,
        TrackTotalHits::UpTo(NonZeroU64::new(2).unwrap()),
    ] {
        let mut result = scan
            .try_into_stream_with_metadata(MetadataRequest { total_hits: mode })
            .await
            .unwrap();
        let mut rows = Vec::new();
        while let Some(batch) = result.try_next().await.unwrap() {
            rows.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
        }
        rows.sort_unstable();
        assert_eq!(rows, expected);
        let total = match mode {
            TrackTotalHits::UpTo(cap) if cap.get() <= expected.len() as u64 => TotalHits {
                value: cap.get(),
                relation: HitRelation::GreaterThanOrEqual,
            },
            _ => TotalHits {
                value: expected.len() as u64,
                relation: HitRelation::Exact,
            },
        };
        assert_eq!(result.metadata().unwrap().total_hits, Some(total));
    }
}

#[tokio::test]
async fn fts_total_hits_after_compaction_with_deferred_remap() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;

    let mut view = restricted_match_dataset(
        &[
            vec![(0, Some("red")), (1, Some("red"))],
            vec![(2, Some("red")), (3, Some("blue"))],
        ],
        2,
        false,
    )
    .await;
    let old_rows = matching_row_ids(&view, "red").await;
    let index = view.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(index.len(), 1);
    view.delete("id = 0").await.unwrap();
    let rewrite = compact_files(
        &mut view,
        CompactionOptions {
            target_rows_per_fragment: 128,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(rewrite.fragments_removed, 2);
    assert_eq!(rewrite.fragments_added, 1);
    assert!(
        view.load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(
        view.load_indices_by_name("text_idx").await.unwrap()[0].uuid,
        index[0].uuid
    );
    let current = matching_row_ids(&view, "red").await;
    assert_eq!(current.len(), 2);
    assert!(current.iter().all(|row| !old_rows.contains(row)));
    assert_fts_membership_and_total(&view, "red").await;
}

#[tokio::test]
async fn fts_total_hits_stable_id_overlay_committed_after_first_batch() {
    use crate::dataset::tests::dataset_overlay_index_masking::commit_overlay;
    use lance_table::format::overlay::OverlayCoverage;

    let before = restricted_match_dataset(
        &[
            vec![(0, Some("red")), (1, Some("red")), (2, Some("blue"))],
            vec![(3, Some("red")), (4, None)],
        ],
        2,
        true,
    )
    .await;
    let original_matches = matching_row_ids(&before, "red").await;
    assert_eq!(original_matches.len(), 3);
    let query = FullTextSearchQuery::new("red".into())
        .with_column("text".into())
        .unwrap();
    let mut pinned = before
        .scan()
        .full_text_search(query)
        .unwrap()
        .with_row_id()
        .limit(Some(1), None)
        .unwrap()
        .try_into_stream_with_metadata(MetadataRequest {
            total_hits: TrackTotalHits::Exact,
        })
        .await
        .unwrap();
    let first = pinned.try_next().await.unwrap().unwrap();
    assert_eq!(first.num_rows(), 1);
    assert!(original_matches.contains(&first[ROW_ID].as_primitive::<UInt64Type>().value(0)));
    assert!(matches!(
        pinned.metadata(),
        Err(MetadataAccessError::Pending)
    ));

    // Rows 0 and 1 stop matching. Row 2 now matches with its original stable
    // ID. Publish this version after the only page, before EOF drives counting.
    let after = commit_overlay(
        before.clone(),
        "total_hits_flip",
        0,
        &[1],
        OverlayCoverage::dense([0, 1, 2].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["blue", "blue", "red"]))],
    )
    .await;
    assert!(after.version().version > before.version().version);
    let original_nonmatch = matching_row_ids(&before, "blue").await;
    let updated_matches = matching_row_ids(&after, "red").await;
    assert_eq!(updated_matches.len(), 2);
    assert_eq!(original_nonmatch.len(), 1);
    assert!(updated_matches.contains(&original_nonmatch[0]));
    assert_fts_membership_and_total(&after, "red").await;
    assert_fts_membership_and_total(&after, "blue").await;
    assert_eq!(
        pinned.finish().await.unwrap().total_hits,
        Some(TotalHits {
            value: original_matches.len() as u64,
            relation: HitRelation::Exact
        })
    );
}

#[rstest]
#[tokio::test]
async fn fts_total_hits_custom_stop_words(#[values(false, true)] with_unindexed_rows: bool) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["the red", "the blue", "red", "green"])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    // The custom list replaces the built-in one: "the" is indexed, "red" is not.
    let params = InvertedIndexParams::default().custom_stop_words(Some(vec!["red".to_owned()]));
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    if with_unindexed_rows {
        let tail = arrow_array::record_batch!(
            ("id", Int32, [4, 5]),
            ("text", Utf8, ["the end", "red green"])
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(tail.clone())], tail.schema()),
                None,
            )
            .await
            .unwrap();
    }
    assert!(!matching_row_ids(&dataset, "the").await.is_empty());
    assert_fts_membership_and_total(&dataset, "the").await;
    assert_fts_membership_and_total(&dataset, "green").await;

    // A stop word matches nothing, and the total agrees.
    let query = FullTextSearchQuery::new("red".to_owned())
        .with_column("text".into())
        .unwrap();
    let mut scan = dataset.scan();
    scan.full_text_search(query).unwrap();
    let mut result = scan
        .try_into_stream_with_metadata(MetadataRequest {
            total_hits: TrackTotalHits::Exact,
        })
        .await
        .unwrap();
    let batches = result.by_ref().try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    assert_eq!(
        result.metadata().unwrap().total_hits,
        Some(TotalHits {
            value: 0,
            relation: HitRelation::Exact
        })
    );
}

#[tokio::test]
async fn fts_count_rows_counts_matches_once_across_terms() {
    let dataset = restricted_match_dataset(
        &[
            vec![(0, Some("red red")), (1, Some("red blue")), (2, None)],
            vec![(3, Some("blue")), (4, Some("green")), (5, Some(""))],
        ],
        2,
        false,
    )
    .await;
    let should = ["red", "blue", "red", "absent"].map(|term| {
        (
            Occur::Should,
            MatchQuery::new(term.into())
                .with_column(Some("text".into()))
                .into(),
        )
    });
    for (query, expected) in [
        (
            FullTextSearchQuery::new_query(BooleanQuery::new(should).into()),
            3,
        ),
        (
            FullTextSearchQuery::new("red blue red absent".into())
                .with_column("text".into())
                .unwrap(),
            3,
        ),
        (
            FullTextSearchQuery::new("green".into())
                .with_column("text".into())
                .unwrap(),
            1,
        ),
        (
            FullTextSearchQuery::new("missing".into())
                .with_column("text".into())
                .unwrap(),
            0,
        ),
    ] {
        let mut scan = dataset.scan();
        scan.full_text_search(query).unwrap();
        assert_eq!(scan.count_rows().await.unwrap(), expected);
        assert_eq!(
            scan.try_into_batch().await.unwrap().num_rows() as u64,
            expected
        );
        let plan = scan.analyze_count_plan().await.unwrap();
        assert!(
            plan.contains("FtsCountExec") && plan.contains("fts_count_success=1"),
            "{plan}"
        );
        scan.fast_search();
        assert_eq!(scan.count_rows().await.unwrap(), expected);
    }
}

#[tokio::test]
async fn fts_count_rows_preserves_limits_and_validation() {
    let dataset =
        restricted_match_dataset(&[vec![(0, Some("red")), (1, Some("red blue"))]], 1, false).await;
    let query = FullTextSearchQuery::new("red".into())
        .with_column("text".into())
        .unwrap();
    let mut scan = dataset.scan();
    scan.full_text_search(query.clone().limit(Some(1))).unwrap();
    assert_eq!(scan.count_rows().await.unwrap(), 1);

    let mut scan = dataset.scan();
    scan.full_text_search(query).unwrap();
    scan.limit(None, Some(0)).unwrap();
    let err = scan.count_rows().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("Cannot use limit/offset with aggregate"),
        "{err}"
    );

    let mut scan = dataset.scan();
    let invalid = MatchQuery::new("red".into())
        .with_column(Some("text".into()))
        .with_boost(f32::NAN);
    scan.full_text_search(FullTextSearchQuery::new_query(invalid.into()))
        .unwrap();
    let err = scan.count_rows().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("boost"), "{err}");
}

#[tokio::test]
async fn fts_count_rows_preserves_search_scope() {
    let mut dataset = restricted_match_dataset(
        &[
            vec![(0, Some("red")), (1, Some("red blue"))],
            vec![(2, Some("red"))],
        ],
        1,
        false,
    )
    .await;
    let query = FullTextSearchQuery::new("red".into())
        .with_column("text".into())
        .unwrap();
    let mut scan = dataset.scan();
    scan.full_text_search(query.clone()).unwrap();
    assert_eq!(scan.count_rows().await.unwrap(), 3);
    scan.fast_search();
    assert_eq!(scan.count_rows().await.unwrap(), 2);

    dataset.delete("id = 0").await.unwrap();
    let mut scan = dataset.scan();
    scan.full_text_search(query).unwrap();
    assert_eq!(scan.count_rows().await.unwrap(), 2);
    scan.filter("id = 1").unwrap().prefilter(true);
    assert_eq!(scan.count_rows().await.unwrap(), 1);
}

#[tokio::test]
async fn fts_count_rows_keeps_conjunctions_and_filters_on_the_aggregate() {
    let rows = vec![(0, Some("red")), (1, Some("red blue")), (2, Some("blue"))];
    for stable in [false, true] {
        let dataset = restricted_match_dataset(std::slice::from_ref(&rows), 1, stable).await;
        let mut scan = dataset.scan();
        let and = MatchQuery::new("red blue".into())
            .with_column(Some("text".into()))
            .with_operator(Operator::And);
        scan.full_text_search(FullTextSearchQuery::new_query(and.into()))
            .unwrap();
        assert_eq!(scan.count_rows().await.unwrap(), 1);
        assert!(
            !scan
                .analyze_count_plan()
                .await
                .unwrap()
                .contains("FtsCountExec")
        );

        let mut scan = dataset.scan();
        scan.full_text_search(
            FullTextSearchQuery::new("red blue".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(scan.count_rows().await.unwrap(), 3);
        if stable {
            assert!(
                !scan
                    .analyze_count_plan()
                    .await
                    .unwrap()
                    .contains("FtsCountExec")
            );
        }
        scan.filter("id = 2").unwrap().prefilter(true);
        assert_eq!(scan.count_rows().await.unwrap(), 1);
        assert!(
            !scan
                .analyze_count_plan()
                .await
                .unwrap()
                .contains("FtsCountExec")
        );
    }
}

#[tokio::test]
async fn fts_count_rows_handles_full_blocks_tails_and_sparse_terms() {
    let rows: Vec<_> = (0..8355)
        .map(|i| {
            let text = match (i % 2 == 0, i % 3 == 0) {
                (true, true) => "red blue",
                (true, false) => "red",
                (false, true) => "blue",
                _ if i == 1 => "other rare",
                _ => "other",
            };
            (i, Some(text))
        })
        .collect();
    let dataset = restricted_match_dataset(&[rows], 1, false).await;
    for (text, expected) in [
        (
            "red blue red",
            (0..8355).filter(|i| i % 2 == 0 || i % 3 == 0).count(),
        ),
        ("blue", 2785),
        ("rare absent", 1),
        ("blue rare", 2786),
    ] {
        let mut scan = dataset.scan();
        scan.full_text_search(
            FullTextSearchQuery::new(text.into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(scan.count_rows().await.unwrap(), expected as u64);
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
    }
}

#[tokio::test]
async fn fts_count_rows_analyzes_should_leaves_separately() {
    let batch = arrow_array::record_batch!(("text", Utf8, ["red", "blue", "red blue"])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().base_tokenizer("raw".to_string()),
            true,
        )
        .await
        .unwrap();
    let leaves = ["red", "blue"].map(|term| {
        (
            Occur::Should,
            MatchQuery::new(term.into())
                .with_column(Some("text".into()))
                .into(),
        )
    });
    let mut split = dataset.scan();
    split
        .full_text_search(FullTextSearchQuery::new_query(
            BooleanQuery::new(leaves).into(),
        ))
        .unwrap();
    assert_eq!(split.try_into_batch().await.unwrap().num_rows(), 2);
    assert_eq!(split.count_rows().await.unwrap(), 2);

    let mut joined = dataset.scan();
    joined
        .full_text_search(
            FullTextSearchQuery::new("red blue".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
    assert_eq!(joined.try_into_batch().await.unwrap().num_rows(), 1);
    assert_eq!(joined.count_rows().await.unwrap(), 1);
}

#[tokio::test]
async fn fts_count_rows_runtime_fallback_retains_the_aggregate() {
    let dataset = restricted_match_dataset(
        &[vec![
            (0, Some("red")),
            (1, Some("blue")),
            (2, Some("green")),
        ]],
        1,
        false,
    )
    .await;
    let should = ["green", "red blue"].map(|term| {
        (
            Occur::Should,
            MatchQuery::new(term.into())
                .with_column(Some("text".into()))
                .into(),
        )
    });
    let mut scan = dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new_query(
        BooleanQuery::new(should).into(),
    ))
    .unwrap();
    let plan = scan.analyze_count_plan().await.unwrap();
    assert!(
        plan.contains("fts_count_fallback=1")
            && plan.contains("CompoundFtsScorer")
            && plan.contains("tokenized_query="),
        "{plan}"
    );
    assert_eq!(scan.count_rows().await.unwrap(), 3);
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 3);
}
