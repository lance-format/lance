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
}
