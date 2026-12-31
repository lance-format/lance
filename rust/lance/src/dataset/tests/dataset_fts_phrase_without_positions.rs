// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `PhraseQuery::allow_text_fallback` on full text indexes built without positions.

use arrow_array::RecordBatchIterator;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use lance_index::IndexType;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::SCORE_COL;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, FtsQuery, MatchQuery, Occur, PhraseQuery,
};
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use rstest::rstest;

use crate::dataset::write::WriteParams;
use crate::index::DatasetIndexExt;
use crate::{Dataset, Error};

/// A top-k phrase search without positions confirms candidates in score order
/// and stops at the k-th match. Here 1,500 short rows hold the phrase's terms
/// out of order and outscore every phrase row, so the search widens and reads
/// past its first text batch; later phrase rows are shorter and score higher,
/// so the first phrase rows in row order are not the top k; and the index keeps
/// stop words and plurals, which default tokenizer parameters drop or stem.
#[rstest]
#[case::top_1(Some(1))]
#[case::top_10(Some(10))]
#[case::tied_cutoff(Some(30))]
#[case::all_matches(Some(40))]
#[case::unlimited(None)]
#[tokio::test]
async fn test_fts_phrase_without_positions_top_k(#[case] limit: Option<i64>) {
    let filler = ["river", "bank", "money", "city"];
    let mut texts = (0..1500)
        .map(|row| {
            if row % 2 == 0 {
                "foxes the brown".to_owned()
            } else {
                "brown foxes the".to_owned()
            }
        })
        .collect::<Vec<_>>();
    for phrase_row in 0..40 {
        texts.extend((0..12).map(|row| filler[..1 + row % 4].join(" ")));
        let padding = filler.repeat(1 + (39 - phrase_row) / 4).join(" ");
        texts.push(format!("the brown foxes {padding}"));
    }
    let ids = (0..texts.len() as u64).collect::<Vec<_>>();
    let batch = arrow_array::record_batch!(("id", UInt64, ids), ("text", Utf8, texts)).unwrap();
    let query = FullTextSearchQuery::new_query(
        PhraseQuery::new("the brown foxes".to_owned())
            .with_allow_text_fallback(true)
            .into(),
    );
    let mut rows = Vec::with_capacity(2);
    for with_position in [true, false] {
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            &format!("memory://phrase_positions_{with_position}"),
            Some(WriteParams {
                max_rows_per_file: 1000,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = InvertedIndexParams::default()
            .with_position(with_position)
            .stem(false)
            .remove_stop_words(false);
        dataset
            .create_index(&["text"], IndexType::Inverted, None, &params, true)
            .await
            .unwrap();
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .full_text_search(query.clone())
            .unwrap()
            .limit(limit, None)
            .unwrap();
        let result = scanner.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<UInt64Type>().values();
        let scores = result[SCORE_COL].as_primitive::<Float32Type>().values();
        let mut found = ids
            .iter()
            .copied()
            .zip(scores.iter().copied())
            .collect::<Vec<_>>();
        found.sort_by_key(|(id, _)| *id);
        rows.push(found);
        if limit == Some(10) {
            let plan = scanner.analyze_plan().await.unwrap();
            if with_position {
                // The flag has no effect on an index with positions.
                assert!(!plan.contains("phrase_text_rechecks"), "{plan}");
                continue;
            }
            // Counts print as "512" or, from a thousand, as "1.51 K".
            let rechecks = plan
                .split("phrase_text_rechecks=")
                .skip(1)
                .map(|rest| {
                    let count = rest.split([',', ']']).next().unwrap().trim();
                    match count.strip_suffix('K') {
                        Some(thousands) => thousands.trim().parse::<f64>().unwrap() * 1e3,
                        None => count.parse::<f64>().unwrap(),
                    }
                })
                .sum::<f64>();
            assert!(rechecks > 1500.0, "{plan}");
        }
    }
    let [positioned, unpositioned] = &rows[..] else {
        unreachable!()
    };
    assert_eq!(positioned.len(), limit.map_or(40, |limit| limit as usize));
    assert_eq!(unpositioned.len(), positioned.len());
    // Rows tied at the last score may be cut either way without stable row
    // ids; every row returned must still be a phrase row with its score.
    let cut = positioned
        .iter()
        .map(|(_, score)| *score)
        .fold(f32::INFINITY, f32::min);
    let above_cut = |rows: &[(u64, f32)]| {
        rows.iter()
            .filter(|(_, score)| *score > cut)
            .copied()
            .collect::<Vec<_>>()
    };
    assert_eq!(above_cut(unpositioned), above_cut(positioned));
    let is_phrase_row = |id: u64| id >= 1500 && (id - 1500) % 13 == 12;
    assert!(
        unpositioned
            .iter()
            .all(|(id, score)| *score > cut || (*score == cut && is_phrase_row(*id))),
        "{unpositioned:?}"
    );
}

/// Without the flag a phrase query fails, and the error names the flag. A
/// phrase inside a Boolean or Boost query fails with the flag too, on the
/// compound scorer and, with an unindexed fragment, on the leaf planner.
#[rstest]
#[tokio::test]
async fn test_fts_phrase_without_positions_errors(
    #[values(false, true)] allow_text_fallback: bool,
    #[values(false, true)] unindexed_fragment: bool,
    #[values(None, Some("text_idx"))] index_name: Option<&str>,
) {
    let batch = arrow_array::record_batch!(
        ("title", Utf8, ["quick", "slow", "quick"]),
        ("text", Utf8, ["quick brown fox", "fox brown", "brown fox"])
    )
    .unwrap();
    let reader = || RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader(), "memory://", None).await.unwrap();
    for column in ["title", "text"] {
        dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default().with_position(false),
                true,
            )
            .await
            .unwrap();
    }
    if unindexed_fragment {
        dataset.append(reader(), None).await.unwrap();
    }
    let search = async |query: FtsQuery| {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(query))
            .unwrap()
            .limit(Some(10), None)
            .unwrap();
        if let Some(index_name) = index_name {
            scanner.with_fts_index_name(index_name).unwrap();
        }
        scanner.try_into_batch().await
    };
    let message = "position is not found but required for phrase queries";

    let phrase = PhraseQuery::new("brown fox".to_owned())
        .with_column(Some("text".to_owned()))
        .with_allow_text_fallback(allow_text_fallback);
    let result = search(phrase.clone().into()).await;
    if allow_text_fallback {
        let expected = if unindexed_fragment { 4 } else { 2 };
        assert_eq!(result.unwrap().num_rows(), expected);
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let error = error.to_string();
        for part in [message, "allow_text_fallback", "text_idx"] {
            assert!(error.contains(part), "{error}");
        }
    }

    let term = |column: &str| -> FtsQuery {
        MatchQuery::new("quick".to_owned())
            .with_column(Some(column.to_owned()))
            .into()
    };
    let phrase = FtsQuery::from(phrase);
    let mut compound: Vec<FtsQuery> = vec![
        BooleanQuery::new([(Occur::Must, phrase.clone())]).into(),
        BooleanQuery::new([(Occur::Must, phrase.clone()), (Occur::Should, term("text"))]).into(),
        BoostQuery::new(phrase.clone(), term("text"), None).into(),
    ];
    if index_name.is_none() {
        compound.push(
            BooleanQuery::new([(Occur::Must, phrase), (Occur::Should, term("title"))]).into(),
        );
    }
    for query in compound {
        let error = search(query).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let error = error.to_string();
        assert!(error.contains(message), "{error}");
        assert!(!error.contains("allow_text_fallback"), "{error}");
    }
}
