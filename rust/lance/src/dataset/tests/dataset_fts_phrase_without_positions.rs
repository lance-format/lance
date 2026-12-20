// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Phrase queries on full text indexes built without positions.

use arrow_array::RecordBatchIterator;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use lance_index::IndexType;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::SCORE_COL;
use lance_index::scalar::inverted::query::PhraseQuery;
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::write::WriteParams;
use crate::index::DatasetIndexExt;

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
    let query =
        FullTextSearchQuery::new_query(PhraseQuery::new("the brown foxes".to_owned()).into());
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
        if !with_position && limit == Some(10) {
            let plan = scanner.analyze_plan().await.unwrap();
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
