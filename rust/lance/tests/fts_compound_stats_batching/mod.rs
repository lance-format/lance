// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{RecordBatchIterator, cast::AsArray, record_batch};
use lance::{Dataset, dataset::builder::DatasetBuilder, index::DatasetIndexExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::scalar::inverted::query::{
    BooleanQuery, FtsQuery, MatchQuery, Occur, PhraseQuery,
};
use lance_index::scalar::inverted::{InvertedIndexParams, SCORE_COL};
use lance_index::{IndexType, optimize::OptimizeOptions, scalar::FullTextSearchQuery};
use lance_io::{object_store::ObjectStoreParams, utils::tracking_store::IOTracker};

async fn open_cold(uri: &str) -> (Dataset, Arc<IOTracker>) {
    let io = Arc::new(IOTracker::default());
    let params = ObjectStoreParams {
        object_store_wrapper: Some(io.clone()),
        ..Default::default()
    };
    let ds = DatasetBuilder::from_uri(uri)
        .with_index_cache_size_bytes(0)
        .with_store_params(params)
        .load()
        .await
        .unwrap();
    io.incremental_stats();
    (ds, io)
}

fn invert_reads(io: &IOTracker) -> usize {
    io.incremental_stats()
        .requests
        .iter()
        .filter(|r| {
            matches!(r.method, "get" | "get_opts" | "get_range" | "get_ranges")
                && r.path.as_ref().ends_with("invert.lance")
        })
        .count()
}

async fn search_scores(ds: &Dataset, query: FtsQuery, limit: Option<i64>) -> HashMap<i32, f32> {
    let mut scan = ds.scan();
    scan.full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .project(&["id", SCORE_COL])
        .unwrap()
        .limit(limit, None)
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let (ids, scores) = (
        batch["id"].as_primitive::<Int32Type>(),
        batch[SCORE_COL].as_primitive::<Float32Type>(),
    );
    (0..batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i)))
        .collect()
}

#[tokio::test]
async fn compound_fts_batches_bm25_stats_reads() {
    let dir = TempStrDir::default();
    let segment = |seg: i32| {
        let terms = "3:alpha 5:beta 7:gamma 11:delta 13:epsilon 17:zeta 19:eta_theta 23:forbidden";
        let ids: Vec<i32> = (0..200).map(|i| seg * 200 + i).collect();
        let texts: Vec<String> = (0..200)
            .map(|i| {
                let mut doc = format!(
                    "uniq_seg{seg}_row{i} filler_a_{i} filler_b_{i} filler_c_{}",
                    i * 3
                );
                for entry in terms.split_whitespace() {
                    let (stride, word) = entry.split_once(':').unwrap();
                    if i % stride.parse::<i32>().unwrap() == 0 {
                        doc.push(' ');
                        doc.push_str(&word.replace('_', " "));
                    }
                }
                doc
            })
            .collect();
        let batch = record_batch!(("id", Int32, ids), ("text", Utf8, texts)).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let mut ds = Dataset::write(segment(0), dir.as_str(), None)
        .await
        .unwrap();
    let params = InvertedIndexParams::default()
        .lower_case(true)
        .stem(false)
        .with_position(true);
    ds.create_index(&["text"], IndexType::Inverted, None, &params, false)
        .await
        .unwrap();
    for seg in 1..3 {
        ds.append(segment(seg), None).await.unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    assert_eq!(ds.load_indices().await.unwrap().len(), 3);
    drop(ds);

    let m = |t: &str, b| -> FtsQuery {
        MatchQuery::new(t.into())
            .with_column(Some("text".into()))
            .with_boost(b)
            .into()
    };
    let phrase: FtsQuery = PhraseQuery::new("eta theta".into())
        .with_column(Some("text".into()))
        .into();
    // A prefix-only leaf must expand before batching, like a fuzzy one.
    let prefix: FtsQuery = MatchQuery::new("del".into())
        .with_column(Some("text".into()))
        .with_boost(1.25)
        .with_last_as_prefix(true)
        .into();
    // 7 leaves mixing Must, differently boosted Should, Phrase, prefix, and MustNot stay unfolded.
    let build_clauses = || {
        vec![
            (Occur::Must, m("alpha", 1.5)),
            (Occur::Should, m("beta", 2.0)),
            (Occur::Should, m("gamma", 0.75)),
            (Occur::Should, prefix.clone()),
            (Occur::Should, m("epsilon zeta", 1.1)),
            (Occur::Should, phrase.clone()),
            (Occur::MustNot, m("forbidden", 1.0)),
        ]
    };
    let query: FtsQuery = BooleanQuery::new(build_clauses()).into();

    let (ds_stats, io_stats) = open_cold(dir.as_str()).await;
    let mut stats_scan = ds_stats.scan();
    stats_scan
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    assert!(!stats_scan.fts_global_statistics().await.unwrap().is_empty());
    assert_eq!(invert_reads(&io_stats), 9);

    let (ds_scan, io_scan) = open_cold(dir.as_str()).await;
    assert_eq!(
        search_scores(&ds_scan, query.clone(), Some(20)).await.len(),
        20
    );
    assert_eq!(invert_reads(&io_scan), 51);

    let actual = search_scores(&ds_scan, query, None).await;
    let (mut expected, mut optional) = (HashMap::new(), HashMap::<i32, f32>::new());
    for (occur, leaf) in build_clauses() {
        let leaf_scores = search_scores(&ds_scan, leaf, None).await;
        match occur {
            Occur::Must => expected = leaf_scores,
            Occur::Should => leaf_scores
                .into_iter()
                .for_each(|(id, s)| *optional.entry(id).or_default() += s),
            Occur::MustNot => {
                for id in leaf_scores.keys() {
                    expected.remove(id);
                }
            }
        }
    }
    assert_eq!(actual.len(), expected.len());
    for (id, must) in expected {
        let want = must + optional.get(&id).copied().unwrap_or(0.0);
        assert!(
            (actual[&id] - want).abs() <= 1e-5,
            "id {id}: got {}, want {want}",
            actual[&id]
        );
    }
}
