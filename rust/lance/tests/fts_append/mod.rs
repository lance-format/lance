// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashSet, fs, path::Path, sync::Arc};

use arrow_array::{
    RecordBatch, RecordBatchIterator, cast::AsArray, record_batch, types::Int32Type,
};
use datafusion::prelude::SessionContext;
use lance::{Dataset, dataset::udtf::FtsQueryUDTFBuilder, index::DatasetIndexExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    scalar::{FullTextSearchQuery, InvertedIndexParams, inverted::METADATA_FILE},
};

#[tokio::test]
async fn append_partitioned_fts_without_reading_old_partitions() {
    let dir = TempStrDir::default();
    let row = |name: &str| {
        let batch = record_batch!(("name", Utf8, [name])).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let mut dataset = Dataset::write(row("FirstName"), dir.as_str(), None)
        .await
        .unwrap();
    dataset
        .create_index(
            &["name"],
            IndexType::Inverted,
            Some("names".into()),
            &InvertedIndexParams::default().lower_case(false).stem(false),
            false,
        )
        .await
        .unwrap();
    dataset.append(row("SecondName"), None).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let old_indices = dataset.load_indices().await.unwrap();
    assert_eq!(old_indices.len(), 2);
    dataset.append(row("ThirdName"), None).await.unwrap();
    drop(dataset);

    // A fresh session cannot satisfy a partition read from its index cache.
    let mut hidden = Vec::new();
    for index in old_indices.iter() {
        let root = Path::new(dir.as_str())
            .join("_indices")
            .join(index.uuid.to_string());
        for file in index.files.as_ref().unwrap() {
            if file.path != METADATA_FILE {
                let path = root.join(&file.path);
                let away = path.with_extension("hidden");
                fs::rename(&path, &away).unwrap();
                hidden.push((path, away));
            }
        }
    }
    assert!(!hidden.is_empty());
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    for (path, away) in hidden {
        fs::rename(away, path).unwrap();
    }

    let indices = dataset.load_indices().await.unwrap();
    let ids: HashSet<_> = indices.iter().map(|index| index.uuid).collect();
    assert_eq!(ids.len(), 3);
    assert!(old_indices.iter().all(|index| ids.contains(&index.uuid)));
    let new = indices
        .iter()
        .find(|index| !old_indices.iter().any(|old| old.uuid == index.uuid))
        .unwrap();
    assert_eq!(
        new.fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![2]
    );
    for (query, expected) in [
        ("FirstName", 1),
        ("SecondName", 1),
        ("ThirdName", 1),
        ("thirdname", 0),
    ] {
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new(query.to_owned()))
            .unwrap();
        assert_eq!(scan.count_rows().await.unwrap(), expected, "{query}");
    }
}

#[tokio::test]
async fn udtf_prefilter_applies_to_indexed_and_appended_hits() {
    let reader = |batch: RecordBatch| {
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let indexed = record_batch!(
        ("id", Int32, [0, 1]),
        (
            "text",
            Utf8,
            ["needle needle needle", "needle in a haystack"]
        ),
        ("visible", Boolean, [false, true])
    )
    .unwrap();
    let mut dataset = Dataset::write(reader(indexed), "memory://", None)
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("docs_idx".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let appended = record_batch!(
        ("id", Int32, [2, 3, 4]),
        ("text", Utf8, ["needle", "needle needle", "needle"]),
        ("visible", Boolean, [Some(true), Some(false), None])
    )
    .unwrap();
    dataset.append(reader(appended), None).await.unwrap();

    let ctx = SessionContext::new();
    let fts = FtsQueryUDTFBuilder::builder()
        .register_table("docs", Arc::new(dataset))
        .build();
    ctx.register_udtf("fts", Arc::new(fts));
    let query = r#"{"match":{"column":"text","terms":"needle"}}"#;
    let ids = async |options: &str, tail: &str| {
        let sql = format!("SELECT id FROM fts('docs', '{query}', '{options}') {tail}");
        let batches = ctx.sql(&sql).await.unwrap().collect().await.unwrap();
        batches
            .iter()
            .flat_map(|b| b["id"].as_primitive::<Int32Type>().values().iter().copied())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(r#"{"filter":null}"#, "ORDER BY id").await,
        [0, 1, 2, 3, 4]
    );
    // A predicate can read an unprojected column. An outer WHERE can still
    // reference the score produced by the search.
    assert_eq!(
        ids(
            r#"{"index_name":"docs_idx","filter":"visible"}"#,
            "WHERE _score > 0 ORDER BY id"
        )
        .await,
        [1, 2]
    );
    // Even a low-scoring match can fill the limit when it is the only candidate.
    assert_ne!(ids("{}", "LIMIT 1").await, [1]);
    assert_eq!(ids(r#"{"filter":"id = 1"}"#, "LIMIT 1").await, [1]);

    let sql = format!(r#"SELECT id FROM fts('docs', '{query}', '{{"filter":"_score > 0"}}')"#);
    let error = ctx.sql(&sql).await.unwrap_err();
    assert!(error.to_string().contains("_score"), "{error}");
}
