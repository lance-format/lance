// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, RecordBatch, RecordBatchIterator, StringArray, cast::AsArray};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::{WriteParams, optimize::compact_files};
use lance::index::DatasetIndexExt;
use lance::{Dataset, Error, Result};
use lance_core::datatypes::FTS_SOURCE_KEY;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    scalar::{FullTextSearchQuery, InvertedIndexParams},
};
use rstest::rstest;

fn batch(keys: Vec<&str>) -> impl arrow_array::RecordBatchReader + Send {
    let field = Field::new("id", DataType::Utf8, false).with_metadata(HashMap::from([(
        FTS_SOURCE_KEY.to_owned(),
        "key-v1".to_owned(),
    )]));
    let schema = Arc::new(Schema::new(vec![field]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(keys))]).unwrap();
    RecordBatchIterator::new(vec![Ok(batch)], schema)
}

fn bind(ds: Dataset) -> Dataset {
    let snapshot = ds.snapshot_identity().unwrap();
    ds.with_fts_source("id", &snapshot, |keys| async move {
        let docs = [
            ("a", "first shared"),
            ("b", "second shared"),
            ("c", "third shared"),
        ];
        Ok(docs
            .into_iter()
            .filter(|(k, _)| keys.iter().flatten().any(|key| key == *k))
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect())
    })
    .unwrap()
}

async fn build(ds: &mut Dataset) -> Result<()> {
    ds.create_index(
        &["id"],
        IndexType::Inverted,
        Some("documents".into()),
        &InvertedIndexParams::default().num_workers(1),
        true,
    )
    .await?;
    Ok(())
}

async fn search(ds: &Dataset, term: &str) -> Result<Vec<String>> {
    let result = ds
        .scan()
        .full_text_search(FullTextSearchQuery::new(term.into()))?
        .try_into_batch()
        .await?;
    let mut ids = result["id"]
        .as_string::<i32>()
        .iter()
        .flatten()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ids.sort();
    Ok(ids)
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn snapshot_lifecycle(#[case] stable: bool) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut ds = Dataset::write(
        batch(vec!["a", "b"]),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let err = build(&mut ds).await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("missing FTS source"));
    ds = bind(ds);
    build(&mut ds).await.unwrap();
    let indexed = ds.version_id();
    ds = Dataset::open(uri).await.unwrap();
    assert_eq!(search(&ds, "first").await.unwrap(), ["a"]);
    let old = ds.snapshot_identity().unwrap();
    ds.append(batch(vec!["c"]), None).await.unwrap();
    let err = ds
        .clone()
        .with_fts_source("id", &old, |_| async { Ok(HashMap::new()) })
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("different snapshot")
    );
    let err = search(&ds, "first").await.unwrap_err();
    assert!(err.to_string().contains("missing FTS source"), "{err}");
    let options = OptimizeOptions::default().num_indices_to_merge(Some(1));
    let err = ds.optimize_indices(&options).await.unwrap_err();
    assert!(err.to_string().contains("missing FTS source"), "{err}");
    ds = bind(ds);
    assert_eq!(search(&ds, "shared").await.unwrap(), ["a", "b", "c"]);
    ds.optimize_indices(&options).await.unwrap();
    ds = Dataset::open(uri).await.unwrap();
    assert_eq!(search(&ds, "third").await.unwrap(), ["c"]);
    ds.delete("id = 'a'").await.unwrap();
    assert_eq!(search(&ds, "shared").await.unwrap(), ["b", "c"]);
    let stats = compact_files(&mut ds, Default::default(), None)
        .await
        .unwrap();
    assert!(stats.fragments_removed >= 2, "{stats:?}");
    ds = Dataset::open(uri).await.unwrap();
    assert_eq!(search(&ds, "second").await.unwrap(), ["b"]);
    assert_eq!(search(&ds, "third").await.unwrap(), ["c"]);
    assert!(search(&ds, "first").await.unwrap().is_empty());
    ds = bind(ds);
    build(&mut ds).await.unwrap();
    assert_eq!(search(&ds, "shared").await.unwrap(), ["b", "c"]);
    ds = ds.checkout_version(indexed).await.unwrap();
    ds.restore().await.unwrap();
    assert_eq!(
        search(&Dataset::open(uri).await.unwrap(), "shared")
            .await
            .unwrap(),
        ["a", "b"]
    );
}

#[tokio::test]
async fn missing_key_fails_build_and_cannot_change_source_mode() {
    let mut ds = bind(
        Dataset::write(batch(vec!["a", "unknown"]), "memory://", None)
            .await
            .unwrap(),
    );
    let version = ds.version_id();
    let err = build(&mut ds).await.unwrap_err();
    assert!(
        err.to_string().contains("missing external FTS document"),
        "{err}"
    );
    assert_eq!(ds.version_id(), version);
    let err = ds
        .update_field_metadata()
        .update("id", [(FTS_SOURCE_KEY, "different")])
        .unwrap()
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(FTS_SOURCE_KEY),
        "{err}"
    );
}

#[tokio::test]
async fn changed_keys_supersede_old_postings() {
    let mut ds = bind(
        Dataset::write(batch(vec!["a", "b"]), "memory://", None)
            .await
            .unwrap(),
    );
    build(&mut ds).await.unwrap();
    let update = lance::dataset::UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 'a'")
        .unwrap()
        .set("id", "'c'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = bind((*update.new_dataset).clone());
    assert!(search(&ds, "first").await.unwrap().is_empty());
    assert_eq!(search(&ds, "third").await.unwrap(), ["c"]);
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert!(search(&ds, "first").await.unwrap().is_empty());
    assert_eq!(search(&ds, "shared").await.unwrap(), ["b", "c"]);
}

#[tokio::test]
async fn flat_lookup_is_bounded_and_preserves_duplicate_keys() {
    let ds = Dataset::write(batch(vec!["a"; 4097]), "memory://", None)
        .await
        .unwrap();
    let snapshot = ds.snapshot_identity().unwrap();
    let ds = ds
        .with_fts_source("id", &snapshot, |keys| async move {
            assert!(keys.len() <= 2048);
            Ok(HashMap::from([(
                "a".to_owned(),
                "externally supplied".to_owned(),
            )]))
        })
        .unwrap();
    let query = FullTextSearchQuery::new("supplied".into())
        .with_column("id".into())
        .unwrap();
    let mut scan = ds.scan();
    scan.full_text_search(query).unwrap();
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 4097);
    scan.fast_search();
    let err = scan.try_into_batch().await.unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("fast_search"),
        "{err}"
    );
}
