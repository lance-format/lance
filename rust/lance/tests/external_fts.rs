// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    Array, RecordBatch, RecordBatchIterator, RecordBatchReader, StringArray, cast::AsArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::{physical_plan::collect, prelude::SessionContext};
use lance::dataset::mem_wal::index::IndexStore;
use lance::dataset::mem_wal::memtable::batch_store::BatchStore;
use lance::dataset::mem_wal::scanner::{
    InMemoryMemTableRef, LsmDataSourceCollector, LsmFtsSearchPlanner,
};
use lance::dataset::scanner::{MetadataRequest, TrackTotalHits};
use lance::dataset::{WriteParams, optimize::compact_files};
use lance::index::DatasetIndexExt;
use lance::{Dataset, Error, Result};
use lance_core::datatypes::FTS_SOURCE_KEY;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    scalar::{FullTextSearchQuery, InvertedIndexParams},
};
use lance_table::feature_flags::{
    FLAG_EXTERNAL_FTS, ensure_can_read_manifest, ensure_can_write_manifest,
};
use rstest::rstest;

fn batch(keys: Vec<&str>) -> impl arrow_array::RecordBatchReader + Send {
    rows(keys, true)
}

fn rows(keys: Vec<&str>, external: bool) -> impl RecordBatchReader + Send {
    let mut field = Field::new("id", DataType::Utf8, false);
    if external {
        field = field.with_metadata(HashMap::from([(
            FTS_SOURCE_KEY.to_owned(),
            "key-v1".to_owned(),
        )]));
    }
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

async fn exact_hits(ds: &Dataset, filter: Option<&str>) -> u64 {
    let mut scan = ds.scan();
    scan.full_text_search(FullTextSearchQuery::new("shared".into()))
        .unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap().prefilter(true);
    }
    let metadata = scan
        .try_into_stream_with_metadata(
            MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
        )
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    metadata.total_hits.unwrap().value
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
    assert_eq!(exact_hits(&ds, None).await, 2);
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
    assert_eq!(exact_hits(&ds, None).await, 3);
    ds.optimize_indices(&options).await.unwrap();
    ds = Dataset::open(uri).await.unwrap();
    assert_eq!(search(&ds, "third").await.unwrap(), ["c"]);
    // The second fragment's physical address differs from its stable ID.
    assert_eq!(exact_hits(&ds, Some("id = 'c'")).await, 1);
    ds.delete("id = 'a'").await.unwrap();
    // A merge can reorder partitions, requiring a flat count for distinctness.
    assert_eq!(exact_hits(&bind(ds.clone()), None).await, 2);
    assert_eq!(search(&ds, "shared").await.unwrap(), ["b", "c"]);
    let stats = compact_files(&mut ds, Default::default(), None)
        .await
        .unwrap();
    assert!(stats.fragments_removed >= 2, "{stats:?}");
    ds = Dataset::open(uri).await.unwrap();
    assert_eq!(exact_hits(&ds, Some("id = 'b'")).await, 1);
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

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn fts_does_not_change_key_filters(#[case] external: bool) {
    let mut ds = Dataset::write(rows(vec!["orange"], external), "memory://", None)
        .await
        .unwrap();
    let filter = || Some("contains_tokens(id, 'orange')".to_string());
    assert_eq!(ds.count_rows(filter()).await.unwrap(), 1);
    if external {
        let snapshot = ds.snapshot_identity().unwrap();
        ds = ds
            .with_fts_source("id", &snapshot, |_| async {
                Ok(HashMap::from([("orange".into(), "banana".into())]))
            })
            .unwrap();
    }
    ds.create_index(
        &["id"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default()
            .max_token_length(None)
            .stem(false),
        true,
    )
    .await
    .unwrap();
    assert_eq!(ds.count_rows(filter()).await.unwrap(), 1);
    assert_eq!(
        search(&ds, if external { "banana" } else { "orange" })
            .await
            .unwrap(),
        ["orange"]
    );
    ds.append(rows(vec!["orange"], external), None)
        .await
        .unwrap();
    assert_eq!(ds.count_rows(filter()).await.unwrap(), 2);
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn fts_mem_wal_requires_stored_documents(#[case] external: bool) {
    let mut input = rows(vec![if external { "orange" } else { "banana" }], external);
    let schema = input.schema();
    let batch_store = Arc::new(BatchStore::with_capacity(2));
    let index_store = Arc::new(IndexStore::new());
    let batch = input.next().unwrap().unwrap();
    let (_, offset, position) = batch_store.append(batch.clone()).unwrap();
    index_store
        .insert_with_batch_position(&batch, offset, Some(position))
        .unwrap();
    let collector = LsmDataSourceCollector::without_base_table("memory://base", vec![])
        .with_active_memtable(
            uuid::Uuid::new_v4(),
            InMemoryMemTableRef {
                batch_store,
                index_store,
                schema: schema.clone(),
                generation: 1,
            },
        );
    let planner = LsmFtsSearchPlanner::new(collector, vec![], schema);
    let query = FullTextSearchQuery::new("banana".into())
        .with_column("id".into())
        .unwrap();
    let plan = planner.plan_search(query, Some(10), None).await;
    if external {
        let err = plan.unwrap_err();
        assert!(err.to_string().contains("external FTS"), "{err}");
    } else {
        let batches = collect(plan.unwrap(), SessionContext::new().task_ctx())
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    }
}

#[rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn fts_flags_follow_only_marked_schemas(#[case] external: bool) {
    let ds = Dataset::write(rows(vec!["orange"], external), "memory://", None)
        .await
        .unwrap();
    let mut manifest = ds.manifest().clone();
    assert_eq!(FLAG_EXTERNAL_FTS, 1 << 27);
    assert_eq!(
        manifest.reader_feature_flags & FLAG_EXTERNAL_FTS != 0,
        external
    );
    assert_eq!(
        manifest.writer_feature_flags & FLAG_EXTERNAL_FTS != 0,
        external
    );
    ensure_can_read_manifest(&manifest).unwrap();
    ensure_can_write_manifest(&manifest).unwrap();
    manifest.reader_feature_flags ^= FLAG_EXTERNAL_FTS;
    assert!(ensure_can_read_manifest(&manifest).is_err());
    assert!(ensure_can_write_manifest(&manifest).is_err());
    manifest.writer_feature_flags ^= FLAG_EXTERNAL_FTS;
    assert!(ensure_can_read_manifest(&manifest).is_err());
    assert!(ensure_can_write_manifest(&manifest).is_err());
}

#[tokio::test]
async fn fts_invalid_mode_and_null_keys_fail() {
    let schema = |mode: &str| {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, true).with_metadata(HashMap::from([(
                FTS_SOURCE_KEY.to_owned(),
                mode.to_owned(),
            )])),
        ]))
    };
    let input = |schema: Arc<Schema>| {
        let keys = StringArray::from(vec![None::<&str>]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(keys)]).unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    let err = Dataset::write(input(schema("unknown")), "memory://", None)
        .await
        .unwrap_err();
    assert!(err.to_string().contains(FTS_SOURCE_KEY), "{err}");
    let mut ds = bind(
        Dataset::write(input(schema("key-v1")), "memory://", None)
            .await
            .unwrap(),
    );
    let err = build(&mut ds).await.unwrap_err();
    assert!(err.to_string().contains("must not be null"), "{err}");
}
