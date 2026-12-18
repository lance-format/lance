// SPDX-License-Identifier: Apache-2.0
//! FTS invalidation lifecycle regressions using self-contained local datasets.
#![cfg(feature = "fts-row-invalidation")]
use lance_table::format::pb::fragment_reuse_index_details as fri_pb;
use prost::Message;
use std::sync::Arc;
use tokio::io::AsyncWriteExt;

use arrow_array::cast::AsArray;
use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lance::Dataset;
use lance::dataset::MergeInsertBuilder;
use lance::dataset::write::WriteMode;
use lance::dataset::write::WriteParams;
use lance::dataset::write::merge_insert::{MergeInsertWriteMode, WhenMatched, WhenNotMatched};
use lance::index::DatasetIndexExt;
use lance_datafusion::utils::reader_to_stream;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{FullTextSearchQuery, inverted::InvertedIndexParams};
use lance_table::format::{IndexMetadata, Manifest};
use lance_table::io::commit::{
    CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
    ManifestNamingScheme, ManifestWriter,
};

#[derive(Debug)]
struct RejectManifestPublish;

#[derive(Debug)]
struct RejectIndexWrites {
    enabled: Arc<std::sync::atomic::AtomicBool>,
    attempts: Arc<std::sync::atomic::AtomicUsize>,
}

impl lance_io::object_store::WrappingObjectStore for RejectIndexWrites {
    fn wrap_paginated(
        &self,
        _prefix: &str,
        _store: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }

    fn wrap(
        &self,
        _prefix: &str,
        store: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        let enabled = self.enabled.clone();
        let attempts = self.attempts.clone();
        let mut policy = lance_core::utils::testing::ProxyObjectStorePolicy::new();
        policy.set_before_policy(
            "index_write_failure",
            Arc::new(move |method, path| {
                if enabled.load(std::sync::atomic::Ordering::SeqCst)
                    && matches!(method, "put" | "put_multipart")
                    && path.as_ref().contains("_indices/")
                {
                    attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    return Err(lance::Error::io("injected_index_store_write_failure"));
                }
                Ok(())
            }),
        );
        Arc::new(lance_core::utils::testing::ProxyObjectStore::new(
            store,
            Arc::new(std::sync::Mutex::new(policy)),
        ))
    }
}

#[async_trait::async_trait]
impl CommitHandler for RejectManifestPublish {
    async fn commit(
        &self,
        _manifest: &mut Manifest,
        _indices: Option<Vec<IndexMetadata>>,
        _base_path: &object_store::path::Path,
        _object_store: &lance_io::object_store::ObjectStore,
        _manifest_writer: ManifestWriter,
        _naming_scheme: ManifestNamingScheme,
        _transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        Err(CommitError::OtherError(lance::Error::io(
            "injected_manifest_publish_failure",
        )))
    }
}

async fn hits(dataset: &Dataset, term: &str, fast: bool) -> usize {
    let mut scan = dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new(term.to_owned()))
        .unwrap();
    if fast {
        scan.fast_search();
    }
    scan.try_into_batch().await.unwrap().num_rows()
}

async fn update_text(dataset: Arc<Dataset>, value: Option<&str>) -> Arc<Dataset> {
    update_text_rows(dataset, vec![1], value).await
}

#[rstest::rstest]
#[case::physical_delete(false, "delete")]
#[case::stable_delete(true, "delete")]
#[case::physical_repair(false, "repair")]
#[case::stable_repair(true, "repair")]
#[case::physical_sibling(false, "sibling")]
#[case::stable_sibling(true, "sibling")]
#[case::physical_sibling_bounded(false, "sibling_bounded")]
#[case::stable_sibling_bounded(true, "sibling_bounded")]
#[case::physical_append(false, "append")]
#[case::stable_append(true, "append")]
#[case::physical_append_bounded(false, "append_bounded")]
#[case::stable_append_bounded(true, "append_bounded")]
#[case::physical_delete_bounded(false, "delete_bounded")]
#[case::stable_delete_bounded(true, "delete_bounded")]
#[case::physical_combined(false, "combined")]
#[case::stable_combined(true, "combined")]
#[tokio::test]
async fn reviewed_lifecycle_preserves_current_values(#[case] stable: bool, #[case] scenario: &str) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["oldtoken", "oldtoken", "oldtoken", "oldtoken"]
        ),
        ("preserved", Int32, [0, 1, 2, 3])
    )
    .unwrap();
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("review").to_string_lossy().into_owned();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &InvertedIndexParams::default()
                .max_token_length(None)
                .stem(false),
            true,
        )
        .await
        .unwrap();
    if scenario == "combined" {
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::BTree,
        );
        let segment = dataset
            .create_index_builder(&["preserved"], IndexType::BTree, &params)
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("preserved_idx", "preserved", vec![segment])
            .await
            .unwrap();
    }
    let updated_ids = if scenario.starts_with("append") {
        vec![1]
    } else {
        vec![1, 3]
    };
    let mut dataset = update_text_rows(Arc::new(dataset), updated_ids, Some("newtoken"))
        .await
        .as_ref()
        .clone();
    if scenario.starts_with("delete") {
        dataset.delete("id < 2").await.unwrap();
        let reopened = Dataset::open(&uri).await.unwrap();
        assert_eq!(hits(&reopened, "newtoken", false).await, 1);
        assert_eq!(
            reopened.load_indices_by_name("fts").await.unwrap()[0]
                .fts_invalidation()
                .unwrap()
                .len(),
            1
        );
        let mut reopened = reopened;
        let mut options = OptimizeOptions::append();
        if scenario.ends_with("bounded") {
            options.max_rows_per_task = Some(2);
            options.max_rows_per_segment = Some(2);
        }
        reopened.optimize_indices(&options).await.unwrap();
        assert_eq!(hits(&reopened, "newtoken", true).await, 1);
        assert_eq!(hits(&reopened, "oldtoken", true).await, 1);
    } else if scenario == "combined" {
        let predicate = "contains_tokens(text, 'newtoken') AND preserved >= 0";
        for indexed in [true, false] {
            let mut scan = dataset.scan();
            scan.filter(predicate).unwrap();
            scan.use_scalar_index(indexed);
            let plan = scan.explain_plan(false).await.unwrap();
            assert_eq!(plan.contains("ScalarIndexQuery"), indexed, "{plan}");
            if indexed {
                assert!(plan.contains("contains_tokens"), "{plan}");
            }
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 2);
        }
    } else {
        // Model an already withdrawn fragment whose old file still has postings.
        let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
        let fts = indices
            .iter_mut()
            .find(|index| index.name == "fts")
            .unwrap();
        fts.fragment_bitmap.as_mut().unwrap().remove(0);
        fts.retain_fts_invalidation_coverage().unwrap();
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.version += 1;
        manifest.transaction_file = None;
        manifest.transaction_section = None;
        let (store, base) = lance_io::object_store::ObjectStore::from_uri(&uri)
            .await
            .unwrap();
        ConditionalPutCommitHandler
            .commit(
                &mut manifest,
                Some(indices),
                &base,
                &store,
                lance_table::io::commit::write_manifest_file_to_path,
                dataset.manifest_location().naming_scheme,
                None,
            )
            .await
            .unwrap();
        let mut dataset = Dataset::open(&uri).await.unwrap();
        if scenario.starts_with("append") {
            // Rebuild withdrawn A by append before B acquires a row mask.
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            assert_eq!(dataset.load_indices_by_name("fts").await.unwrap().len(), 2);
            dataset = update_text_rows(Arc::new(dataset), vec![3], Some("newtoken"))
                .await
                .as_ref()
                .clone();
        }
        if scenario.starts_with("sibling") {
            let params = InvertedIndexParams::default()
                .max_token_length(None)
                .stem(false);
            let replacement = dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .fragments(vec![0])
                .execute_uncommitted()
                .await
                .unwrap();
            dataset
                .commit_existing_index_segments("fts", "text", vec![replacement])
                .await
                .unwrap();
            assert_eq!(dataset.load_indices_by_name("fts").await.unwrap().len(), 2);
        }
        let mut options = OptimizeOptions::append();
        if scenario.ends_with("bounded") {
            options.max_rows_per_task = Some(2);
            options.max_rows_per_segment = Some(2);
        }
        dataset.optimize_indices(&options).await.unwrap();
        assert_eq!(hits(&dataset, "oldtoken", true).await, 2);
        assert_eq!(hits(&dataset, "newtoken", true).await, 2);
        assert_eq!(hits(&dataset, "newtoken", false).await, 2);
    }
}

#[rstest::rstest]
#[case::physical(false)]
#[case::stable(true)]
#[tokio::test]
async fn contains_tokens_reads_rewritten_values(#[case] stable: bool) {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["oldtoken", "oldtoken", "oldtoken", "oldtoken"]
        ),
        ("preserved", Int32, [0, 1, 2, 3])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &InvertedIndexParams::default()
                .max_token_length(None)
                .stem(false),
            true,
        )
        .await
        .unwrap();
    let dataset = update_text_rows(Arc::new(dataset), vec![1, 3], Some("newtoken")).await;
    for (term, expected) in [("oldtoken", 2), ("newtoken", 2)] {
        for indexed in [true, false] {
            let mut scan = dataset.scan();
            scan.filter(&format!("contains_tokens(text, '{term}')"))
                .unwrap();
            scan.use_scalar_index(indexed);
            let plan = scan.explain_plan(false).await.unwrap();
            assert_eq!(plan.contains("ScalarIndexQuery"), indexed, "{plan}");
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        }
    }
}

#[tokio::test]
async fn old_mask_does_not_hide_reindexed_sibling() {
    fn batch(start: i32, end: i32) -> RecordBatch {
        RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from_iter_values(start..end)) as arrow_array::ArrayRef,
            ),
            (
                "text",
                Arc::new(StringArray::from(vec!["oldtoken"; (end - start) as usize]))
                    as arrow_array::ArrayRef,
            ),
            (
                "preserved",
                Arc::new(Int32Array::from_iter_values(start..end)) as arrow_array::ArrayRef,
            ),
        ])
        .unwrap()
    }
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("sibling").to_string_lossy().into_owned();
    let initial = batch(0, 20);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema()),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let appended = batch(20, 60);
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
        &uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: 40,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let original = dataset.load_indices_by_name("fts").await.unwrap()[0].clone();
    lance::dataset::optimize::compact_files(
        &mut dataset,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 20,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let mut fri = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
        .unwrap()
        .clone();
    fri.index_version = 1;
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.version += 1;
    manifest.transaction_file = None;
    manifest.transaction_section = None;
    manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    let (store, base) = lance_io::object_store::ObjectStore::from_uri(&uri)
        .await
        .unwrap();
    ConditionalPutCommitHandler
        .commit(
            &mut manifest,
            Some(vec![original.clone(), fri]),
            &base,
            &store,
            lance_table::io::commit::write_manifest_file_to_path,
            dataset.manifest_location().naming_scheme,
            None,
        )
        .await
        .unwrap();
    dataset = Dataset::open(&uri).await.unwrap();
    let mut dataset = update_text(Arc::new(dataset), Some("newtoken"))
        .await
        .as_ref()
        .clone();
    let dirty = *dataset.load_indices_by_name("fts").await.unwrap()[0]
        .fts_invalidation()
        .unwrap()
        .rows()
        .keys()
        .next()
        .unwrap();
    let replacement = dataset
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .fragments(vec![dirty])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("fts", "text", vec![replacement])
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("fts").await.unwrap();
    let old = segments
        .iter()
        .find(|segment| segment.uuid == original.uuid)
        .unwrap();
    assert!(!old.fragment_bitmap.as_ref().unwrap().contains(dirty));
    assert_eq!(old.fts_invalidation().unwrap().len(), 1);
    assert_eq!(hits(&dataset, "newtoken", true).await, 1);
    assert_eq!(hits(&dataset, "newtoken", false).await, 1);
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("fts").await.unwrap()).unwrap();
    assert_eq!(stats["num_indexed_rows"].as_u64(), Some(60));
}

async fn update_text_rows(
    dataset: Arc<Dataset>,
    ids: Vec<i32>,
    value: Option<&str>,
) -> Arc<Dataset> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids.clone())),
            Arc::new(StringArray::from(vec![value; ids.len()])),
        ],
    )
    .unwrap();
    MergeInsertBuilder::try_new(dataset, vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(batch)],
            schema,
        ))))
        .await
        .unwrap()
        .0
}

#[tokio::test]
async fn nested_fts_dependency_uses_exact_updated_rows() {
    let text_field = Arc::new(Field::new("text", DataType::Utf8, true));
    let body: arrow_array::ArrayRef = Arc::new(arrow_array::StructArray::from(vec![(
        text_field.clone(),
        Arc::new(StringArray::from(vec!["nestedold"; 10])) as arrow_array::ArrayRef,
    )]));
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..10)) as arrow_array::ArrayRef,
        ),
        ("body", body),
        (
            "preserved",
            Arc::new(StringArray::from(vec!["unchanged"; 10])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("nested.lance");
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 5,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["body.text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let source = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from(vec![1, 6])) as arrow_array::ArrayRef,
        ),
        (
            "body",
            Arc::new(arrow_array::StructArray::from(vec![(
                text_field,
                Arc::new(StringArray::from(vec!["nestednew"; 2])) as arrow_array::ArrayRef,
            )])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let schema = source.schema();
    let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            schema,
        ))))
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices().await.unwrap()[0]
            .fts_invalidation()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(hits(&dataset, "nestedold", true).await, 8);
    assert_eq!(hits(&dataset, "nestednew", false).await, 2);
    assert_eq!(hits(&dataset, "nestednew", true).await, 0);
    let mut dataset = dataset.as_ref().clone();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&dataset, "nestedold", true).await, 8);
    assert_eq!(hits(&dataset, "nestednew", true).await, 2);
}

#[rstest::rstest]
#[case::physical_addresses(false)]
#[case::stable_row_ids(true)]
#[tokio::test]
async fn abandoned_repair_and_index_replacement_preserve_visibility(#[case] stable_row_ids: bool) {
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "untouched",
            Arc::new(StringArray::from(vec!["stable"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "preserved",
            Arc::new(StringArray::from(vec!["unchanged"; 20])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("abandoned.lance");
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 10,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let snapshot = update_text(Arc::new(dataset), Some("newtoken")).await;
    let version = snapshot.version().version;
    let persisted_before = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    let old_indices = persisted_before.load_indices().await.unwrap();
    let before_failed_write = persisted_before.scan().try_into_batch().await.unwrap();
    for ids in [vec![], vec![999]] {
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let source = RecordBatch::try_new(
            source_schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.clone())),
                Arc::new(StringArray::from(vec!["missingtoken"; ids.len()])),
            ],
        )
        .unwrap();
        let (unchanged, _) = MergeInsertBuilder::try_new(snapshot.clone(), vec!["id".to_owned()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
                vec![Ok(source)],
                source_schema,
            ))))
            .await
            .unwrap();
        let persisted = Dataset::open(uri.to_str().unwrap()).await.unwrap();
        assert_eq!(
            unchanged.version().version,
            persisted.version().version,
            "returned handle and persisted table disagree for ids={ids:?}"
        );
        assert!(persisted.version().version >= version);
        assert_eq!(
            persisted.scan().try_into_batch().await.unwrap(),
            before_failed_write
        );
        assert_eq!(
            persisted.load_indices().await.unwrap().as_ref(),
            old_indices.as_ref()
        );
        assert_eq!(hits(&persisted, "missingtoken", false).await, 0);
    }
    let version_after_zero_match_writes = Dataset::open(uri.to_str().unwrap())
        .await
        .unwrap()
        .version()
        .version;
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(StringArray::from(vec!["failedtoken"])),
        ],
    )
    .unwrap();
    let result = MergeInsertBuilder::try_new(snapshot.clone(), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![
                Ok(source),
                Err(arrow_schema::ArrowError::ComputeError(
                    "injected_source_failure".to_owned(),
                )),
            ],
            source_schema,
        ))))
        .await;
    let Err(error) = result else {
        panic!("Source failure must abort the update");
    };
    assert!(
        error.to_string().contains("injected_source_failure"),
        "{error}"
    );
    let after_failed_write = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(
        after_failed_write.version().version,
        version_after_zero_match_writes
    );
    assert_eq!(
        after_failed_write.scan().try_into_batch().await.unwrap(),
        before_failed_write
    );
    assert_eq!(
        after_failed_write.load_indices().await.unwrap().as_ref(),
        old_indices.as_ref()
    );
    assert_eq!(hits(&after_failed_write, "failedtoken", false).await, 0);
    let options = OptimizeOptions::append();
    let plan = lance::index::optimize::plan_optimize_indices(&snapshot, &options)
        .await
        .unwrap();
    assert!(!plan.tasks.is_empty());
    // Execute and abandon output: orphan index files must never publish
    // validity changes or clear the current segment's invalidation.
    for task in &plan.tasks {
        assert!(task.execute(&snapshot).await.unwrap().is_some());
    }
    let mut reopened = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(reopened.version().version, version_after_zero_match_writes);
    assert_eq!(
        reopened.load_indices().await.unwrap().as_ref(),
        old_indices.as_ref()
    );
    assert_eq!(hits(&reopened, "oldtoken", true).await, 19);
    assert_eq!(hits(&reopened, "newtoken", false).await, 1);
    assert_eq!(hits(&reopened, "newtoken", true).await, 0);
    let mut failing = lance::dataset::builder::DatasetBuilder::from_uri(uri.to_str().unwrap())
        .with_commit_handler(Arc::new(RejectManifestPublish))
        .load()
        .await
        .unwrap();
    let error = failing.optimize_indices(&options).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected_manifest_publish_failure"),
        "{error}"
    );
    let after_failed_publish = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(
        after_failed_publish.version().version,
        version_after_zero_match_writes
    );
    assert_eq!(
        after_failed_publish.load_indices().await.unwrap().as_ref(),
        old_indices.as_ref()
    );
    assert_eq!(hits(&after_failed_publish, "oldtoken", true).await, 19);
    assert_eq!(hits(&after_failed_publish, "newtoken", true).await, 0);
    reopened.optimize_indices(&options).await.unwrap();
    assert_eq!(hits(&reopened, "oldtoken", true).await, 19);
    assert_eq!(hits(&reopened, "newtoken", true).await, 1);
    let current = update_text(Arc::new(reopened), Some("thirdtoken")).await;
    let mut current = current.as_ref().clone();
    current
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(hits(&current, "oldtoken", true).await, 19);
    assert_eq!(hits(&current, "newtoken", true).await, 0);
    assert_eq!(hits(&current, "thirdtoken", true).await, 1);
    assert!(
        current
            .load_indices()
            .await
            .unwrap()
            .iter()
            .all(|index| index.fts_invalidation().unwrap().is_empty())
    );
    // Restore an earlier dirty snapshot after later index replacement. Both
    // its old postings and its exact mask must return together.
    let mut restored = current.checkout_version(version).await.unwrap();
    restored.restore().await.unwrap();
    let mut restored = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(hits(&restored, "oldtoken", true).await, 19);
    assert_eq!(hits(&restored, "newtoken", false).await, 1);
    assert_eq!(hits(&restored, "newtoken", true).await, 0);
    assert_eq!(hits(&restored, "thirdtoken", false).await, 0);
    assert_eq!(
        restored.load_indices().await.unwrap()[0]
            .fts_invalidation()
            .unwrap()
            .len(),
        1
    );
    restored.optimize_indices(&options).await.unwrap();
    assert_eq!(hits(&restored, "newtoken", true).await, 1);
    // Restore the pre-update version too: no dirty rows should remain.
    let mut original = restored.checkout_version(2_u64).await.unwrap();
    original.restore().await.unwrap();
    let original = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(hits(&original, "oldtoken", true).await, 20);
    assert_eq!(hits(&original, "newtoken", false).await, 0);
    assert!(
        original.load_indices().await.unwrap()[0]
            .fts_invalidation()
            .unwrap()
            .is_empty()
    );
}

#[rstest::rstest]
#[case::physical_addresses(false)]
#[case::stable_row_ids(true)]
#[tokio::test]
async fn repeated_updates_match_direct_scan_after_every_repair(#[case] stable_row_ids: bool) {
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "preserved",
            Arc::new(StringArray::from(vec!["unchanged"; 20])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("preserved", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(schema, batch.columns().to_vec()).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("differential.lance");
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 5,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let tokens = ["oldtoken", "newtoken", "thirdtoken"];
    let values = [
        Some("newtoken"),
        None,
        Some("thirdtoken"),
        Some("oldtoken"),
        Some("oldtoken"),
    ];
    for round in 0..20 {
        let updated = update_text(Arc::new(dataset), values[round % values.len()]).await;
        dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
        assert_eq!(updated.version().version, dataset.version().version);
        let rows = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(rows.num_rows(), 20);
        assert_eq!(rows["preserved"].as_ref(), batch["preserved"].as_ref());
        let expected: Vec<_> = tokens
            .iter()
            .map(|token| {
                rows["text"]
                    .as_string::<i32>()
                    .iter()
                    .filter(|value| *value == Some(*token))
                    .count()
            })
            .collect();
        for (token, expected) in tokens.iter().zip(&expected) {
            assert_eq!(
                hits(&dataset, token, false).await,
                *expected,
                "ordinary FTS diverged at round {round}, token {token}"
            );
        }
        // Multiple consecutive writes precede some repairs, including repeated
        // values and NULL; use fresh handles to avoid hiding persistence bugs.
        if round % 3 == 2 || round == 19 {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
            for (token, expected) in tokens.iter().zip(&expected) {
                assert_eq!(
                    hits(&dataset, token, true).await,
                    *expected,
                    "repaired FTS diverged at round {round}, token {token}"
                );
            }
            assert!(
                dataset
                    .load_indices()
                    .await
                    .unwrap()
                    .iter()
                    .all(|index| index.fts_invalidation().unwrap().is_empty())
            );
            let statistics: serde_json::Value =
                serde_json::from_str(&dataset.index_statistics("fts").await.unwrap()).unwrap();
            assert_eq!(statistics["num_unindexed_rows"], 0);
        }
    }
}

#[rstest::rstest]
#[case::physical_addresses(false)]
#[case::stable_row_ids(true)]
#[tokio::test]
async fn randomized_multirow_updates_match_independent_oracle(#[case] stable_row_ids: bool) {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("randomized.lance");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("preserved", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..32)),
            Arc::new(StringArray::from(vec!["oldtoken"; 32])),
            Arc::new(Int32Array::from_iter_values(100..132)),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 8,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let tokens = ["oldtoken", "newtoken", "thirdtoken", "fourthtoken"];
    let mut oracle = vec![Some("oldtoken"); 32];
    let mut state = 0x19a7_43b2_u64;
    let mut dirty = std::collections::BTreeSet::new();
    let mut initial_scan = dataset.scan();
    initial_scan.with_row_address();
    let original = initial_scan.try_into_batch().await.unwrap();
    for round in 0..24 {
        let mut changes = std::collections::BTreeMap::new();
        for _ in 0..7 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let id = ((state >> 32) % 32) as i32;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let choice = ((state >> 32) % 5) as usize;
            changes.insert(
                id,
                if choice == 4 {
                    None
                } else {
                    Some(tokens[choice])
                },
            );
        }
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        let source = RecordBatch::try_new(
            source_schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(changes.keys().copied())),
                Arc::new(StringArray::from(
                    changes.values().copied().collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        for (&id, &value) in &changes {
            oracle[id as usize] = value;
            dirty.insert(id);
        }
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
                vec![Ok(source)],
                source_schema,
            ))))
            .await
            .unwrap();
        dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
        assert_eq!(updated.version().version, dataset.version().version);
        let mut scan = dataset.scan();
        scan.with_row_address();
        let actual = scan.try_into_batch().await.unwrap();
        assert_eq!(
            actual["text"].as_string::<i32>().iter().collect::<Vec<_>>(),
            oracle
        );
        for column in ["id", "preserved", "_rowaddr"] {
            assert_eq!(
                actual[column].as_ref(),
                original[column].as_ref(),
                "{column} round {round}"
            );
        }
        for token in tokens {
            let expected: Vec<i32> = oracle
                .iter()
                .enumerate()
                .filter(|(_, value)| **value == Some(token))
                .map(|(id, _)| id as i32)
                .collect();
            let mut scan = dataset.scan();
            scan.project(&["id"]).unwrap();
            scan.full_text_search(FullTextSearchQuery::new(token.to_owned()))
                .unwrap();
            let result = scan.try_into_batch().await.unwrap();
            let mut ids = result["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .to_vec();
            ids.sort_unstable();
            assert_eq!(ids, expected, "ordinary query round {round}, token {token}");
            scan.fast_search();
            let result = scan.try_into_batch().await.unwrap();
            let ids = result["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values();
            assert!(
                ids.iter()
                    .all(|id| !dirty.contains(id) && oracle[*id as usize] == Some(token)),
                "fast query returned stale row round {round}, token {token}"
            );
        }
        if round % 4 == 3 {
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
            dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
            dirty.clear();
            for token in tokens {
                let expected = oracle.iter().filter(|value| **value == Some(token)).count();
                assert_eq!(
                    hits(&dataset, token, true).await,
                    expected,
                    "repair round {round}, token {token}"
                );
            }
        }
    }
}

#[tokio::test]
async fn rewrite_columns_preserves_unchanged_fts_rows() {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("table").to_str().unwrap().to_owned();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("untouched", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..1000)),
            Arc::new(StringArray::from(vec!["oldtoken"; 1000])),
            Arc::new(StringArray::from(vec!["preserved"; 1000])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 500,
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
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(hits(&dataset, "oldtoken", true).await, 1000);
    let indexed_snapshot = dataset.clone();

    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 501])),
            Arc::new(StringArray::from(vec!["newtoken"; 2])),
        ],
    )
    .unwrap();
    let job = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap();
    let (dataset, _) = job
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            source_schema,
        ))))
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let indices = dataset.load_indices().await.unwrap();
    let fts = indices
        .iter()
        .find(|index| {
            index.fields.len() == 1
                && index
                    .index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("InvertedIndexDetails"))
        })
        .unwrap();
    assert_eq!(fts.fts_invalidation().unwrap().len(), 2);
    let statistics: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics(&fts.name).await.unwrap()).unwrap();
    assert_eq!(statistics["num_indexed_rows"], 998);
    assert_eq!(statistics["num_unindexed_rows"], 2);
    assert_eq!(hits(&indexed_snapshot, "oldtoken", true).await, 1000);
    assert_eq!(hits(&indexed_snapshot, "newtoken", false).await, 0);
    let historical = Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_version(indexed_snapshot.version().version)
        .await
        .unwrap();
    assert_eq!(hits(&historical, "oldtoken", true).await, 1000);
    for (predicate, expected) in [("id = 501", 1), ("id = 2", 0), ("id >= 500", 1)] {
        let mut scan = dataset.scan();
        scan.filter(predicate).unwrap();
        scan.full_text_search(FullTextSearchQuery::new("newtoken".to_owned()))
            .unwrap();
        assert_eq!(
            scan.try_into_batch().await.unwrap().num_rows(),
            expected,
            "{predicate}"
        );
    }
    let transaction = dataset
        .read_version_transaction(dataset.version().version)
        .await
        .unwrap()
        .transaction
        .unwrap();
    match transaction.operation {
        lance::dataset::transaction::Operation::Update {
            updated_fragment_offsets: Some(offsets),
            ..
        } => {
            assert_eq!(offsets.0.len(), 2, "both fragments must retain row offsets");
            for fragment in [0, 1] {
                let selected = offsets.0.get(&fragment).unwrap();
                assert_eq!(selected.len(), 1);
                assert!(selected.contains(1));
            }
        }
        other => panic!("expected persisted RewriteColumns row offsets, got {other:?}"),
    }
    assert_eq!(hits(&dataset, "oldtoken", false).await, 998);
    assert_eq!(hits(&dataset, "newtoken", false).await, 2);
    assert_eq!(hits(&dataset, "newtoken", true).await, 0);
    assert_eq!(
        hits(&dataset, "oldtoken", true).await,
        998,
        "only the two updated rows should lose FTS coverage"
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("untouched", DataType::Utf8, true),
    ]));
    let source = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![2, 502])),
            Arc::new(StringArray::from(vec!["changedunrelated"; 2])),
        ],
    )
    .unwrap();
    let before = dataset.load_indices().await.unwrap();
    let (dataset, _) = MergeInsertBuilder::try_new(dataset, vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            schema,
        ))))
        .await
        .unwrap();
    assert_eq!(
        before.as_ref(),
        dataset.load_indices().await.unwrap().as_ref(),
        "Changing an unrelated column must preserve FTS metadata exactly"
    );
    assert_eq!(hits(&dataset, "oldtoken", true).await, 998);
    assert_eq!(hits(&dataset, "newtoken", false).await, 2);
    assert_eq!(hits(&dataset, "newtoken", true).await, 0);
    // Run deletion after the unrelated-column check so both operate on the
    // latest committed version, rather than accidentally testing stale writers.
    let mut deleted = dataset.as_ref().clone();
    deleted.delete("id = 1").await.unwrap();
    let statistics: serde_json::Value =
        serde_json::from_str(&deleted.index_statistics(&fts.name).await.unwrap()).unwrap();
    assert_eq!(statistics["num_indexed_rows"], 998);
    assert_eq!(
        statistics["num_unindexed_rows"], 1,
        "Deleted invalidated rows must not count as repair work"
    );
    assert_eq!(hits(&deleted, "newtoken", false).await, 1);
    deleted
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&deleted, "newtoken", true).await, 1);
    assert_eq!(hits(&deleted, "oldtoken", true).await, 998);
}

#[rstest::rstest]
#[case::physical_direct(false, false)]
#[case::stable_direct(true, false)]
#[case::physical_compact(false, true)]
#[case::stable_compact(true, true)]
#[tokio::test]
async fn bounded_repair_preserves_visibility(
    #[case] stable_row_ids: bool,
    #[case] compact_mapping: bool,
) {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("table").to_str().unwrap().to_owned();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("untouched", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..1000)),
            Arc::new(StringArray::from(vec!["oldtoken"; 1000])),
            Arc::new(StringArray::from(vec!["preserved"; 1000])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 250,
            enable_stable_row_ids: stable_row_ids,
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
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 501])),
            Arc::new(StringArray::from(vec!["newtoken"; 3])),
        ],
    )
    .unwrap();
    let job = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap();
    let (dataset, _) = job
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            source_schema,
        ))))
        .await
        .unwrap();
    let dataset = dataset.as_ref().clone();

    assert_eq!(hits(&dataset, "newtoken", false).await, 3);
    assert_eq!(hits(&dataset, "newtoken", true).await, 0);
    let mut bounded = OptimizeOptions::append();
    bounded.max_rows_per_task = Some(1);
    let plan = lance::index::optimize::plan_optimize_indices(&dataset, &bounded)
        .await
        .unwrap();
    assert!(
        plan.tasks.is_empty(),
        "a single oversized fragment is skipped"
    );
    bounded.index_names = Some(vec!["text_idx".to_owned()]);
    let error = lance::index::optimize::plan_optimize_indices(&dataset, &bounded)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("exceeds the configured row limit"),
        "{error}"
    );
    bounded.index_names = None;
    bounded.max_rows_per_segment = Some(2);
    let oversized = lance::index::optimize::plan_optimize_indices(&dataset, &bounded)
        .await
        .unwrap();
    assert!(oversized.tasks.is_empty());
    bounded.max_rows_per_segment = Some(250);
    bounded.max_rows_per_task = Some(250);
    let plan = lance::index::optimize::plan_optimize_indices(&dataset, &bounded)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 4);
    assert_eq!(plan.merges.len(), 4);
    assert_eq!(
        plan.tasks
            .iter()
            .flat_map(|task| task.fragments.iter().copied())
            .collect::<std::collections::HashSet<_>>()
            .len(),
        4,
        "repair must also retain both clean indexed fragments"
    );
    let plan = serde_json::from_slice::<lance::index::optimize::OptimizeIndicesPlan>(
        &serde_json::to_vec(&plan).unwrap(),
    )
    .unwrap();
    let repair_snapshot = Dataset::open(&uri).await.unwrap();
    let dataset = update_text_rows(Arc::new(dataset), vec![3], Some("racedtoken")).await;
    let mut dataset = dataset.as_ref().clone();
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.push(task.execute(&repair_snapshot).await.unwrap().unwrap());
    }
    let partial = plan.merges[0]
        .execute(&repair_snapshot, &built[..1])
        .await
        .unwrap()
        .unwrap();
    let version_before_partial = dataset.version().version;
    let error =
        lance::index::optimize::commit_optimize_indices(&mut dataset, vec![partial], &bounded)
            .await
            .unwrap_err();
    assert!(
        error.to_string().contains("Incomplete FTS repair"),
        "{error}"
    );
    assert_eq!(dataset.version().version, version_before_partial);
    let mut merged = Vec::new();
    for merge in &plan.merges {
        let result = merge
            .execute(&repair_snapshot, &built)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.segment.fragment_bitmap.as_ref().unwrap().len(), 1);
        merged.push(result);
    }
    lance::index::optimize::commit_optimize_indices(&mut dataset, merged, &bounded)
        .await
        .unwrap();
    assert_eq!(hits(&dataset, "newtoken", true).await, 3);
    assert_eq!(hits(&dataset, "racedtoken", false).await, 1);
    assert_eq!(hits(&dataset, "racedtoken", true).await, 0);
    assert!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .map(|index| index.fts_invalidation().unwrap().len())
            .sum::<u64>()
            >= 1,
        "a later rewrite must remain invalidated after older repair publication"
    );
    assert_eq!(hits(&dataset, "oldtoken", true).await, 996);
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&dataset, "newtoken", false).await, 3);
    assert_eq!(
        hits(&dataset, "newtoken", true).await,
        3,
        "fast FTS lost repaired rows; segments={:?}",
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "text_idx")
            .map(|index| (index.uuid, index.fragment_bitmap.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(hits(&dataset, "oldtoken", true).await, 996);
    for index in dataset.load_indices().await.unwrap().iter() {
        assert!(index.fts_invalidation().unwrap().is_empty());
    }
    let reopened = Dataset::open(&uri).await.unwrap();
    assert_eq!(hits(&reopened, "newtoken", true).await, 3);
    assert_eq!(hits(&reopened, "oldtoken", true).await, 996);
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&dataset, "newtoken", true).await, 3);
    // Repeated updates, NULL and a return to the original value must not
    // resurrect postings from any older value.
    let dataset = update_text(Arc::new(dataset), Some("thirdtoken")).await;
    let dataset = update_text(dataset, None).await;
    assert_eq!(hits(&dataset, "newtoken", false).await, 2);
    assert_eq!(hits(&dataset, "newtoken", true).await, 2);
    assert_eq!(hits(&dataset, "thirdtoken", false).await, 0);
    assert_eq!(hits(&dataset, "thirdtoken", true).await, 0);
    let dataset = update_text(dataset, Some("oldtoken")).await;
    assert_eq!(hits(&dataset, "oldtoken", false).await, 997);
    assert_eq!(hits(&dataset, "oldtoken", true).await, 996);
    let mut dataset = dataset.as_ref().clone();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&dataset, "oldtoken", true).await, 997);
    assert_eq!(hits(&dataset, "newtoken", true).await, 2);
    assert_eq!(hits(&dataset, "thirdtoken", true).await, 0);
    // Publish a repair built from an older snapshot after another update.
    // The newer write must remain invalidated, not be cleared by that repair.
    let snapshot = update_text(Arc::new(dataset), Some("newtoken")).await;
    let options = OptimizeOptions::append();
    let plan = lance::index::optimize::plan_optimize_indices(&snapshot, &options)
        .await
        .unwrap();
    assert!(!plan.tasks.is_empty());
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.extend(task.execute(&snapshot).await.unwrap());
    }
    let mut merged = Vec::new();
    for merge in &plan.merges {
        merged.extend(merge.execute(&snapshot, &built).await.unwrap());
    }
    let current = update_text(snapshot, Some("thirdtoken")).await;
    let mut current = current.as_ref().clone();
    lance::index::optimize::commit_optimize_indices(&mut current, merged, &options)
        .await
        .unwrap();
    assert_eq!(hits(&current, "thirdtoken", false).await, 1);
    assert_eq!(hits(&current, "thirdtoken", true).await, 0);
    assert_eq!(hits(&current, "newtoken", true).await, 2);
    assert_eq!(hits(&current, "oldtoken", true).await, 996);
    let indices = current.load_indices().await.unwrap();
    assert_eq!(indices[0].fts_invalidation().unwrap().len(), 1);
    current.optimize_indices(&options).await.unwrap();
    assert_eq!(hits(&current, "thirdtoken", true).await, 1);
    let append_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("untouched", DataType::Utf8, true),
    ]));
    let appended = RecordBatch::try_new(
        append_schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(1000..1500)),
            Arc::new(StringArray::from(vec!["oldtoken"; 500])),
            Arc::new(StringArray::from(vec!["preserved"; 500])),
        ],
    )
    .unwrap();
    let mut current = Dataset::write(
        RecordBatchIterator::new(vec![Ok(appended)], append_schema),
        &uri,
        Some(WriteParams {
            mode: lance::dataset::write::WriteMode::Append,
            max_rows_per_file: 500,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    current.optimize_indices(&options).await.unwrap();
    assert_eq!(current.load_indices().await.unwrap().len(), 2);
    let current = update_text(Arc::new(current), Some("fourthtoken")).await;
    assert_eq!(hits(&current, "fourthtoken", false).await, 1);
    assert_eq!(hits(&current, "fourthtoken", true).await, 0);
    assert_eq!(hits(&current, "thirdtoken", true).await, 0);
    assert_eq!(hits(&current, "oldtoken", true).await, 1496);
    let current = update_text_rows(current, vec![2], Some("deletedtoken")).await;
    assert_eq!(hits(&current, "deletedtoken", false).await, 1);
    assert_eq!(hits(&current, "deletedtoken", true).await, 0);
    let current = update_text_rows(current, vec![1100], Some("appendedtoken")).await;
    assert_eq!(hits(&current, "appendedtoken", false).await, 1);
    assert_eq!(hits(&current, "appendedtoken", true).await, 0);
    let mut current = current.as_ref().clone();
    if stable_row_ids {
        let before_deferred_compact = current.version().version;
        let error = lance::dataset::optimize::compact_files(
            &mut current,
            lance::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 2000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap_err();
        let error_message = error.to_string();
        assert!(
            error_message.contains("Cannot compact with defer_index_remap"),
            "{error}"
        );
        assert_eq!(current.version().version, before_deferred_compact);
    }
    current.delete("id = 2").await.unwrap();
    current.delete("id = 1101").await.unwrap();
    let old_mask_fragments = current
        .load_indices()
        .await
        .unwrap()
        .iter()
        .flat_map(|index| {
            index
                .fts_invalidation()
                .unwrap()
                .rows()
                .keys()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect::<std::collections::HashSet<_>>();
    let compact_options = lance::dataset::optimize::CompactionOptions {
        target_rows_per_fragment: 2000,
        materialize_deletions: true,
        materialize_deletions_threshold: 0.0,
        index_remap_mode: if compact_mapping {
            lance::dataset::optimize::IndexRemapMode::Compact
        } else {
            lance::dataset::optimize::IndexRemapMode::Direct
        },
        ..Default::default()
    };
    let compact_plan = lance::dataset::optimize::plan_compaction(&current, &compact_options)
        .await
        .unwrap();
    let planned_sources = compact_plan
        .tasks
        .iter()
        .flat_map(|task| task.fragments.iter().map(|fragment| fragment.id as u32))
        .collect::<std::collections::HashSet<_>>();
    assert!(
        old_mask_fragments.is_subset(&planned_sources),
        "every invalidated fragment should be physically rewritten: \
         masks={old_mask_fragments:?}, planned={planned_sources:?}"
    );
    let compacted = lance::dataset::optimize::compact_files(&mut current, compact_options, None)
        .await
        .unwrap();
    assert!(
        compacted.fragments_removed > 0,
        "test must exercise a physical rewrite"
    );
    assert_eq!(hits(&current, "fourthtoken", false).await, 1);
    assert_eq!(hits(&current, "fourthtoken", true).await, 0);
    assert_eq!(hits(&current, "deletedtoken", true).await, 0);
    assert_eq!(hits(&current, "appendedtoken", false).await, 1);
    assert_eq!(hits(&current, "appendedtoken", true).await, 0);
    assert_eq!(hits(&current, "oldtoken", true).await, 1494);
    assert_eq!(
        current
            .load_indices()
            .await
            .unwrap()
            .iter()
            .map(|index| index.fts_invalidation().unwrap().len())
            .sum::<u64>(),
        2,
        "compaction must translate both segment masks and drop the invalidated deleted row"
    );
    let live_fragments = current
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<std::collections::HashSet<_>>();
    assert!(
        current
            .load_indices()
            .await
            .unwrap()
            .iter()
            .flat_map(|index| index
                .fts_invalidation()
                .unwrap()
                .rows()
                .keys()
                .copied()
                .collect::<Vec<_>>())
            .all(|fragment| live_fragments.contains(&fragment)),
        "compacted FTS masks must reference only live fragments"
    );
    let live_fragments = current
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<std::collections::HashSet<_>>();
    let retired_mask_fragments = &old_mask_fragments - &live_fragments;
    let new_mask_fragments = current
        .load_indices()
        .await
        .unwrap()
        .iter()
        .flat_map(|index| {
            index
                .fts_invalidation()
                .unwrap()
                .rows()
                .keys()
                .copied()
                .collect::<Vec<_>>()
        })
        .collect::<std::collections::HashSet<_>>();
    assert!(
        retired_mask_fragments.is_disjoint(&new_mask_fragments),
        "FTS masks must not reference retired source fragments: \
         retired={retired_mask_fragments:?}, new={new_mask_fragments:?}"
    );
    current.optimize_indices(&options).await.unwrap();
    assert_eq!(current.load_indices().await.unwrap().len(), 1);
    assert_eq!(hits(&current, "fourthtoken", true).await, 1);
    assert_eq!(hits(&current, "thirdtoken", true).await, 0);
    assert_eq!(hits(&current, "oldtoken", true).await, 1494);
    lance::dataset::optimize::compact_files(
        &mut current,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 2000,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(current.get_fragments().len(), 1);
    assert_eq!(hits(&current, "fourthtoken", false).await, 1);
    assert_eq!(hits(&current, "fourthtoken", true).await, 1);
    assert_eq!(hits(&current, "oldtoken", true).await, 1494);
}

#[rstest::rstest]
#[case::legacy(false, false, false)]
#[case::tagged(true, false, false)]
#[case::tagged_two_segments(true, true, false)]
#[case::tagged_bounded(true, true, true)]
#[tokio::test]
async fn nonempty_fragment_reuse_repairs_current_address_mask(
    #[case] tagged: bool,
    #[case] multiple_segments: bool,
    #[case] bounded: bool,
) {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("fts_fri").to_string_lossy().into_owned();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
        Field::new("untouched", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "untouched",
            Arc::new(StringArray::from(vec!["stable"; 20])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".to_owned()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    if multiple_segments {
        let append = RecordBatch::try_from_iter(vec![
            (
                "id",
                Arc::new(Int32Array::from_iter_values(20..40)) as arrow_array::ArrayRef,
            ),
            (
                "text",
                Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
            ),
            (
                "untouched",
                Arc::new(StringArray::from(vec!["stable"; 20])) as arrow_array::ArrayRef,
            ),
        ])
        .unwrap();
        dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(append.clone())], append.schema()),
            &uri,
            Some(WriteParams {
                mode: lance::dataset::write::WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|index| index.name == "fts")
                .count(),
            2
        );
    }
    let original_fts = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "fts")
        .cloned()
        .collect::<Vec<_>>();
    lance::dataset::optimize::compact_files(
        &mut dataset,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: if bounded { 20 } else { 100 },
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let fri = indices
        .iter()
        .find(|index| index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
        .expect("deferred compaction should record fragment reuse");
    assert!(!fri.fragment_bitmap.as_ref().unwrap().is_empty());

    if tagged {
        // Lift the real legacy compaction history to a tagged fixture while
        // restoring the FTS segment's stored source provenance.
        let mut tagged_fri = fri.clone();
        tagged_fri.index_version = 1;
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.version += 1;
        manifest.transaction_file = None;
        manifest.transaction_section = None;
        manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        let (store, base) = lance_io::object_store::ObjectStore::from_uri(&uri)
            .await
            .unwrap();
        let mut fixture_indices = original_fts;
        fixture_indices.push(tagged_fri);
        lance_table::io::commit::ConditionalPutCommitHandler
            .commit(
                &mut manifest,
                Some(fixture_indices),
                &base,
                &store,
                lance_table::io::commit::write_manifest_file_to_path,
                dataset.manifest_location().naming_scheme,
                None,
            )
            .await
            .unwrap();
        dataset = Dataset::open(&uri).await.unwrap();
        assert!(
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .any(
                    |index| index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME
                        && index.index_version == 1
                )
        );
        assert_eq!(
            hits(&dataset, "oldtoken", true).await,
            if multiple_segments { 40 } else { 20 }
        );
    }

    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(StringArray::from(vec!["newtoken"])),
        ],
    )
    .unwrap();
    let (dataset, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_owned()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute(reader_to_stream(Box::new(RecordBatchIterator::new(
            vec![Ok(source)],
            source_schema,
        ))))
        .await
        .unwrap();
    if multiple_segments {
        update_text_rows(dataset, vec![21], Some("othertoken")).await;
        let reopened = Dataset::open(&uri).await.unwrap();
        assert_eq!(hits(&reopened, "oldtoken", true).await, 38);
        assert_eq!(hits(&reopened, "newtoken", false).await, 1);
        assert_eq!(hits(&reopened, "othertoken", false).await, 1);
        assert_eq!(hits(&reopened, "newtoken", true).await, 0);
        assert_eq!(hits(&reopened, "othertoken", true).await, 0);
        let mut options = OptimizeOptions::append();
        if bounded {
            options.max_rows_per_task = Some(20);
            options.max_rows_per_segment = Some(20);
        }
        let repair_plan = lance::index::optimize::plan_optimize_indices(&reopened, &options)
            .await
            .unwrap();
        let mut built = Vec::new();
        if bounded {
            assert_eq!(repair_plan.tasks.len(), 2);
            assert_eq!(repair_plan.merges.len(), 2);
        }
        for task in &repair_plan.tasks {
            built.extend(task.execute(&reopened).await.unwrap());
        }
        let mut merged = Vec::new();
        for merge in &repair_plan.merges {
            merged.extend(merge.execute(&reopened, &built).await.unwrap());
        }
        if bounded {
            let mut incomplete = reopened.clone();
            let error = lance::index::optimize::commit_optimize_indices(
                &mut incomplete,
                merged[..1].to_vec(),
                &options,
            )
            .await
            .unwrap_err();
            assert!(
                error.to_string().contains("Incomplete FTS repair"),
                "{error}"
            );
        }
        let current = update_text_rows(Arc::new(reopened), vec![3], Some("racedtoken")).await;
        let mut current = current.as_ref().clone();
        lance::index::optimize::commit_optimize_indices(&mut current, merged, &options)
            .await
            .unwrap();
        let mut reopened = Dataset::open(&uri).await.unwrap();
        assert_eq!(hits(&reopened, "oldtoken", true).await, 37);
        assert_eq!(hits(&reopened, "racedtoken", false).await, 1);
        assert_eq!(hits(&reopened, "racedtoken", true).await, 0);
        reopened.optimize_indices(&options).await.unwrap();
        let reopened = Dataset::open(&uri).await.unwrap();
        assert_eq!(hits(&reopened, "oldtoken", true).await, 37);
        assert_eq!(hits(&reopened, "newtoken", true).await, 1);
        assert_eq!(hits(&reopened, "othertoken", true).await, 1);
        assert_eq!(hits(&reopened, "racedtoken", true).await, 1);
        return;
    }
    assert_eq!(hits(&dataset, "oldtoken", false).await, 19);
    assert_eq!(hits(&dataset, "oldtoken", true).await, 19);
    assert_eq!(hits(&dataset, "newtoken", false).await, 1);
    assert_eq!(hits(&dataset, "newtoken", true).await, 0);
    let reopened = Dataset::open(&uri).await.unwrap();
    assert_eq!(hits(&reopened, "oldtoken", true).await, 19);
    assert_eq!(hits(&reopened, "newtoken", false).await, 1);
    assert_eq!(hits(&reopened, "newtoken", true).await, 0);
    let statistics: serde_json::Value =
        serde_json::from_str(&reopened.index_statistics("fts").await.unwrap()).unwrap();
    assert_eq!(statistics["num_indexed_rows"], 19);
    assert_eq!(statistics["num_unindexed_rows"], 1);
    assert!(
        reopened
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(|index| index.fts_invalidation().unwrap().len() == 1),
        "the test must exercise a persisted row mask under non-empty FRI"
    );
    let mut repaired = reopened;
    repaired
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&repaired, "oldtoken", true).await, 19);
    assert_eq!(hits(&repaired, "newtoken", true).await, 1);
    assert!(
        repaired
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "fts")
            .all(|index| index.fts_invalidation().unwrap().is_empty()),
        "repair should consume the current-address mask under a non-empty FRI"
    );
    let dirty_version = dataset.version().version;
    let dirty_snapshot = repaired.checkout_version(dirty_version).await.unwrap();
    assert_eq!(hits(&dirty_snapshot, "oldtoken", true).await, 19);
    assert_eq!(hits(&dirty_snapshot, "newtoken", false).await, 1);
    assert_eq!(hits(&dirty_snapshot, "newtoken", true).await, 0);

    // Repeat writes against source provenance before publication, then delete
    // another invalidated row. Repair must not resurrect an older posting.
    let mut restored = dirty_snapshot;
    restored.restore().await.unwrap();
    let updated = update_text(Arc::new(restored), Some("thirdtoken")).await;
    let updated = update_text(updated, None).await;
    let updated = update_text_rows(updated, vec![2], Some("deletedtoken")).await;
    let mut updated = updated.as_ref().clone();
    updated.delete("id = 2").await.unwrap();
    let mut updated = Dataset::open(&uri).await.unwrap();
    assert_eq!(hits(&updated, "oldtoken", true).await, 18);
    assert_eq!(hits(&updated, "newtoken", false).await, 0);
    assert_eq!(hits(&updated, "thirdtoken", false).await, 0);
    assert_eq!(hits(&updated, "deletedtoken", false).await, 0);
    updated
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let updated = Dataset::open(&uri).await.unwrap();
    assert_eq!(hits(&updated, "oldtoken", true).await, 18);
    assert_eq!(hits(&updated, "newtoken", true).await, 0);
    assert_eq!(hits(&updated, "thirdtoken", true).await, 0);
    assert_eq!(hits(&updated, "deletedtoken", true).await, 0);
}

#[rstest::rstest]
#[case::physical_disjoint(false, false, false)]
#[case::stable_disjoint(true, false, false)]
#[case::physical_conflict(false, true, false)]
#[case::stable_conflict(true, true, false)]
#[case::deferred_disjoint(false, false, true)]
#[case::deferred_conflict(false, true, true)]
#[tokio::test]
async fn compact_preserves_concurrent_mask_on_unrewritten_fragment(
    #[case] stable_row_ids: bool,
    #[case] same_fragment: bool,
    #[case] deferred: bool,
) {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("compact-race.lance");
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "untouched",
            Arc::new(StringArray::from(vec!["stable"; 20])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 10,
            enable_stable_row_ids: stable_row_ids,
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
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let snapshot = update_text(Arc::new(dataset), Some("newtoken")).await;
    let mut snapshot = snapshot.as_ref().clone();
    snapshot.delete("id = 0").await.unwrap();
    let options = lance::dataset::optimize::CompactionOptions {
        target_rows_per_fragment: 100,
        materialize_deletions_threshold: 0.0,
        excluded_fragment_ids: vec![1],
        defer_index_remap: deferred,
        ..Default::default()
    };
    let plan = lance::dataset::optimize::plan_compaction(&snapshot, &options)
        .await
        .unwrap();
    assert_eq!(plan.num_tasks(), 1);
    let mut results = Vec::new();
    for task in plan.compaction_tasks() {
        results.push(task.execute(&snapshot).await.unwrap());
    }
    let current = update_text_rows(
        Arc::new(snapshot),
        vec![if same_fragment { 2 } else { 11 }],
        Some("racedtoken"),
    )
    .await;
    let mut current = current.as_ref().clone();
    let commit = lance::dataset::optimize::commit_compaction(
        &mut current,
        results,
        Arc::new(lance::dataset::index::DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await;
    if same_fragment {
        assert!(
            commit.is_err(),
            "stale compaction must conflict with a source-fragment update"
        );
    } else {
        commit.unwrap();
    }
    let reopened = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(hits(&reopened, "oldtoken", true).await, 17);
    assert_eq!(hits(&reopened, "newtoken", false).await, 1);
    assert_eq!(hits(&reopened, "newtoken", true).await, 0);
    assert_eq!(hits(&reopened, "racedtoken", false).await, 1);
    assert_eq!(hits(&reopened, "racedtoken", true).await, 0);
    assert_eq!(
        reopened
            .load_indices()
            .await
            .unwrap()
            .iter()
            .map(|index| index.fts_invalidation().unwrap().len())
            .sum::<u64>(),
        2
    );
}

#[rstest::rstest]
#[case::legacy(false, false)]
#[case::tagged(true, false)]
#[case::tagged_external(true, true)]
#[tokio::test]
async fn deferred_compaction_translates_dirty_mask_atomically(
    #[case] tagged: bool,
    #[case] external_history: bool,
) {
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("dirty-deferred.lance");
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "keep",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 10,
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
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    if tagged {
        let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
        let mut entry = indices[0].clone();
        entry.uuid = uuid::Uuid::new_v4();
        entry.name = lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME.to_owned();
        entry.fields.clear();
        entry.index_version = 1;
        entry.fragment_bitmap = Some(roaring::RoaringBitmap::new());
        entry.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".to_owned(),
            value: vec![10, 0],
        }));
        entry.files = None;
        indices.push(entry);
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.version += 1;
        manifest.transaction_file = None;
        manifest.transaction_section = None;
        manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        let (store, base) = lance_io::object_store::ObjectStore::from_uri(uri.to_str().unwrap())
            .await
            .unwrap();
        if external_history {
            let mut content = fri_pb::InlineContent::default();
            for source in 10_000_u32..15_000 {
                let mut addresses = Vec::new();
                roaring::RoaringTreemap::from_iter([u64::from(source) << 32])
                    .serialize_into(&mut addresses)
                    .unwrap();
                let digest = |id| fri_pb::FragmentDigest {
                    id,
                    physical_rows: 1,
                    num_deleted_rows: 0,
                };
                content.transitions.push(fri_pb::Transition {
                    sources: vec![digest(u64::from(source))],
                    destinations: vec![digest(u64::from(source + 10_000))],
                    mapping: Some(fri_pb::transition::Mapping::OrderedCompaction(
                        fri_pb::OrderedCompaction {
                            changed_row_addrs: addresses,
                        },
                    )),
                });
            }
            let bytes = content.encode_to_vec();
            assert!(bytes.len() > 204800, "fixture must force history spilling");
            let entry = indices.last_mut().unwrap();
            entry.fragment_bitmap = Some((10_000_u32..15_000).chain(20_000..25_000).collect());
            let path = base
                .clone()
                .join("_indices")
                .join(entry.uuid.to_string())
                .join("details.binpb");
            let mut writer = store.create(&path).await.unwrap();
            writer.write_all(&bytes).await.unwrap();
            writer.shutdown().await.unwrap();
            entry.index_details = Some(Arc::new(prost_types::Any {
                type_url: "/lance.table.FragmentReuseIndexDetails".to_owned(),
                value: lance_table::format::pb::FragmentReuseIndexDetails {
                    content: Some(fri_pb::Content::External(
                        lance_table::format::pb::ExternalFile {
                            path: "details.binpb".to_owned(),
                            offset: 0,
                            size: bytes.len() as u64,
                        },
                    )),
                }
                .encode_to_vec(),
            }));
        }
        lance_table::io::commit::ConditionalPutCommitHandler
            .commit(
                &mut manifest,
                Some(indices),
                &base,
                &store,
                lance_table::io::commit::write_manifest_file_to_path,
                dataset.manifest_location().naming_scheme,
                None,
            )
            .await
            .unwrap();
        dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    }
    let dirty = update_text(Arc::new(dataset), Some("newtoken")).await;
    let dirty_version = dirty.version().version;
    let mut dirty = dirty.as_ref().clone();
    let metrics = lance::dataset::optimize::compact_files(
        &mut dirty,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 2);
    let mut reopened = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(hits(&reopened, "oldtoken", true).await, 19);
    assert_eq!(hits(&reopened, "newtoken", false).await, 1);
    assert_eq!(hits(&reopened, "newtoken", true).await, 0);
    let indices = reopened.load_indices().await.unwrap();
    let mask = indices
        .iter()
        .find(|index| index.name == "text_idx")
        .unwrap()
        .fts_invalidation()
        .unwrap();
    assert_eq!(mask.len(), 1);
    assert!(mask.rows().keys().all(|fragment| {
        reopened
            .get_fragments()
            .iter()
            .any(|live| live.id() as u32 == *fragment)
    }));
    let snapshot = reopened.checkout_version(dirty_version).await.unwrap();
    assert_eq!(hits(&snapshot, "oldtoken", true).await, 19);
    reopened.delete("id = 0").await.unwrap();
    let metrics = lance::dataset::optimize::compact_files(
        &mut reopened,
        lance::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 1);
    reopened = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(hits(&reopened, "oldtoken", true).await, 18);
    assert_eq!(hits(&reopened, "newtoken", false).await, 1);
    assert_eq!(hits(&reopened, "newtoken", true).await, 0);
    reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&reopened, "newtoken", true).await, 1);
}

#[rstest::rstest]
#[case::physical_addresses(false)]
#[case::stable_row_ids(true)]
#[tokio::test]
async fn repair_store_write_failure_preserves_published_mask(#[case] stable_row_ids: bool) {
    let enabled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let store_params = lance_io::object_store::ObjectStoreParams {
        object_store_wrapper: Some(Arc::new(RejectIndexWrites {
            enabled: enabled.clone(),
            attempts: attempts.clone(),
        })),
        ..Default::default()
    };
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "untouched",
            Arc::new(StringArray::from(vec!["stable"; 20])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 10,
            enable_stable_row_ids: stable_row_ids,
            store_params: Some(store_params),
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
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let dataset = update_text(Arc::new(dataset), Some("newtoken")).await;
    let mut dirty = dataset.as_ref().clone();
    let version = dirty.version().version;
    let indices = dirty.load_indices().await.unwrap();
    let values = dirty.scan().try_into_batch().await.unwrap();
    enabled.store(true, std::sync::atomic::Ordering::SeqCst);
    let error = dirty
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected_index_store_write_failure"),
        "{error}"
    );
    assert!(attempts.load(std::sync::atomic::Ordering::SeqCst) > 0);
    dirty.checkout_latest().await.unwrap();
    assert_eq!(dirty.version().version, version);
    assert_eq!(
        dirty.load_indices().await.unwrap().as_ref(),
        indices.as_ref()
    );
    assert_eq!(dirty.scan().try_into_batch().await.unwrap(), values);
    assert_eq!(hits(&dirty, "oldtoken", true).await, 19);
    assert_eq!(hits(&dirty, "newtoken", false).await, 1);
    assert_eq!(hits(&dirty, "newtoken", true).await, 0);
    enabled.store(false, std::sync::atomic::Ordering::SeqCst);
    dirty
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&dirty, "newtoken", true).await, 1);
    assert_eq!(hits(&dirty, "oldtoken", true).await, 19);
}

#[tokio::test]
async fn repair_process_termination_preserves_published_snapshot() {
    const CHILD_URI: &str = "LANCE_FTS_CRASH_CHILD_URI";
    const CHILD_READY: &str = "LANCE_FTS_CRASH_CHILD_READY";
    if let Ok(uri) = std::env::var(CHILD_URI) {
        let dataset = Dataset::open(&uri).await.unwrap();
        let plan =
            lance::index::optimize::plan_optimize_indices(&dataset, &OptimizeOptions::append())
                .await
                .unwrap();
        assert!(!plan.tasks.is_empty());
        let mut results = Vec::new();
        for task in &plan.tasks {
            results.extend(task.execute(&dataset).await.unwrap());
        }
        assert!(!results.is_empty());
        std::fs::write(std::env::var(CHILD_READY).unwrap(), b"built").unwrap();
        // The parent kills this worker after its files exist, before publication.
        std::future::pending::<()>().await;
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let uri = temp.path().join("crash.lance");
    let ready = temp.path().join("worker-ready");
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..20)) as arrow_array::ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["oldtoken"; 20])) as arrow_array::ArrayRef,
        ),
        (
            "untouched",
            Arc::new(StringArray::from(vec!["stable"; 20])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 10,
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
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let dirty = update_text(Arc::new(dataset), Some("newtoken")).await;
    let version = dirty.version().version;
    let persisted_before = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    let indices = persisted_before.load_indices().await.unwrap();
    let values = dirty.scan().try_into_batch().await.unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "repair_process_termination_preserves_published_snapshot",
            "--nocapture",
        ])
        .env(CHILD_URI, &uri)
        .env(CHILD_READY, &ready)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .unwrap();
    let startup = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while !ready.exists() {
            if let Some(status) = child.try_wait().unwrap() {
                panic!("repair worker exited before crash window: {status}");
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await;
    child.kill().unwrap();
    let status = child.wait().unwrap();
    assert!(
        startup.is_ok(),
        "worker never reached the unpublished-build crash window"
    );
    assert!(!status.success());
    let mut reopened = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    assert_eq!(reopened.version().version, version);
    assert_eq!(
        reopened.load_indices().await.unwrap().as_ref(),
        indices.as_ref()
    );
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), values);
    assert_eq!(hits(&reopened, "oldtoken", true).await, 19);
    assert_eq!(hits(&reopened, "newtoken", false).await, 1);
    assert_eq!(hits(&reopened, "newtoken", true).await, 0);
    reopened
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(hits(&reopened, "newtoken", true).await, 1);
}
