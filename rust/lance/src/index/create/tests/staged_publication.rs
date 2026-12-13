// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::provenance::STAGED_COVERAGE_FILE;

async fn write_staged_publication_fixture(uri: &str) -> Dataset {
    let batch = create_text_batch(0, 20);
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn clean_intervening_config_version(uri: &str, build_version: u64) -> Dataset {
    use crate::dataset::cleanup::CleanupPolicyBuilder;

    let mut latest = Dataset::open(uri).await.unwrap();
    latest
        .update_config([("test_staged_publication", "first")])
        .await
        .unwrap();
    let intervening = latest.version_id();
    latest
        .update_config([("test_staged_publication", "second")])
        .await
        .unwrap();
    latest
        .cleanup(
            CleanupPolicyBuilder::default()
                .versions(vec![intervening])
                .unwrap()
                .build(),
        )
        .execute()
        .await
        .unwrap();
    let latest = Dataset::open(uri).await.unwrap();
    assert!(latest.checkout_version(build_version).await.is_ok());
    assert!(latest.checkout_version(intervening).await.is_err());
    latest
}

async fn stage_fts_fragment(dataset: &mut Dataset, fragment: u32) -> IndexMetadata {
    let params = InvertedIndexParams::default();
    CreateIndexBuilder::new(dataset, &["text"], IndexType::Inverted, &params)
        .name("text_idx".to_owned())
        .fragments(vec![fragment])
        .execute_uncommitted()
        .await
        .unwrap()
}

#[derive(Debug, Default)]
struct PauseFtsFinalization {
    before_copy: tokio::sync::Notify,
    copy_allowed: tokio::sync::Notify,
    root_written: tokio::sync::Notify,
    receipt_allowed: tokio::sync::Notify,
}

#[lance_derive::async_trait]
impl IndexBuildProgress for PauseFtsFinalization {
    async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
        if stage == "remap_partition_files" {
            self.before_copy.notify_one();
            self.copy_allowed.notified().await;
        }
        Ok(())
    }

    async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
        Ok(())
    }

    async fn stage_complete(&self, stage: &str) -> Result<()> {
        if stage == "write_merged_metadata" {
            self.root_written.notify_one();
            self.receipt_allowed.notified().await;
        }
        Ok(())
    }
}

#[tokio::test]
async fn test_proven_fts_serializes_finalize_publish_and_rebuild() {
    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let mut changed = build.clone();
    changed.delete("id = 3").await.unwrap();
    build.restore().await.unwrap();
    let segment = stage_fts_fragment(&mut build, 0).await;
    let uuid = segment.uuid;
    let progress = Arc::new(PauseFtsFinalization::default());
    let finalize = tokio::spawn({
        let dataset = build.clone();
        let progress = progress.clone();
        async move {
            dataset
                .merge_index_metadata(&uuid, IndexType::Inverted, None, progress)
                .await
        }
    });
    let timeout = std::time::Duration::from_secs(30);
    tokio::time::timeout(timeout, progress.before_copy.notified())
        .await
        .unwrap();

    let params = InvertedIndexParams::default();
    for committed in [false, true] {
        let mut builder =
            CreateIndexBuilder::new(&mut changed, &["text"], IndexType::Inverted, &params)
                .name("other_idx".to_owned())
                .fragments(vec![0])
                .index_uuid(uuid);
        let error = if committed {
            builder.execute().await.unwrap_err()
        } else {
            builder.execute_uncommitted().await.unwrap_err()
        };
        assert!(
            error
                .to_string()
                .contains("already belongs to a staged build"),
            "{error}"
        );
    }
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let error = CreateIndexBuilder::new(&mut changed, &["id"], IndexType::BTree, &params)
        .index_uuid(uuid)
        .execute_uncommitted()
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("already belongs to a staged build"),
        "{error}"
    );

    let faults = Arc::new(FailingProxyStore::new());
    faults.fail_when(
        "get_opts",
        STAGED_COVERAGE_FILE,
        "injected receipt HEAD error",
    );
    let mut fallible = changed.with_object_store_wrappers([faults as Arc<dyn WrappingObjectStore>]);
    let error = CreateIndexBuilder::new(&mut fallible, &["id"], IndexType::BTree, &params)
        .index_uuid(uuid)
        .execute_uncommitted()
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("injected receipt HEAD error"),
        "{error}"
    );

    progress.copy_allowed.notify_one();
    tokio::time::timeout(timeout, progress.root_written.notified())
        .await
        .unwrap();
    let error = build
        .commit_existing_index_segments("text_idx", "text", vec![segment.clone()])
        .await
        .unwrap_err();
    assert!(error.to_string().contains("already in progress"), "{error}");
    progress.receipt_allowed.notify_one();
    finalize.await.unwrap().unwrap();

    build
        .commit_existing_index_segments("text_idx", "text", vec![segment.clone()])
        .await
        .unwrap();
    let indices = load_all_indices_by_name(&build, "text_idx").await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].uuid, uuid);
    assert_eq!(indices[0].fragment_bitmap, segment.fragment_bitmap);
    assert!(fts_document_ids(&build).await.contains(&3));
}

#[tokio::test]
async fn staged_fts_copy_rejects_concurrent_source_finalization() {
    let mut dataset = write_staged_publication_fixture("memory://").await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    let input = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_idx".to_owned())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let uuid = input.uuid;
    let progress = Arc::new(PauseFtsFinalization::default());
    progress.copy_allowed.notify_one();
    let copy = dataset.merge_staged_fts_segments(vec![input.clone()], progress.clone());
    tokio::pin!(copy);
    tokio::select! {
        result = &mut copy => panic!("copy finished before writing its root: {result:?}"),
        () = progress.root_written.notified() => {},
    }

    // A coordinator finishes the shared source while the private copy is paused.
    let mut publisher = dataset.clone();
    publisher
        .commit_existing_index_segments("text_idx", "text", vec![input])
        .await
        .unwrap();
    progress.receipt_allowed.notify_one();
    let error = copy.await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("changed since the recorded build"),
        "{error}"
    );
    assert_eq!(
        dataset
            .table_state
            .object_store
            .read_dir(dataset.indices_dir())
            .await
            .unwrap(),
        [uuid.to_string()]
    );
    assert!(fts_document_ids(&publisher).await.contains(&3));
}

#[rstest]
#[case::staging(false)]
#[case::finalized(true)]
#[tokio::test]
async fn test_proven_fts_rejects_same_size_file_replacement(#[case] finalized: bool) {
    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let segment = stage_fts_fragment(&mut build, 0).await;
    let path = if finalized {
        build
            .merge_index_metadata(
                &segment.uuid,
                IndexType::Inverted,
                None,
                lance_index::progress::noop_progress(),
            )
            .await
            .unwrap();
        lance_index::scalar::inverted::METADATA_FILE
    } else {
        &segment.files.as_ref().unwrap()[0].path
    };
    let directory = build.indices_dir().join(segment.uuid.to_string());
    let path = object_store::path::Path::parse(format!("{directory}/{path}")).unwrap();
    let store = &build.table_state.object_store;
    let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
    bytes[0] ^= 1;
    store.put(&path, &bytes).await.unwrap();

    // Keep every version, so contiguous history cannot mask a known file change.
    build
        .update_config([("test_proven_fts", "retained")])
        .await
        .unwrap();
    let error = build
        .commit_existing_index_segments("text_idx", "text", vec![segment])
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("changed since the recorded build"),
        "{error}"
    );
}

#[rstest]
#[case::root_written(false)]
#[case::cleanup_interrupted(true)]
#[tokio::test]
async fn test_proven_fts_finalize_retry(#[case] cleanup_interrupted: bool) {
    use lance_index::progress::noop_progress;
    use lance_index::scalar::inverted::builder::is_staged_path;

    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let segment = stage_fts_fragment(&mut build, 0).await;
    let directory = build.indices_dir().join(segment.uuid.to_string());
    let receipt = directory.clone().join(STAGED_COVERAGE_FILE);
    let expected_staged = build
        .table_state
        .object_store
        .read_one_all(&receipt)
        .await
        .unwrap();
    let faults = Arc::new(FailingProxyStore::new());
    let finalizer = build
        .clone()
        .with_object_store_wrappers([faults.clone() as Arc<dyn WrappingObjectStore>]);
    if cleanup_interrupted {
        faults.fail_when("delete", "/staging/", "injected staging cleanup failure");
        finalizer
            .merge_index_metadata(&segment.uuid, IndexType::Inverted, None, noop_progress())
            .await
            .unwrap();
    } else {
        let error = finalizer
            .merge_index_metadata(
                &segment.uuid,
                IndexType::Inverted,
                None,
                Arc::new(FailAfterStage {
                    stage: "write_merged_metadata",
                    skip: 0,
                    completed: AtomicUsize::new(0),
                }),
            )
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
    }
    let list = list_index_files_with_sizes(&build.table_state.object_store, &directory)
        .await
        .unwrap();
    assert!(list.iter().any(|file| is_staged_path(&file.path)));
    assert!(
        list.iter()
            .any(|file| file.path == lance_index::scalar::inverted::METADATA_FILE)
    );
    let current_receipt = build
        .table_state
        .object_store
        .read_one_all(&receipt)
        .await
        .unwrap();
    assert_eq!(current_receipt != expected_staged, cleanup_interrupted);
    if cleanup_interrupted {
        faults.clear_fail_when("delete", "/staging/");
        clean_intervening_config_version(dir.as_str(), build.version_id()).await;
    } else {
        let mut latest = build.clone();
        latest
            .update_config([("test_proven_fts", "retry")])
            .await
            .unwrap();
    }
    build
        .commit_existing_index_segments("text_idx", "text", vec![segment.clone()])
        .await
        .unwrap();
    let list = list_index_files_with_sizes(&build.table_state.object_store, &directory)
        .await
        .unwrap();
    assert_eq!(
        list.iter().any(|file| is_staged_path(&file.path)),
        !cleanup_interrupted
    );
    let indices = load_all_indices_by_name(&build, "text_idx").await.unwrap();
    assert_eq!(indices[0].fragment_bitmap, segment.fragment_bitmap);
    assert!(fts_document_ids(&build).await.contains(&3));
}

#[derive(Debug)]
struct OverrideStagedIdentity {
    etag: Option<&'static str>,
}

impl WrappingObjectStore for OverrideStagedIdentity {
    fn wrap(
        &self,
        _prefix: &str,
        target: Arc<dyn object_store::ObjectStore>,
    ) -> Arc<dyn object_store::ObjectStore> {
        use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};

        let mut policy = ProxyObjectStorePolicy::new();
        let etag = self.etag;
        policy.set_obj_meta_policy(
            "staged file identity",
            Arc::new(move |_, mut meta| {
                if meta.location.as_ref().contains("/staging/") {
                    meta.e_tag = etag.map(str::to_owned);
                    meta.version = None;
                }
                Ok(meta)
            }),
        );
        Arc::new(ProxyObjectStore::new(
            target,
            Arc::new(std::sync::Mutex::new(policy)),
        ))
    }

    fn wrap_paginated(
        &self,
        _prefix: &str,
        _target: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

#[tokio::test]
async fn staged_fts_copy_checks_source_etags_before_writing() {
    let mut dataset = write_staged_publication_fixture("memory://").await;
    let input = stage_fts_fragment(&mut dataset, 0).await;
    let uuid = input.uuid;
    // The store reports a new generation for the same paths and sizes.
    let reader = dataset.with_object_store_wrappers([Arc::new(OverrideStagedIdentity {
        etag: Some("another-generation"),
    }) as Arc<dyn WrappingObjectStore>]);
    lance_testing::define_stage_event_progress!(RecordingProgress, IndexBuildProgress, Result<()>);
    let progress = Arc::new(RecordingProgress::default());
    let error = reader
        .merge_staged_fts_segments(vec![input], progress.clone())
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("changed since the recorded build"),
        "{error}"
    );
    assert!(progress.recorded_events().is_empty());
    assert_eq!(
        reader
            .table_state
            .object_store
            .read_dir(reader.indices_dir())
            .await
            .unwrap(),
        [uuid.to_string()]
    );
}

#[rstest]
#[case::identity_unavailable(false)]
#[case::claim_unsupported(true)]
#[tokio::test]
async fn test_proven_fts_keeps_legacy_publication_without_transfer(
    #[case] unsupported_claim: bool,
) {
    use crate::dataset::index::LanceIndexStoreExt;
    use lance_index::progress::noop_progress;
    use lance_index::scalar::inverted::builder::{FinalizeOptions, merge_index_files_with_options};
    use lance_index::scalar::lance_format::LanceIndexStore;

    let mut build = write_staged_publication_fixture("memory://").await;
    if !unsupported_claim {
        build = build.with_object_store_wrappers([
            Arc::new(OverrideStagedIdentity { etag: None }) as Arc<dyn WrappingObjectStore>
        ]);
    }
    let segment = stage_fts_fragment(&mut build, 0).await;
    let directory = build.indices_dir().join(segment.uuid.to_string());
    let receipt = directory.clone().join(STAGED_COVERAGE_FILE);
    let expected = build
        .table_state
        .object_store
        .read_one_all(&receipt)
        .await
        .unwrap();
    if unsupported_claim {
        // Exercise COS's real conditional-create refusal with memory-backed files.
        let object_store = ObjectStore::new(
            build.table_state.object_store.inner.clone(),
            "cos://receipt-test".parse().unwrap(),
            None,
            None,
            false,
            true,
            4,
            0,
            None,
        );
        let index_store = LanceIndexStore::from_dataset_for_new(&build, &segment.uuid).unwrap();
        merge_index_files_with_options(
            &object_store,
            &directory,
            Arc::new(index_store),
            FinalizeOptions::default(),
            noop_progress(),
        )
        .await
        .unwrap();
    } else {
        build
            .merge_index_metadata(&segment.uuid, IndexType::Inverted, None, noop_progress())
            .await
            .unwrap();
    }
    let actual = build
        .table_state
        .object_store
        .read_one_all(&receipt)
        .await
        .unwrap();
    assert_eq!(expected, actual);
    let files = list_index_files_with_sizes(&build.table_state.object_store, &directory)
        .await
        .unwrap();
    assert_eq!(
        files
            .iter()
            .any(|file| { lance_index::scalar::inverted::builder::is_staged_path(&file.path) }),
        !unsupported_claim
    );
    build
        .commit_existing_index_segments("text_idx", "text", vec![segment])
        .await
        .unwrap();
    assert!(fts_document_ids(&build).await.contains(&3));
}

#[tokio::test]
async fn test_unrebound_fts_receipt_cannot_restore_v0_staged_coverage() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::index::loading::DatasetIndexInternalExt;
    use lance_index::metrics::NoOpMetricsCollector;

    let mut table = write_staged_publication_fixture("memory://").await;
    let btree = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    table
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("sibling".into()),
            &btree,
            false,
        )
        .await
        .unwrap();
    let mut table =
        table.with_object_store_wrappers([
            Arc::new(OverrideStagedIdentity { etag: None }) as Arc<dyn WrappingObjectStore>
        ]);
    let params = InvertedIndexParams::default();
    let staged = CreateIndexBuilder::new(&mut table, &["text"], IndexType::Inverted, &params)
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    let uuid = staged.uuid;
    let directory = table.indices_dir().join(uuid.to_string());
    let receipt = directory.clone().join(STAGED_COVERAGE_FILE);
    let before = table
        .table_state
        .object_store
        .read_one_all(&receipt)
        .await
        .unwrap();
    compact_files(
        &mut table,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let mut projected = staged.fragment_bitmap.clone().unwrap();
    let reuse = table
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    reuse.remap_fragment_bitmap(&mut projected).unwrap();
    assert_eq!(&projected, table.fragment_bitmap().as_ref());

    table
        .commit_existing_index_segments("text_idx", "text", vec![staged])
        .await
        .unwrap();
    let after = table
        .table_state
        .object_store
        .read_one_all(&receipt)
        .await
        .unwrap();
    assert_eq!(
        before, after,
        "the staging receipt could not be transferred"
    );
    assert!(
        table
            .table_state
            .object_store
            .exists(&directory.join(lance_index::scalar::inverted::METADATA_FILE))
            .await
            .unwrap()
    );
    let indices = load_all_indices_by_name(&table, "text_idx").await.unwrap();
    assert_eq!(indices[0].uuid, uuid);
    assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
}

#[tokio::test]
async fn test_publish_staged_btree_from_latest_after_config_cleanup() {
    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let segment = CreateIndexBuilder::new(&mut build, &["id"], IndexType::BTree, &params)
        .name("id_idx".to_owned())
        .execute_uncommitted()
        .await
        .unwrap();
    let segment_uuid = segment.uuid;
    let expected = build.fragment_bitmap().as_ref().clone();
    let mut latest = clean_intervening_config_version(dir.as_str(), build.version_id()).await;

    latest
        .commit_existing_index_segments("id_idx", "id", vec![segment])
        .await
        .unwrap();
    let indices = load_all_indices_by_name(&latest, "id_idx").await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].uuid, segment_uuid);
    assert_eq!(indices[0].fragment_bitmap.as_ref(), Some(&expected));
    assert!(
        indices[0]
            .files
            .as_ref()
            .unwrap()
            .iter()
            .all(|file| file.path != STAGED_COVERAGE_FILE)
    );
    assert_eq!(latest.count_rows(Some("id = 3".into())).await.unwrap(), 1);
}

#[tokio::test]
async fn test_publish_finalized_fts_from_build_handle_after_config_cleanup() {
    use lance_index::scalar::inverted::builder::is_staged_path;

    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let mut segments = Vec::new();
    for fragment in build.get_fragments() {
        let segment = stage_fts_fragment(&mut build, fragment.id() as u32).await;
        assert!(
            segment
                .files
                .as_ref()
                .unwrap()
                .iter()
                .any(|file| is_staged_path(&file.path))
        );
        segments.push(segment);
    }
    let build_version = build.version_id();
    let expected_segments = segments
        .iter()
        .map(|segment| (segment.uuid, segment.fragment_bitmap.clone().unwrap()))
        .collect::<HashMap<_, _>>();
    let latest = clean_intervening_config_version(dir.as_str(), build_version).await;
    assert!(latest.version_id() > build_version);
    assert_eq!(build.version_id(), build_version);

    build
        .commit_existing_index_segments("text_idx", "text", segments)
        .await
        .unwrap();
    let indices = load_all_indices_by_name(&build, "text_idx").await.unwrap();
    assert_eq!(indices.len(), expected_segments.len());
    for index in indices {
        assert_eq!(
            index.fragment_bitmap.as_ref(),
            Some(&expected_segments[&index.uuid])
        );
        let files = index.files.unwrap();
        assert!(
            files
                .iter()
                .any(|file| file.path == lance_index::scalar::inverted::METADATA_FILE)
        );
        assert!(files.iter().all(|file| {
            !is_staged_path(&file.path)
                && file.path != STAGED_COVERAGE_FILE
                && file.path != "_fts_finalize_claim"
        }));
    }
    assert_eq!(
        fts_document_ids(&build).await,
        (0..20).filter(|id| id % 3 != 2).collect::<Vec<_>>()
    );
}

async fn fts_document_ids(dataset: &Dataset) -> Vec<i32> {
    let results = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("document".to_owned()))
        .unwrap()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = results["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    ids
}
