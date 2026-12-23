// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::provenance::STAGED_COVERAGE_FILE;
use crate::utils::test::copy_test_data_to_tmp;
use lance_index::scalar::inverted::METADATA_FILE;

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

#[tokio::test]
async fn test_fts_rejects_staging_only_segment() {
    let mut dataset = write_staged_publication_fixture("memory://").await;
    let mut segment = stage_fts_fragment(&mut dataset, 0).await;
    let directory = dataset.indices_dir().join(segment.uuid.to_string());
    let store = &dataset.table_state.storage;
    // Recreate the v15 worker layout without a build receipt or root metadata.
    store
        .delete(&directory.clone().join(STAGED_COVERAGE_FILE))
        .await
        .unwrap();
    let staging = directory.clone().join("staging");
    for file in segment.files.as_mut().unwrap() {
        let src = directory.clone().join(file.path.as_str());
        if file.path == METADATA_FILE {
            file.path = format!("part_0_{METADATA_FILE}");
        }
        store
            .rename(&src, &staging.clone().join(file.path.as_str()))
            .await
            .unwrap();
        file.path = format!("staging/{}", file.path);
    }

    let version = dataset.version_id();
    let merge = dataset
        .merge_existing_index_segments(vec![segment.clone()])
        .await
        .unwrap_err();
    let commit = dataset
        .commit_existing_index_segments("text_idx", "text", vec![segment])
        .await
        .unwrap_err();
    for error in [merge, commit] {
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("no root metadata.lance"),
            "{error}"
        );
    }
    assert_eq!(dataset.version_id(), version);
}

#[tokio::test]
async fn test_fts_accepts_legacy_segment_root() {
    let dir = copy_test_data_to_tmp("0.27.0/legacy_fts_index").unwrap();
    let dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let directory = dataset.indices_dir().join(uuid.to_string());
    let files = list_index_files_with_sizes(&dataset.table_state.storage, &directory)
        .await
        .unwrap();
    assert!(!files.iter().any(|file| file.path == METADATA_FILE));
    crate::index::scalar::inverted::validate_segment_root(uuid, &files).unwrap();
}

#[tokio::test]
async fn test_fts_rejects_missing_posting_at_build_version() {
    let mut dataset = write_staged_publication_fixture("memory://").await;
    let segment = stage_fts_fragment(&mut dataset, 0).await;
    let version = dataset.version_id();
    let posting = segment
        .files
        .as_ref()
        .unwrap()
        .iter()
        .find(|file| {
            file.path
                .ends_with(lance_index::scalar::inverted::INVERT_LIST_FILE)
        })
        .unwrap();
    let directory = dataset.indices_dir().join(segment.uuid.to_string());
    dataset
        .table_state
        .storage
        .delete(&directory.join(posting.path.as_str()))
        .await
        .unwrap();

    let error = dataset
        .commit_existing_index_segments("text_idx", "text", vec![segment])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("changed since the recorded build"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);
}

#[rstest]
#[case::build_version(false, false)]
#[case::newer_version(true, false)]
#[case::after_build_cleanup(true, true)]
#[tokio::test]
async fn test_proven_fts_rejects_same_size_file_replacement(
    #[case] advance_version: bool,
    #[case] clean_build: bool,
) {
    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let segment = stage_fts_fragment(&mut build, 0).await;
    let directory = build.indices_dir().join(segment.uuid.to_string());
    let path = directory.join(lance_index::scalar::inverted::METADATA_FILE);
    let store = &build.table_state.storage;
    let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
    bytes[0] ^= 1;
    store.put(&path, &bytes).await.unwrap();

    if advance_version {
        build
            .update_config([("test_proven_fts", "retained")])
            .await
            .unwrap();
    }
    if clean_build {
        let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
            .versions(vec![segment.dataset_version])
            .unwrap()
            .build();
        build.cleanup_with_policy(policy).await.unwrap();
        build = Dataset::open(dir.as_str()).await.unwrap();
    }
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

#[tokio::test]
async fn test_fts_without_file_identity_cannot_restore_v0_staged_coverage() {
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::index::loading::DatasetIndexInternalExt;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};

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
    let mut policy = ProxyBackendPolicy::new();
    policy.set_obj_meta_policy(
        "unversioned FTS metadata",
        Arc::new(|_, mut meta| {
            if meta.location.filename() == Some(lance_index::scalar::inverted::METADATA_FILE) {
                meta.e_tag = None;
                meta.version = None;
            }
            Ok(meta)
        }),
    );
    let store = Arc::make_mut(&mut table.table_state.storage);
    let policy = Arc::new(std::sync::Mutex::new(policy));
    store.apply_wrapper(&lance_io::utils::testing::TestBackendWrapper::new(
        |inner| Arc::new(ProxyBackend::new(inner, policy.clone())),
    ));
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
        .storage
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
        .storage
        .read_one_all(&receipt)
        .await
        .unwrap();
    assert_eq!(before, after, "publication must preserve the build receipt");
    assert!(
        table
            .table_state
            .storage
            .exists(&directory.join(lance_index::scalar::inverted::METADATA_FILE))
            .await
            .unwrap()
    );
    let indices = load_all_indices_by_name(&table, "text_idx").await.unwrap();
    assert_eq!(indices[0].uuid, uuid);
    assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
}

#[rstest]
#[case::intervening_version(false, false)]
#[case::build_version(true, false)]
#[case::old_receipt(true, true)]
#[tokio::test]
async fn test_publish_staged_btree_from_latest_after_config_cleanup(
    #[case] clean_build: bool,
    #[case] old_receipt: bool,
) {
    let dir = TempStrDir::default();
    let mut build = write_staged_publication_fixture(dir.as_str()).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    let mut segment = CreateIndexBuilder::new(&mut build, &["id"], IndexType::BTree, &params)
        .name("id_idx".to_owned())
        .execute_uncommitted()
        .await
        .unwrap();
    let segment_uuid = segment.uuid;
    let mut expected = build.fragment_bitmap().as_ref().clone();
    if old_receipt {
        let path = build
            .indices_dir()
            .join(segment_uuid.to_string())
            .join(STAGED_COVERAGE_FILE);
        let store = &build.table_state.storage;
        let mut record: serde_json::Value =
            serde_json::from_slice(&store.read_one_all(&path).await.unwrap()).unwrap();
        record.as_object_mut().unwrap().remove("inputs").unwrap();
        store
            .put(&path, &serde_json::to_vec(&record).unwrap())
            .await
            .unwrap();
        expected.clear();
    }
    let mut latest = clean_intervening_config_version(dir.as_str(), build.version_id()).await;
    if clean_build {
        let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
            .versions(vec![build.version_id()])
            .unwrap()
            .build();
        latest.cleanup_with_policy(policy).await.unwrap();
        latest = Dataset::open(dir.as_str()).await.unwrap();
        // Workers need not send a file listing to the coordinator.
        segment.files = None;
    }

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
async fn test_publish_fts_from_build_handle_after_config_cleanup() {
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
                .any(|file| file.path == lance_index::scalar::inverted::METADATA_FILE)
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
        assert!(files.iter().all(|file| file.path != STAGED_COVERAGE_FILE));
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
