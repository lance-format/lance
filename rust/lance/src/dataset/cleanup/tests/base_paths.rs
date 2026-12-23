// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for base paths.

use super::*;

/// Writes a parent at `uri` and forks a branch from a version that, once
/// this returns, alone names the parent's data file, deletion file, index
/// and managed blob.
async fn fork_branch_holding_parent_objects(uri: &str) -> Dataset {
    let batch = managed_blob_batch();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    parent.delete("id = 0").await.unwrap();
    parent
        .create_index(
            &["id"],
            IndexType::Scalar,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let fork_version = parent.version_id();
    parent
        .create_branch("branch", fork_version, None)
        .await
        .unwrap();
    parent.delete("id >= 0").await.unwrap();
    parent.drop_index("id_idx").await.unwrap();
    parent
}

async fn clean_every_old_version(uri: &str) {
    let dataset = Dataset::open(uri).await.unwrap();
    clean_every_old_version_in(&dataset).await;
}

async fn clean_every_old_version_in(dataset: &Dataset) {
    cleanup_old_versions(
        dataset,
        CleanupPolicy {
            before_version: Some(dataset.version_id()),
            // The mocked clock puts every commit before the real file
            // times, so only an unfiltered listing reaches the parent's files.
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
}

async fn assert_cleanup_keeps_branch_parent_objects(recorded: &str, cleaned: &str) {
    fork_branch_holding_parent_objects(recorded).await;
    let cleaner = DatasetBuilder::from_uri(cleaned)
        .with_base_store_params(recorded, Default::default())
        .load()
        .await
        .unwrap();
    clean_every_old_version_in(&cleaner).await;

    let branch = Arc::new(
        Dataset::open(recorded)
            .await
            .unwrap()
            .checkout_branch("branch")
            .await
            .unwrap(),
    );
    let mut lookup = branch.scan();
    lookup.filter("id = 1").unwrap();
    assert_eq!(lookup.try_into_batch().await.unwrap().num_rows(), 1);
    let values = branch.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"second"
    );
}

#[test]
fn local_file_uri_keeps_windows_drive_letters_out_of_authority() {
    assert_eq!(
        local_file_uri("file-object-store", r"C:\Users\runner\dataset"),
        "file-object-store:///C:/Users/runner/dataset"
    );
}

#[rstest]
#[case::recorded_spelling(str::to_string)]
#[case::file_url(|path: &str| local_file_uri("file", path))]
#[case::trailing_slash(|path: &str| format!("{path}/"))]
#[case::dot_segments(|path: &str| format!("{path}/./sub/.."))]
#[case::percent_encoded(|path: &str| local_file_uri("file", &path.replace('.', "%2E")))]
#[case::scheme_alias(|path: &str| local_file_uri("file-object-store", path))]
#[tokio::test]
async fn cleanup_keeps_parent_objects_of_branch_recorded_under_another_uri_spelling(
    #[case] respell: fn(&str) -> String,
) {
    let uri = TempStrDir::default();
    let respelled = respell(uri.as_str());
    let registry = Arc::new(ObjectStoreRegistry::default());
    assert_eq!(
        ObjectStore::extract_path_from_uri(registry.clone(), &respelled).unwrap(),
        ObjectStore::extract_path_from_uri(registry, uri.as_str()).unwrap()
    );
    assert_cleanup_keeps_branch_parent_objects(uri.as_str(), &respelled).await;
}

// Ordinary reads and cleanup resolve the caller's authorized path. A
// symlink spelling requires the caller to resolve it explicitly.
#[cfg(unix)]
#[rstest]
#[case::branch_recorded_through_symlink("link", "dataset")]
#[case::cleaned_through_symlink("dataset", "link")]
#[cfg_attr(
    target_os = "macos",
    case::branch_recorded_through_firmlink("firmlink", "dataset")
)]
#[cfg_attr(
    target_os = "macos",
    case::cleaned_through_firmlink("dataset", "firmlink")
)]
#[tokio::test]
async fn cleanup_keeps_parent_objects_of_branch_across_a_link(
    #[case] recorded: &str,
    #[case] cleaned: &str,
) {
    let temp = TempStrDir::default();
    let root = std::fs::canonicalize(temp.as_str()).unwrap();
    let root = root.to_str().unwrap();
    let spelling = |name: &str| match name {
        // The same directory on the data volume, which realpath does not merge.
        "firmlink" => format!("/System/Volumes/Data{root}/dataset"),
        name => format!("{root}/{name}"),
    };
    std::fs::create_dir(spelling("dataset")).unwrap();
    std::os::unix::fs::symlink(spelling("dataset"), spelling("link")).unwrap();
    assert_cleanup_keeps_branch_parent_objects(&spelling(recorded), &spelling(cleaned)).await;
}

async fn data_objects(dataset: &Dataset) -> Vec<Path> {
    let dirs = ["data", "_deletions", "_indices", "_blobs"]
        .map(|dir| dataset.table_state.base.clone().join(dir));
    dataset
        .table_state
        .object_store
        .read_dir_all(&dataset.table_state.base, None)
        .map_ok(|meta| meta.location)
        .try_filter(|path| future::ready(dirs.iter().any(|dir| path.prefix_matches(dir))))
        .try_collect()
        .await
        .unwrap()
}

#[tokio::test]
async fn parent_cleanup_reclaims_objects_only_a_deleted_branch_held() {
    let uri = TempStrDir::default();
    let mut parent = fork_branch_holding_parent_objects(uri.as_str()).await;
    clean_every_old_version(uri.as_str()).await;
    assert!(!data_objects(&parent).await.is_empty());

    parent.delete_branch("branch").await.unwrap();
    clean_every_old_version(uri.as_str()).await;
    let left = data_objects(&parent).await;
    assert!(left.is_empty(), "{left:?}");
}

#[rstest]
#[case::direct_base(false, false)]
#[case::dataset_root(true, false)]
#[cfg_attr(unix, case::local_alias(false, true))]
#[tokio::test]
async fn cleanup_keeps_live_data_in_nested_base(
    #[case] is_dataset_root: bool,
    #[case] local_alias: bool,
) {
    let temp = TempStrDir::default();
    let uri = format!("{}/table.lance", temp.as_str());
    let nested = format!("{uri}/data/archive");
    let data_dir = if is_dataset_root {
        format!("{nested}/data")
    } else {
        nested.clone()
    };
    let base_uri = if local_alias {
        let alias = format!("{}/archive-link", temp.as_str());
        std::fs::create_dir_all(&nested).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&nested, &alias).unwrap();
        alias
    } else {
        nested.clone()
    };
    let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri.as_str(),
        Some(
            WriteParams::default()
                .with_initial_bases(vec![BasePath::new(7, base_uri, None, is_dataset_root)])
                .with_target_bases(vec![7]),
        ),
    )
    .await
    .unwrap();

    let file = &dataset.fragments()[0].files[0];
    assert_eq!(file.base_id, Some(7));
    let live_path = format!("{data_dir}/{}", file.path);
    let orphan_path = format!("{data_dir}/orphan.lance");
    assert!(std::path::Path::new(&live_path).is_file());
    std::fs::write(&orphan_path, b"unreferenced").unwrap();

    let stats = cleanup_old_versions(&dataset, expire_below(dataset.version_id(), true))
        .await
        .unwrap();
    assert_eq!(stats.data_files_removed, 1);
    assert!(!std::path::Path::new(&orphan_path).exists());
    assert!(std::path::Path::new(&live_path).is_file());
    let reopened = Dataset::open(uri.as_str()).await.unwrap();
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), batch);

    dataset
        .create_branch("archive", dataset.version_id(), None)
        .await
        .unwrap();
    let overwritten = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    clean_every_old_version_in(&overwritten).await;
    assert!(std::path::Path::new(&live_path).is_file());

    let branch = Dataset::open(uri.as_str())
        .await
        .unwrap()
        .checkout_branch("archive")
        .await
        .unwrap();
    assert_eq!(branch.scan().try_into_batch().await.unwrap(), batch);
}

#[cfg(unix)]
#[rstest]
#[case::base_registered_through_link(true, false)]
#[case::base_registered_through_real_path(false, false)]
#[case::link_outside_data(false, true)]
#[tokio::test]
async fn cleanup_keeps_compaction_output_listed_through_local_aliases(
    #[case] use_link: bool,
    #[case] outside_data: bool,
) {
    let temp = TempStrDir::default();
    let uri = format!("{}/table.lance", temp.as_str());
    let real = if outside_data {
        format!("{}/archive", temp.as_str())
    } else {
        format!("{uri}/data/archive")
    };
    let link = format!("{uri}/data/archive-link");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::create_dir_all(format!("{uri}/data")).unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();

    let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3, 4])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri.as_str(),
        Some(WriteParams {
            max_rows_per_file: 2,
            initial_bases: Some(vec![BasePath::new(
                7,
                if use_link { link } else { real.clone() },
                None,
                false,
            )]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let group = CompactionGroup {
        fragments: dataset.fragments().to_vec(),
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let plan = DefaultCompactionPlanner::new(CompactionOptions {
        target_rows_per_fragment: 4,
        ..Default::default()
    })
    .unwrap()
    .plan_groups_with_output_bases(&dataset, vec![(group, Some(7))])
    .await
    .unwrap()
    .plan;
    execute_compaction_plan_with_output_bases(&mut dataset, plan, None)
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    let file = &dataset.fragments()[0].files[0];
    assert_eq!(file.base_id, Some(7));
    let live = std::path::Path::new(&real).join(&file.path);
    let orphan = format!("{uri}/data/orphan.lance");
    assert!(live.is_file());
    std::fs::write(&orphan, b"unreferenced").unwrap();

    let stats = cleanup_old_versions(&dataset, expire_below(dataset.version_id(), true))
        .await
        .unwrap();
    assert_eq!(stats.data_files_removed, 3);
    assert!(!std::path::Path::new(&orphan).exists());
    assert!(live.is_file());
    let reopened = Dataset::open(uri.as_str()).await.unwrap();
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), batch);
}

pub(super) fn managed_descriptor_batch(base_id: Option<u32>) -> RecordBatch {
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::Managed {
            base_id,
            uri: "_blobs/receipt.blob".to_string(),
            offset: 0,
            size: 7,
        })
        .unwrap();
    let (field, column) = values.finish().unwrap().into_parts();
    RecordBatch::try_new(Arc::new(managed_blob_schema(vec![field])), vec![column]).unwrap()
}

#[rstest]
#[case::generated(managed_blob_batch(), true)]
#[case::implicit(managed_descriptor_batch(None), true)]
#[case::explicit(managed_descriptor_batch(Some(7)), false)]
#[tokio::test]
async fn managed_write_rejects_nested_base(#[case] batch: RecordBatch, #[case] target: bool) {
    let root = TempStrDir::default();
    let nested = local_file_uri("file-object-store", &format!("{}/_blobs", root.as_str()));
    let error = InsertBuilder::new(root.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![BasePath::new(7, nested.clone(), None, false)]),
            target_bases: target.then_some(vec![7]),
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap_err();
    let message = error.to_string();
    assert_contains!(message.as_str(), "nested inside table root");
    assert_contains!(message, nested.as_str());
    assert_eq!(std::fs::read_dir(root.as_str()).unwrap().count(), 0);
}

#[tokio::test]
async fn nested_base_commit_reads_only_new_blob_files() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_descriptor_batch(None);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(
                7,
                format!("{}/archive", fixture.dataset_path),
                None,
                false,
            )]),
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let reads = Arc::new(Mutex::new(BTreeSet::new()));
    let observed = reads.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "descriptor_reads",
        Arc::new(move |op, path| {
            if op.starts_with("get") && path.extension() == Some("lance") {
                observed.lock().unwrap().insert(path.clone());
            }
            Ok(())
        }),
    );
    dataset.update_config([("version", "2")]).await.unwrap();
    assert!(reads.lock().unwrap().is_empty());
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let appended = dataset
        .data_dir()
        .join(dataset.fragments()[1].files[0].path.as_str());
    assert_eq!(*reads.lock().unwrap(), BTreeSet::from([appended]));
}

#[rstest]
#[case::append_prepared_file(true)]
#[case::add_nested_base(false)]
#[tokio::test]
async fn nested_base_commit_rejects_managed_reference(#[case] append: bool) {
    let root = TempStrDir::default();
    let sibling = TempStrDir::default();
    let nested = BasePath::new(7, format!("{}/archive", root.as_str()), None, false);
    // Prepare a descriptor under a valid binding, then publish it independently.
    let mut txn = InsertBuilder::new(root.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![BasePath::new(7, sibling.to_string(), None, false)]),
            ..Default::default()
        })
        .execute_uncommitted(vec![managed_descriptor_batch(Some(7))])
        .await
        .unwrap();
    let Operation::Overwrite {
        fragments,
        initial_bases,
        ..
    } = &mut txn.operation
    else {
        panic!("expected overwrite")
    };
    let error = if append {
        let dataset = InsertBuilder::new(root.as_str())
            .with_params(&WriteParams {
                initial_bases: Some(vec![nested]),
                ..Default::default()
            })
            .execute(vec![managed_descriptor_batch(None)])
            .await
            .unwrap();
        let append = Transaction::new(
            dataset.version_id(),
            Operation::Append {
                fragments: std::mem::take(fragments),
            },
            None,
        );
        CommitBuilder::new(Arc::new(dataset))
            .execute(append)
            .await
            .unwrap_err()
    } else {
        // Simulate a stored descriptor whose base has not yet been registered.
        *initial_bases = None;
        let dataset = CommitBuilder::new(root.as_str())
            .execute(txn)
            .await
            .unwrap();
        Arc::new(dataset)
            .add_bases(vec![nested], None)
            .await
            .unwrap_err()
    };
    assert_contains!(error.to_string(), "nested inside table root");
    assert_contains!(error.to_string(), "receipt.blob");
}

#[rstest]
#[case::implicit(None, false, false)]
#[case::explicit(Some(7), false, false)]
#[case::stripped(Some(7), true, false)]
#[cfg_attr(unix, case::symlink(Some(7), false, true))]
#[tokio::test]
async fn managed_commit_rejects_rebound_base(
    #[case] base_id: Option<u32>,
    #[case] strip: bool,
    #[case] alias: bool,
) {
    let root = TempStrDir::default();
    let sibling = TempStrDir::default();
    let mut txn = InsertBuilder::new(root.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![BasePath::new(7, sibling.to_string(), None, false)]),
            target_bases: base_id.is_none().then_some(vec![7]),
            ..Default::default()
        })
        .execute_uncommitted(vec![managed_descriptor_batch(base_id)])
        .await
        .unwrap();
    let Operation::Overwrite {
        schema,
        initial_bases: Some(bases),
        ..
    } = &mut txn.operation
    else {
        panic!("expected initial bases")
    };
    if strip {
        schema
            .metadata
            .remove(lance_table::feature_flags::MANAGED_BLOBS_META_KEY)
            .unwrap();
    }
    let nested = format!("{}/_blobs", root.as_str());
    #[cfg(unix)]
    let nested = if alias {
        std::fs::create_dir(&nested).unwrap();
        let link = format!("{}/archive", sibling.as_str());
        std::os::unix::fs::symlink(nested, &link).unwrap();
        link
    } else {
        nested
    };
    #[cfg(not(unix))]
    assert!(!alias);
    if base_id.is_none() {
        std::fs::rename(sibling.as_str(), &nested).unwrap();
    }
    bases[0].path = nested.clone();
    let error = CommitBuilder::new(root.as_str())
        .execute(txn)
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "nested inside table root");
    assert_contains!(error.to_string(), nested.as_str());
    assert!(Dataset::open(root.as_str()).await.is_err());
}

#[rstest]
#[case::ancestor(false)]
#[case::sibling(true)]
#[tokio::test]
async fn branch_managed_payload_survives_cleanup_and_deep_clone(#[case] sibling: bool) {
    let temp = TempStrDir::default();
    let root = format!("{}/table", temp.as_str());
    let batch = managed_blob_batch();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        root.as_str(),
        Some(WriteParams {
            initial_bases: sibling
                .then(|| vec![BasePath::new(7, format!("{root}-objects"), None, false)]),
            target_bases: sibling.then_some(vec![7]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut child = parent
        .create_branch("child", parent.version_id(), None)
        .await
        .unwrap();
    parent.delete("id >= 0").await.unwrap();
    clean_every_old_version_in(&parent).await;
    let target = TempStrDir::default();
    let cloned = child
        .deep_clone(target.as_str(), child.version_id(), None)
        .await
        .unwrap();
    drop(temp);
    let blobs = Arc::new(cloned)
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"first"
    );
}

#[cfg(unix)]
#[rstest]
#[case::existing("")]
#[case::missing_leaf("/pending")]
#[tokio::test]
async fn managed_write_rejects_symlink_into_table(#[case] suffix: &str) {
    let dir = TempStrDir::default();
    let root = format!("{dir}/table");
    let archive = format!("{dir}/archive");
    std::fs::create_dir_all(format!("{root}/_blobs")).unwrap();
    std::os::unix::fs::symlink(format!("{root}/_blobs"), &archive).unwrap();
    let error = InsertBuilder::new(root.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![BasePath::new(
                7,
                format!("{archive}{suffix}"),
                None,
                false,
            )]),
            target_bases: Some(vec![7]),
            ..Default::default()
        })
        .execute_uncommitted(vec![managed_blob_batch()])
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "nested inside table root");
    assert_eq!(std::fs::read_dir(archive).unwrap().count(), 0);
}

#[rstest]
#[case::external(external_descriptor_batch("receipt.blob"))]
#[case::managed_sibling(managed_descriptor_batch(Some(8)))]
#[tokio::test]
async fn nested_data_base_accepts_independent_blob_references(#[case] batch: RecordBatch) {
    let root = TempStrDir::default();
    let sibling = TempStrDir::default();
    let nested = format!("{root}/archive");
    let dataset = InsertBuilder::new(root.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![
                BasePath::new(7, nested, None, false),
                BasePath::new(8, sibling.to_string(), None, false),
            ]),
            target_bases: Some(vec![7]),
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    assert_eq!(dataset.fragments()[0].files[0].base_id, Some(7));
    assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
}

#[tokio::test]
async fn deep_clone_adopts_ordinary_sidecars_on_nested_base() {
    use lance_core::datatypes::BlobKind;
    let root = TempStrDir::default();
    let target = TempStrDir::default();
    let batch = managed_blob_batch();
    let mut fields = batch.schema().fields().to_vec();
    Arc::make_mut(&mut fields[1]).metadata_mut().insert(
        "lance-encoding:blob-dedicated-size-threshold".into(),
        "5".into(),
    );
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        fields,
        [("lance.blob.managed".into(), "false".into())].into(),
    ));
    let batch = RecordBatch::try_new(schema, batch.columns().to_vec()).unwrap();
    let mut dataset = InsertBuilder::new(root.as_str())
        .with_params(&WriteParams {
            initial_bases: Some(vec![BasePath::new(
                7,
                format!("{root}/archive"),
                None,
                false,
            )]),
            target_bases: Some(vec![7]),
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    let blobs = Arc::new(dataset.clone())
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(blobs[0].as_ref().unwrap().kind(), BlobKind::Packed);
    assert_eq!(blobs[1].as_ref().unwrap().kind(), BlobKind::Dedicated);
    dataset
        .update_schema_metadata([("lance.blob.managed", "true")])
        .await
        .unwrap();
    let cloned = dataset
        .deep_clone(target.as_str(), dataset.version_id(), None)
        .await
        .unwrap();
    drop(root);
    let blobs = Arc::new(cloned)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    for (blob, bytes) in blobs.into_iter().zip([b"first".as_slice(), b"second"]) {
        let blob = blob.unwrap();
        assert_eq!(blob.kind(), BlobKind::Managed);
        assert_eq!(blob.read().await.unwrap().as_ref(), bytes);
    }
}

fn external_descriptor_batch(uri: &str) -> RecordBatch {
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::External {
            base_id: 7,
            uri: uri.to_string(),
            offset: 0,
            size: 7,
        })
        .unwrap();
    let (field, column) = values.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    RecordBatch::try_new(schema, vec![column]).unwrap()
}

// Simulate a single packed V2.2 row written before blob reference summaries.
async fn simulate_legacy_managed_reference(dataset: &Dataset) {
    use lance_core::datatypes::BlobKind;
    let path = dataset
        .data_dir()
        .join(dataset.fragments()[0].files[0].path.as_str());
    patch_legacy_blob_page(dataset, &path, 0, |buffer| {
        let kind = &mut buffer[size_of::<u32>()];
        assert_eq!(*kind, BlobKind::External as u8);
        *kind = BlobKind::ManagedWithBase as u8;
    })
    .await;
}

pub(super) async fn patch_legacy_blob_page(
    dataset: &Dataset,
    path: &Path,
    column: usize,
    patch: impl FnOnce(&mut [u8]),
) {
    use lance_file::reader::FileReader;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;

    assert!(dataset.manifest.has_managed_blobs());
    let store = &dataset.table_state.object_store;
    let mut bytes = store.read_one_all(path).await.unwrap().to_vec();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::default_for_testing());
    let file = scheduler
        .open_file(path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let metadata = FileReader::read_all_metadata(&file).await.unwrap();
    for buffer in &metadata.file_buffers {
        let start = buffer.position as usize;
        if bytes[start..start + buffer.size as usize].starts_with(b"LBRS") {
            bytes[start] = 0;
        }
    }
    let page = &metadata.column_metadatas[column].pages[0];
    let start = page.buffer_offsets[0] as usize;
    patch(&mut bytes[start..start + page.buffer_sizes[0] as usize]);
    store.put(path, &bytes).await.unwrap();
}

pub(super) fn count_deletes(fixture: &MockDatasetFixture) -> Arc<AtomicUsize> {
    let deletes = Arc::new(AtomicUsize::new(0));
    let observed = deletes.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_deletes",
        Arc::new(move |op, _| {
            if op.contains("delete") {
                observed.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }),
    );
    deletes
}

#[rstest]
#[case::bare("receipt.blob", false)]
#[case::canonical("_blobs/01912345-6789-7000-8000-000000000000.blob", false)]
#[cfg_attr(unix, case::symlink("_blobs/receipt.blob", true))]
#[tokio::test]
async fn cleanup_rejects_nested_managed_base_before_deletion(
    #[case] uri: &str,
    #[case] alias: bool,
    #[values(false, true)] fast: bool,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let nested = format!("{}/_blobs", fixture.dataset_path);
    let physical = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/_blobs");
    let payload = physical.join(uri);
    std::fs::create_dir_all(payload.parent().unwrap()).unwrap();
    std::fs::write(&payload, b"receipt").unwrap();
    #[cfg(unix)]
    let nested = if alias {
        let link = format!("{}/archive", fixture.tmpdir.as_str());
        std::os::unix::fs::symlink(physical, &link).unwrap();
        link
    } else {
        nested
    };
    #[cfg(not(unix))]
    assert!(!alias);
    let batch = external_descriptor_batch(uri);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(7, nested.clone(), None, false)]),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.update_config([("revision", "2")]).await.unwrap();
    simulate_legacy_managed_reference(&dataset).await;
    let store = &dataset.table_state.object_store;
    let orphan = dataset
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("orphan.blob");
    store.put(&orphan, b"orphan").await.unwrap();
    let deletes = count_deletes(&fixture);
    let before = fixture.count_files().await.unwrap();
    let error = dataset
        .cleanup(expire_below(dataset.version_id(), !fast))
        .fast_path(fast)
        .execute()
        .await
        .unwrap_err();
    let message = error.to_string();
    for detail in [
        dataset.uri(),
        "base_id 7",
        &nested,
        uri,
        "nested inside table root",
        "rewrite",
        "canonical layout",
    ] {
        assert_contains!(message.as_str(), detail);
    }
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.count_files().await.unwrap(), before);
    assert!(store.exists(&orphan).await.unwrap());
    assert_eq!(std::fs::read(payload).unwrap(), b"receipt");
    let target = TempStrDir::default();
    let error = dataset
        .deep_clone(target.as_str(), dataset.version_id(), None)
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "nested inside table root");
    assert!(Dataset::open(target.as_str()).await.is_err());
}

#[rstest]
#[case::bare_on_sibling("receipt.blob", false)]
#[case::canonical_on_nested_base("_blobs/receipt.blob", true)]
#[tokio::test]
async fn reject_invalid_managed_reference_in_child_before_deletion(
    #[case] uri: &str,
    #[case] nested: bool,
    #[values(None, Some(false), Some(true))] fast_cascade: Option<bool>,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let child = fixture
        .create_branch_and_load(&mut parent, "child", (None, None))
        .await
        .unwrap();
    let child_uri = child.uri().to_string();
    let base = format!(
        "{}/_blobs",
        if nested {
            &child_uri
        } else {
            &fixture.dataset_path
        }
    );
    let child = Arc::new(child)
        .add_bases(vec![BasePath::new(7, base.clone(), None, false)], None)
        .await
        .unwrap();
    let batch = external_descriptor_batch(uri);
    let child = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        Arc::new(child),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut child = if fast_cascade.is_some() {
        child
    } else {
        simulate_legacy_managed_reference(&child).await;
        Dataset::write(
            RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
            Arc::new(child),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    };
    child
        .update_config([
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.retain_versions", "1"),
        ])
        .await
        .unwrap();
    if fast_cascade.is_some() {
        simulate_legacy_managed_reference(&child).await;
    }
    parent.update_config([("revision", "2")]).await.unwrap();
    let deletes = count_deletes(&fixture);
    let before = fixture.count_files().await.unwrap();
    if fast_cascade == Some(false) {
        let cleanup = parent
            .cleanup(expire_below(parent.version_id(), false))
            .fast_path(true);
        let error = FULL_BLOB_CACHES
            .scope((), cleanup.execute())
            .await
            .unwrap_err();
        assert_contains!(error.to_string(), "base_id 7");
        assert_eq!(deletes.load(Ordering::Relaxed), 0);
    }
    let error = parent
        .cleanup(CleanupPolicy {
            clean_referenced_branches: fast_cascade.unwrap_or(true),
            ..expire_below(
                if fast_cascade == Some(false) {
                    1
                } else {
                    parent.version_id()
                },
                fast_cascade.is_none(),
            )
        })
        .fast_path(fast_cascade.is_some())
        .execute()
        .await
        .unwrap_err();
    let reason = if nested {
        "nested inside table root"
    } else {
        "outside the allowed payload namespace"
    };
    for detail in [&child_uri, "base_id 7", &base, uri, reason, "rewrite"] {
        assert_contains!(error.to_string(), detail);
    }
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.count_files().await.unwrap(), before);
}

#[rstest]
#[case::data_base(false, "file")]
#[case::dataset_root(true, "file")]
#[cfg_attr(target_os = "linux", case::data_base_direct(false, "file+direct"))]
#[cfg_attr(target_os = "linux", case::dataset_root_direct(true, "file+direct"))]
#[tokio::test]
async fn cleanup_keeps_nested_root_added_on_child(
    #[case] is_dataset_root: bool,
    #[case] blob_scheme: &str,
) {
    clock_past_blob_upload_deadline();
    // `file+direct` is opt-in, so the sessions must register it explicitly.
    let registry = Arc::new(ObjectStoreRegistry::default());
    #[cfg(target_os = "linux")]
    registry.insert(
        "file+direct",
        Arc::new(lance_io::object_store::providers::local::FileStoreProvider),
    );
    let session = Arc::new(Session::new(0, 0, registry));
    let uri = TempStrDir::default();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        uri.as_str(),
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let child = Arc::new(
        parent
            .create_branch("child", parent.version_id(), None)
            .await
            .unwrap(),
    );
    let blob_dir = format!("{}/_blobs", uri.as_str());
    std::fs::create_dir_all(format!("{blob_dir}/_blobs")).unwrap();
    std::fs::write(format!("{blob_dir}/_blobs/receipt.blob"), b"receipt").unwrap();
    let child = child
        .add_bases(
            vec![BasePath::new(
                7,
                format!("{blob_scheme}://{blob_dir}"),
                Some("main".to_string()),
                is_dataset_root,
            )],
            None,
        )
        .await
        .unwrap();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::Managed {
            base_id: Some(7),
            uri: "_blobs/receipt.blob".to_string(),
            offset: 0,
            size: 7,
        })
        .unwrap();
    let (field, column) = values.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
    let child = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            Arc::new(child),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
                session: Some(session.clone()),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let blob = child.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blob[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"receipt"
    );

    parent.update_config([("revision", "2")]).await.unwrap();
    let unrelated_version = parent.version_id();
    parent.update_config([("revision", "3")]).await.unwrap();
    let mut parent = DatasetBuilder::from_uri(uri.as_str())
        .with_session(session.clone())
        .with_base_store_params(format!("{blob_scheme}://{blob_dir}"), Default::default())
        .load()
        .await
        .unwrap();
    let operation = parent.cleanup(CleanupPolicy {
        versions: Some(HashSet::from([unrelated_version])),
        delete_unverified: true,
        ..Default::default()
    });
    let plan = operation.explain().await.unwrap();
    assert!(!plan.candidate_files_truncated);
    assert!(
        !plan
            .candidate_files
            .iter()
            .any(|file| file.path.ends_with("receipt.blob"))
    );
    let stats = operation.execute().await.unwrap();
    assert_eq!(stats.old_versions, 1);
    let blob = child.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blob[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"receipt"
    );

    clean_every_old_version_in(&parent).await;
    let receipt = parent
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("_blobs")
        .join("receipt.blob");
    assert!(
        parent
            .table_state
            .object_store
            .exists(&receipt)
            .await
            .unwrap(),
        "parent cleanup deleted a live blob registered only on its child"
    );
    let child = Arc::new(parent.checkout_branch("child").await.unwrap());
    let blob = child.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blob[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"receipt"
    );

    parent.delete_branch("child").await.unwrap();
    clean_every_old_version_in(&parent).await;
    assert!(
        !parent
            .table_state
            .object_store
            .exists(&receipt)
            .await
            .unwrap(),
        "cleanup retained {receipt}"
    );
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn cleanup_reclaims_a_parent_blob_named_only_by_a_foreign_root() {
    clock_past_blob_upload_deadline();
    let uri = TempStrDir::default();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        uri.as_str(),
        None,
    )
    .await
    .unwrap();
    let child = Arc::new(
        parent
            .create_branch("child", parent.version_id(), None)
            .await
            .unwrap(),
    );
    let blob_dir = format!("{}/_blobs", uri.as_str());
    std::fs::create_dir_all(&blob_dir).unwrap();
    std::fs::write(format!("{blob_dir}/receipt.blob"), b"receipt").unwrap();
    let child = child
        .add_bases(
            vec![BasePath::new(
                7,
                "s3://bucket-b/orders".to_string(),
                Some("main".to_string()),
                true,
            )],
            None,
        )
        .await
        .unwrap();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::Managed {
            base_id: Some(7),
            uri: "_blobs/receipt.blob".to_string(),
            offset: 0,
            size: 7,
        })
        .unwrap();
    let (field, column) = values.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
    // The blob writer resolves existing bases through the open child handle,
    // so bind the region there to avoid a live S3 region lookup.
    let storage_options = HashMap::from([
        ("region".to_string(), "us-east-1".to_string()),
        ("aws_access_key_id".to_string(), "test".to_string()),
        ("aws_secret_access_key".to_string(), "test".to_string()),
    ]);
    let child = DatasetBuilder::from_uri(uri.as_str())
        .with_branch("child", Some(child.version_id()))
        .with_base_store_params(
            "s3://bucket-b/orders",
            ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(storage_options.clone()),
                )),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        Arc::new(child),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    parent.update_config([("revision", "2")]).await.unwrap();
    parent.update_config([("revision", "3")]).await.unwrap();

    let parent = DatasetBuilder::from_uri(uri.as_str())
        .with_base_store_params(
            "s3://bucket-b/orders",
            ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(storage_options),
                )),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let child = parent.checkout_branch("child").await.unwrap();
    let foreign = child.object_store(Some(7)).await.unwrap();
    assert_eq!(foreign.store_prefix, "s3$bucket-b");
    assert!(!crate::dataset::blob::may_be_same_store(
        child.session.store_registry().as_ref(),
        &parent.table_state.object_store,
        foreign.scheme(),
        &foreign.store_prefix,
    ));

    let receipt = parent
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("receipt.blob");
    assert!(
        parent
            .table_state
            .object_store
            .exists(&receipt)
            .await
            .unwrap()
    );
    cleanup_old_versions(
        &parent,
        CleanupPolicy {
            before_version: Some(parent.version_id()),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(
        !parent
            .table_state
            .object_store
            .exists(&receipt)
            .await
            .unwrap(),
        "parent cleanup kept {receipt} for a root on {prefix}",
        prefix = foreign.store_prefix
    );
}

#[tokio::test]
async fn root_cleanup_drops_its_fork_once_a_grandchild_reads_only_its_parent() {
    let uri = TempStrDir::default();
    let batch = managed_blob_batch();
    let rows = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut root = Dataset::write(
        rows(),
        uri.as_str(),
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fork_version = root.version_id();
    let mut child = root
        .create_branch("child", fork_version, None)
        .await
        .unwrap();
    // The child replaces the rows it inherited and drops the history that
    // named them, so the grandchild reads only the child's objects.
    child.delete("true").await.unwrap();
    child.append(rows(), None).await.unwrap();
    child
        .cleanup(CleanupPolicy {
            before_version: Some(child.version_id()),
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    let grandchild = Arc::new(
        child
            .create_branch("grandchild", child.version_id(), None)
            .await
            .unwrap(),
    );
    root.delete("id = 0").await.unwrap();
    clean_every_old_version(uri.as_str()).await;

    let versions = Dataset::open(uri.as_str())
        .await
        .unwrap()
        .versions()
        .await
        .unwrap();
    assert!(
        versions
            .iter()
            .all(|version| version.version != fork_version),
        "{versions:?}"
    );
    let values = grandchild
        .take_blobs_by_indices(&[1], "blob")
        .await
        .unwrap();
    assert_eq!(
        values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"second"
    );
}

#[cfg(unix)]
fn relative_to_working_directory(path: &str) -> String {
    let depth = std::env::current_dir().unwrap().components().count() - 1;
    format!("{}{path}", "/..".repeat(depth).trim_start_matches('/'))
}

#[rstest]
#[case::unnamed_root(
        |root: &str| BasePath::new(7, format!("{root}/other"), None, true),
        true
    )]
#[cfg_attr(
        unix,
        case::unnamed_root_with_relative_uri(
            |root: &str| BasePath::new(
                7,
                relative_to_working_directory(&format!("{root}/other")),
                None,
                true,
            ),
            true
        )
    )]
#[cfg_attr(
        unix,
        case::relative_uri_of_this_dataset(
            |root: &str| BasePath::new(
                7,
                relative_to_working_directory(&format!("{root}/dataset")),
                Some("other".into()),
                true,
            ),
            true
        )
    )]
#[case::main_alias(
        |root: &str| BasePath::new(7, format!("{root}/other"), Some("main".into()), true),
        true
    )]
#[case::other_branch_root(
        |root: &str| BasePath::new(7, format!("{root}/other"), Some("other".into()), true),
        false
    )]
#[case::copied_from_this_dataset(
        |root: &str| BasePath::new(5, format!("{root}/other"), None, true),
        false
    )]
#[case::root_at_the_id_and_path_of_a_registration(
        |root: &str| BasePath::new(6, format!("{root}/other"), None, true),
        true
    )]
#[case::registered_at_this_uri(
        |root: &str| BasePath::new(7, format!("{root}/dataset"), Some("primary".into()), true),
        true
    )]
#[cfg_attr(
        unix,
        case::registered_through_a_symlink(
            |root: &str| BasePath::new(7, format!("{root}/link"), Some("primary".into()), true),
            true
        )
    )]
#[case::unknown_scheme(
        |_: &str| BasePath::new(7, "no-such-scheme://table".into(), Some("other".into()), true),
        true
    )]
#[case::missing_directory(
        |root: &str| BasePath::new(7, format!("{root}/missing"), Some("other".into()), true),
        true
    )]
#[cfg_attr(
        feature = "aws",
        case::s3_base_on_a_local_dataset(
            |_: &str| BasePath::new(7, "s3://bucket/table".into(), Some("other".into()), true),
            false
        )
    )]
#[tokio::test]
async fn parent_base_ids_follow_branch_lineage_then_location(
    #[case] base: fn(&str) -> BasePath,
    #[case] is_parent: bool,
) {
    let temp = TempStrDir::default();
    let root = temp.as_str();
    std::fs::create_dir(format!("{root}/other")).unwrap();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let schema = rows.schema();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(rows)], schema),
        &format!("{root}/dataset"),
        None,
    )
    .await
    .unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(format!("{root}/dataset"), format!("{root}/link")).unwrap();
    // As a shallow clone of `other` this dataset lists it as a root that
    // every branch copies under the same id and path.
    let bases = &mut Arc::make_mut(&mut parent.manifest).base_paths;
    bases.insert(5, BasePath::new(5, format!("{root}/other"), None, true));
    // Id 6 is a registration at the same path a branch root can reuse.
    // A different name means the branch did not copy it unchanged.
    bases.insert(
        6,
        BasePath::new(6, format!("{root}/other"), Some("primary".into()), true),
    );
    let task = CleanupTask::new(
        &parent.cleanup(CleanupPolicy::default()),
        CleanupAction::Execute,
    )
    .unwrap();
    let mut manifest = parent.manifest.as_ref().clone();
    manifest.branch = Some("branch".to_string());
    let base = base(root);
    let id = base.id;
    manifest.base_paths.insert(id, base);
    assert_eq!(
        task.parent_base_ids(&manifest).contains(&Some(id)),
        is_parent
    );
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn different_buckets_are_not_the_same_location() {
    let registry = Arc::new(ObjectStoreRegistry::default());
    let params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("region".to_string(), "us-east-1".to_string()),
                ("aws_access_key_id".to_string(), "test".to_string()),
                ("aws_secret_access_key".to_string(), "test".to_string()),
            ]),
        ))),
        ..Default::default()
    };
    let (owner, base) =
        ObjectStore::from_uri_and_params(registry.clone(), "s3://bucket-a/orders", &params)
            .await
            .unwrap();
    assert!(may_be_same_location(
        registry.as_ref(),
        &owner,
        None,
        "s3://bucket-a/orders",
        &base,
    ));
    assert!(may_be_same_location(
        registry.as_ref(),
        &owner,
        None,
        "s3+ddb://bucket-a/orders",
        &base,
    ));
    assert!(!may_be_same_location(
        registry.as_ref(),
        &owner,
        None,
        "s3://bucket-b/orders",
        &base,
    ));
}

#[cfg(feature = "azure")]
#[tokio::test]
async fn same_path_on_another_azure_account_is_not_a_parent_base() {
    let dir = TempStrDir::default();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();

    async fn parent_base(dataset: &Dataset, base_account: &str) -> (String, bool) {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("account_name".to_string(), "account-a".to_string()),
                    ("account_key".to_string(), "dGVzdA==".to_string()),
                    ("base_7.account_name".to_string(), base_account.to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let registry = dataset.session.store_registry();
        let owner_uri = "az://container@account-a.dfs.core.windows.net/orders";
        let (owner, owner_base) =
            ObjectStore::from_uri_and_params(registry, owner_uri, &params.scoped_to_base(None))
                .await
                .unwrap();
        let mut dataset = dataset.with_object_store(owner.clone(), Some(params.clone()));
        dataset.table_state.base = owner_base.clone();
        dataset.table_state.uri = owner_uri.to_string();
        dataset.refs = crate::dataset::refs::Refs::new(
            owner,
            dataset.commit_handler(),
            crate::dataset::refs::BranchLocation {
                path: owner_base,
                uri: owner_uri.to_string(),
                branch: None,
            },
        );
        let base_uri = format!("az://container@{base_account}.dfs.core.windows.net/orders");
        dataset.table_state.base_store_params = Some(Arc::new(HashMap::from([(
            base_uri.clone(),
            params.scoped_to_base(Some(7)).into_owned(),
        )])));
        let base = BasePath::new(7, base_uri, Some("other".to_string()), false);
        Arc::make_mut(&mut dataset.manifest)
            .base_paths
            .insert(7, base);
        let opened = dataset.object_store(Some(7)).await.unwrap();
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.branch = Some("branch".to_string());
        let task = CleanupTask::new(
            &dataset.cleanup(CleanupPolicy::default()),
            CleanupAction::Execute,
        )
        .unwrap();
        (
            opened.store_prefix.clone(),
            task.parent_base_ids(&manifest).contains(&Some(7)),
        )
    }

    let (opened, is_parent) = parent_base(&dataset, "account-b").await;
    assert_eq!(opened, "az$container@account-b");
    assert!(!is_parent);

    let (opened, is_parent) = parent_base(&dataset, "account-a").await;
    assert_eq!(opened, "az$container@account-a");
    assert!(is_parent);
}

#[cfg(unix)]
#[tokio::test]
async fn unnamed_root_keeps_a_relative_uri_recorded_elsewhere() {
    if let Ok(root) = std::env::var("LANCE_RELATIVE_URI_CHILD") {
        let wrong = std::fs::canonicalize("../dataset").unwrap();
        let dataset_path = std::fs::canonicalize(format!("{root}/dataset")).unwrap();
        assert_ne!(wrong, dataset_path);
        let parent = Dataset::open(&format!("{root}/dataset")).await.unwrap();
        let registry = parent.session.store_registry();
        assert!(!may_be_same_location(
            registry.as_ref(),
            &parent.table_state.object_store,
            parent.initial_storage_options(),
            "../dataset",
            &parent.table_state.base,
        ));
        let task = CleanupTask::new(
            &parent.cleanup(CleanupPolicy::default()),
            CleanupAction::Execute,
        )
        .unwrap();
        let mut manifest = parent.manifest.as_ref().clone();
        manifest.branch = Some("branch".to_string());
        manifest
            .base_paths
            .insert(7, BasePath::new(7, "../dataset".to_string(), None, true));
        assert!(task.parent_base_ids(&manifest).contains(&Some(7)));
        return;
    }

    let root = TempStrDir::default();
    let root_path = root.as_str().to_string();
    std::fs::create_dir_all(format!("{root_path}/writer")).unwrap();
    std::fs::create_dir_all(format!("{root_path}/reader/nested")).unwrap();
    std::fs::create_dir_all(format!("{root_path}/reader/dataset")).unwrap();
    let rows = arrow_array::record_batch!(("id", Int32, [0])).unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        &format!("{root_path}/dataset"),
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::canonicalize(format!("{root_path}/writer/../dataset")).unwrap(),
        std::fs::canonicalize(format!("{root_path}/dataset")).unwrap()
    );
    let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("dataset::cleanup::tests::base_paths::unnamed_root_keeps_a_relative_uri_recorded_elsewhere")
            .arg("--exact")
            .current_dir(format!("{root_path}/reader/nested"))
            .env("LANCE_RELATIVE_URI_CHILD", &root_path)
            .output()
            .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "stdout:\n{stdout}\nstderr:\n{stderr}",
    );
}
