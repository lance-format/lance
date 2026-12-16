// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for managed blobs.

use super::*;
use crate::dataset::fragment::FragReadConfig;
use arrow_array::{LargeBinaryArray, cast::AsArray};
use lance_arrow::BLOB_META_KEY;
use lance_core::datatypes::BlobHandling;
use lance_file::writer::FileWriterOptions;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};

#[cfg(unix)]
#[rstest]
#[case::direct("live", None)]
#[case::alias("alias", None)]
#[case::external("external", None)]
#[case::dangling("external", Some("absent"))]
#[case::cycle("external", Some("missing"))]
#[tokio::test]
async fn managed_directory_symlink_preserves_live_target(
    #[case] directory: &str,
    #[case] link_target: Option<&str>,
) -> Result<()> {
    let root = TempStrDir::default();
    let uri = format!("file-object-store://{}", root.as_str());
    let archive = TempStrDir::default();
    let base_id = (directory == "external").then_some(7);
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values.push(BlobDescriptor::Managed {
        base_id,
        uri: format!("_blobs/task/{directory}/a.payload"),
        offset: 0,
        size: 1,
    })?;
    values.push(BlobDescriptor::Managed {
        base_id,
        uri: "_blobs/missing/empty.blob".into(),
        offset: 0,
        size: 0,
    })?;
    values.push(BlobDescriptor::Managed {
        base_id: None,
        uri: "_blobs/task/expired.blob".into(),
        offset: 0,
        size: 1,
    })?;
    let (field, column) = values.finish()?.into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![column])?;
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(2, 1))], schema.clone()),
        uri.as_str(),
        Some(WriteParams {
            initial_bases: base_id.map(|id| {
                vec![BasePath::new(
                    id,
                    format!("file-object-store://{}", archive.as_str()),
                    None,
                    false,
                )]
            }),
            ..Default::default()
        }),
    )
    .await?;
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 2))], schema),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await?;
    let task = std::path::Path::new(root.as_str()).join("_blobs/task");
    std::fs::create_dir_all(task.join("live"))?;
    std::fs::write(task.join("live/a.payload"), b"a")?;
    std::fs::write(task.join("live/orphan.payload"), b"b")?;
    std::fs::write(task.join("expired.blob"), b"c")?;
    std::os::unix::fs::symlink("live", task.join("alias"))?;
    if base_id.is_some() {
        let external = std::path::Path::new(archive.as_str()).join("_blobs/task");
        std::fs::create_dir_all(&external)?;
        std::os::unix::fs::symlink(task.join("live"), external.join(directory))?;
    }
    if let Some(target) = link_target {
        std::os::unix::fs::symlink(
            target,
            std::path::Path::new(archive.as_str()).join("_blobs/missing"),
        )?;
    }
    let cleanup = dataset
        .cleanup(expire_below(2, true))
        .with_max_candidate_files(0);
    let explanation = cleanup.explain().await?;
    assert!(explanation.candidate_files_truncated);
    assert_eq!(
        explanation.warnings.iter().any(|warning| {
            warning.contains(".blob and .payload") && warning.contains("unresolved local reference")
        }),
        link_target.is_some()
    );
    #[cfg(feature = "metrics")]
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let report = cleanup.execute_with_report().await?;
    assert_eq!(report.stats, explanation.stats);
    assert_eq!(report.warnings.len(), usize::from(link_target.is_some()));
    if link_target.is_some() {
        assert!(explanation.warnings.contains(&report.warnings[0]));
    }
    #[cfg(feature = "metrics")]
    assert_eq!(
        cleanup_counters(&recorder)(telemetry::METRIC_BLOB_SKIPS, ""),
        u64::from(link_target.is_some())
    );
    assert_eq!(std::fs::read(task.join("alias/a.payload"))?, b"a");
    assert_eq!(
        task.join("live/orphan.payload").exists(),
        link_target.is_some()
    );
    assert_eq!(task.join("expired.blob").exists(), link_target.is_some());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn managed_table_no_op_reports_unresolved_local_reference() -> Result<()> {
    use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;

    let root = TempStrDir::default();
    let uri = format!("file-object-store://{}", root.as_str());
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values.push(BlobDescriptor::Managed {
        base_id: None,
        uri: "_blobs/missing/empty.blob".into(),
        offset: 0,
        size: 0,
    })?;
    let (field, column) = values.finish()?.into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![column])?;
    let catalog = IdentifiedStore {
        catalog_root: Some(Path::from(root.as_str())),
        ..Default::default()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri.as_str(),
        Some(WriteParams {
            commit_handler: Some(Arc::new(ExternalManifestCommitHandler {
                external_manifest_store: Arc::new(catalog),
            })),
            ..Default::default()
        }),
    )
    .await?;
    let blobs = std::path::Path::new(root.as_str()).join("_blobs");
    std::fs::create_dir_all(&blobs)?;
    std::os::unix::fs::symlink("absent", blobs.join("missing"))?;
    std::fs::write(blobs.join("orphan.payload"), b"a")?;
    let report = dataset
        .cleanup(expire_below(1, true))
        .execute_with_report()
        .await?;
    assert_eq!(report.stats, RemovalStats::default());
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("unresolved local reference"))
    );
    assert!(blobs.join("orphan.payload").exists());
    Ok(())
}

#[cfg(feature = "aws")]
fn s3_params(opendal: bool) -> ObjectStoreParams {
    ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("use_opendal".into(), opendal.to_string()),
                ("region".into(), "us-west-2".into()),
                ("skip_signature".into(), "true".into()),
            ]),
        ))),
        ..Default::default()
    }
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn opendal_preserves_live_blob_under_trailing_space_root() -> Result<()> {
    use super::super::{external_merge::PayloadMerge, managed_blobs::payload_key};
    let (store, base) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "s3://cleanup-test/table%20",
        &s3_params(true),
    )
    .await?;
    assert!(store.uses_opendal_path_encoding());
    let mut owner =
        deletion::deletion_fixture(Arc::new(BulkDeleteObservations::new()), None).await?;
    owner.table_state.object_store = store.clone();
    owner.table_state.base = base;
    let keys = crate::dataset::blob::managed_paths(
        &owner,
        &owner,
        &BTreeSet::new(),
        &HashMap::from([((None, "_blobs/live.blob".into()), 0)]),
        true,
    )
    .await?;
    let path = Path::parse("table /_blobs/live.blob")?;
    let key = payload_key(&store, &path).await?.unwrap();
    assert_eq!(keys[0].0, Some(key.clone()));
    let mut merge = PayloadMerge::default();
    for (reference, _, _) in keys {
        merge.reference(reference.unwrap(), true).await?;
    }
    merge
        .list(
            key,
            CleanupFile {
                path,
                kind: CleanupFileKind::Data,
                unverified: true,
                size_bytes: 1,
            },
            false,
        )
        .await?;
    let (_, mut files) = merge.candidates().await?;
    assert!(files.try_next().await?.is_none());
    Ok(())
}

#[cfg(feature = "aws")]
#[rstest]
#[case::native(false, false, "table")]
#[case::opendal(true, true, "table")]
#[case::native_reference(true, false, "table")]
#[case::opendal_reference(false, true, "table")]
#[case::encoded_opendal_reference(false, true, "%2574able")]
#[tokio::test]
async fn payload_join_respects_storage_encoding(
    #[case] opendal: bool,
    #[case] reference_opendal: bool,
    #[case] reference_base: &str,
) -> Result<()> {
    use super::super::{external_merge::PayloadMerge, managed_blobs::payload_key};
    let (store, _) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "s3://cleanup-test/table",
        &s3_params(opendal),
    )
    .await?;
    let mut owner =
        deletion::deletion_fixture(Arc::new(BulkDeleteObservations::new()), None).await?;
    owner.table_state.object_store = store.clone();
    owner.table_state.base = Path::from("table");
    let reference_uri = format!("s3://cleanup-test/{reference_base}");
    let mut snapshot = owner.clone();
    Arc::make_mut(&mut snapshot.manifest)
        .base_paths
        .insert(7, BasePath::new(7, reference_uri.clone(), None, false));
    snapshot.table_state.base_store_params = Some(Arc::new(HashMap::from([(
        reference_uri,
        s3_params(reference_opendal),
    )])));
    assert_eq!(
        snapshot
            .object_store(Some(7))
            .await?
            .uses_opendal_path_encoding(),
        reference_opendal
    );
    let keys = crate::dataset::blob::managed_paths(
        &snapshot,
        &owner,
        &BTreeSet::new(),
        &HashMap::from([((Some(7), "_blobs/task/attempt/%61.payload".into()), 0)]),
        true,
    )
    .await?;
    let mut merge = PayloadMerge::default();
    merge.config.memory_budget_bytes = 1;
    let encoded = Path::parse(if opendal {
        "table/_blobs/task/attempt/%2561.payload"
    } else {
        "table/_blobs/task/attempt/%61.payload"
    })?;
    let plain = Path::parse("table/_blobs/task/attempt/a.payload")?;
    for (key, _, _) in keys {
        merge.reference(key.unwrap(), true).await?;
    }
    for path in [plain.clone(), encoded.clone()] {
        merge
            .list(
                payload_key(&store, &path).await?.unwrap(),
                CleanupFile {
                    path,
                    kind: CleanupFileKind::Data,
                    unverified: true,
                    size_bytes: 1,
                },
                false,
            )
            .await?;
    }
    let (_, files) = merge.candidates().await?;
    let paths = files
        .map_ok(|file| file.path)
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(
        paths,
        if reference_opendal {
            vec![encoded]
        } else {
            vec![plain]
        }
    );
    Ok(())
}

#[rstest]
#[case::list(false, 2049, 0)]
#[case::large_list(true, 512, 700)]
#[tokio::test]
async fn nested_managed_batches_bound_expanded_rows(
    #[case] large: bool,
    #[case] count: usize,
    #[case] padding: usize,
) -> Result<()> {
    use arrow_array::{ArrayRef, LargeListArray, ListArray};
    use arrow_buffer::OffsetBuffer;
    let mut builder = BlobDescriptorArrayBuilder::new("item");
    for i in 0..count {
        builder.push(BlobDescriptor::Managed {
            base_id: None,
            uri: format!("_blobs/{}{i}.blob", "a".repeat(padding)),
            offset: 0,
            size: 1,
        })?;
    }
    let (field, values) = builder.finish()?.into_parts();
    let list: ArrayRef = if large {
        Arc::new(LargeListArray::try_new(
            Arc::new(field),
            OffsetBuffer::from_lengths([count]),
            values,
            None,
        )?)
    } else {
        Arc::new(ListArray::try_new(
            Arc::new(field),
            OffsetBuffer::from_lengths([count]),
            values,
            None,
        )?)
    };
    let schema = Arc::new(managed_blob_schema(vec![Field::new(
        "blobs",
        list.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![list])?;
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await?;
    let table = dataset.table_view().to_table();
    let fragment = table.get_fragments().remove(0);
    let file = &fragment.metadata().files[0];
    let id = lance_table_runtime::blob::blob_leaf_paths(dataset.schema())[0].0;
    let mut batches =
        lance_table_runtime::blob::managed_column_reference_batches(&fragment, file, id).await?;
    let mut total = 0;
    while let Some(batch) = batches.try_next().await? {
        assert!(batch.len() < count && batch.len() <= 1024);
        total += batch.len();
    }
    assert_eq!(total, count);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn fast_summary_cleanup(#[values(false, true)] corrupt: bool) -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    let input = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    fixture.create_with_data(input()).await?;
    let mut dataset = fixture.load().await?;
    dataset.update_config([("key", "value")]).await?;
    let store = dataset.table_state.object_store.clone();
    let expired = dataset
        .data_dir()
        .join(dataset.manifest.fragments[0].files[0].path.as_str());
    let mut bytes = store.read_one_all(&expired).await?.to_vec();
    let pages = page_ranges(&store, &expired).await;
    store.io_stats_incremental();
    dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true)
        .with_payload_merge_config(PayloadMergeConfig {
            max_spill_bytes: 0,
            ..Default::default()
        })?
        .execute()
        .await?;
    fixture.assert_no_data_lists(&dataset);
    let stats = store.io_stats_incremental();
    let reads = stats
        .requests
        .iter()
        .filter(|r| r.path == expired && r.method.starts_with("get"))
        .collect::<Vec<_>>();
    assert!(!reads.is_empty());
    assert!(
        reads
            .iter()
            .all(|r| r.range.as_ref().is_some_and(|range| pages
                .iter()
                .all(|page| range.end <= page.start || range.start >= page.end))),
        "{reads:?}"
    );
    if corrupt {
        invalidate_summary(&mut bytes);
        store.put(&expired, &bytes).await?;
    }
    fixture.overwrite_data(input()).await?;
    let dataset = fixture.load().await?;
    let store = &dataset.table_state.object_store;
    let operation = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true);
    let task = CleanupTask::new(&operation, CleanupAction::Execute)?;
    let state = task
        .process_manifests(&legacy_expiry(&task), CleanupInspection::default())
        .await?;
    assert_eq!(
        (state.summary_hits, state.summary_fallbacks),
        if corrupt { (1, 1) } else { (2, 0) }
    );
    let before = fixture.count_files().await?.num_bytes;
    store.io_stats_incremental();
    #[cfg(feature = "metrics")]
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let removed = operation.execute().await?;
    fixture.assert_no_data_lists(&dataset);
    let stats = store.io_stats_incremental();
    #[cfg(feature = "metrics")]
    {
        let count = cleanup_counters(&recorder);
        assert_eq!(
            count(telemetry::METRIC_BLOB_SUMMARIES, "hit"),
            state.summary_hits
        );
        assert_eq!(
            count(telemetry::METRIC_BLOB_SUMMARIES, "fallback"),
            state.summary_fallbacks
        );
        assert_eq!(count(telemetry::METRIC_FAST_PATH_CANDIDATES, ""), 3);
        // Each small manifest fits in one GET, including the column plan's rereads.
        let manifest_reads = stats
            .requests
            .iter()
            .filter(|r| r.path.extension() == Some("manifest") && r.method.starts_with("get"))
            .count();
        assert!(manifest_reads > 0);
        assert_eq!(
            count(telemetry::METRIC_MANIFEST_OPENS, ""),
            manifest_reads as u64
        );
    }
    assert!(
        !stats.requests.iter().any(|r| r.method == "head"),
        "{stats:?}"
    );
    let gets = stats
        .requests
        .iter()
        .filter(|r| r.path == expired && r.method.starts_with("get"))
        .collect::<Vec<_>>();
    assert!(!gets.is_empty(), "{stats:?}");
    assert_eq!(
        gets.iter()
            .any(|r| r.range.as_ref().is_none_or(|range| pages
                .iter()
                .any(|page| range.start < page.end && page.start < range.end))),
        corrupt,
        "{gets:?}"
    );
    assert_eq!(removed.data_files_removed, 3);
    assert_eq!(
        removed.bytes_removed,
        before - fixture.count_files().await?.num_bytes
    );
    assert_eq!(fixture.count_blob_files().await?, 2);
    Ok(())
}

#[tokio::test]
async fn fast_path_preserves_shared_pack_and_live_sidecar_producer() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = |id, uris: &[&str]| -> Result<_> {
        let mut data = BlobDescriptorArrayBuilder::new("blob");
        for uri in uris {
            data.push(BlobDescriptor::Managed {
                base_id: None,
                uri: uri.to_string(),
                offset: id as u64,
                size: 2,
            })?;
        }
        let (field, array) = data.finish()?.into_parts();
        let schema = Arc::new(managed_blob_schema(vec![
            Field::new("id", DataType::Int32, false),
            field,
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![id; uris.len()])), array],
        )?;
        Ok(RecordBatchIterator::new([Ok(batch)], schema))
    };
    let shared = "_blobs/pack.blob";
    let exclusive = "_blobs/exclusive.blob";
    fixture.create_with_data(batch(0, &[shared])?).await?;
    let mut dataset = fixture.load().await?;
    let producer = &dataset.manifest.fragments[0].files[0].path;
    let adopted = format!(
        "data/{}/{:032b}.blob",
        producer.strip_suffix(".lance").unwrap(),
        1
    );
    let base = dataset.table_state.base.clone();
    let path = |uri: &str| Path::parse(format!("{base}/{uri}")).unwrap();
    for uri in [shared, exclusive, &adopted] {
        dataset
            .table_state
            .object_store
            .put(&path(uri), b"pack")
            .await?;
    }
    dataset
        .append(batch(1, &[shared, exclusive, &adopted])?, None)
        .await?;
    dataset.delete("id = 1").await?;
    let store = &dataset.table_state.object_store;
    store.io_stats_incremental();
    let cleanup = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true)
        .with_payload_merge_config(PayloadMergeConfig {
            memory_budget_bytes: 1,
            ..Default::default()
        })?;
    let preview = cleanup.explain().await?;
    assert_eq!(
        preview
            .candidate_files
            .iter()
            .find(|f| f.path.ends_with(exclusive))
            .unwrap()
            .size_bytes,
        3
    );
    assert_eq!(cleanup.execute().await?.data_files_removed, 2);
    fixture.assert_no_data_lists(&dataset);
    assert!(store.exists(&path(shared)).await?);
    assert!(store.exists(&path(&adopted)).await?);
    assert!(!store.exists(&path(exclusive)).await?);
    Ok(())
}

#[tokio::test]
async fn fast_path_reads_footer_without_manifest_file_size() -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    let input = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    fixture.create_with_data(input()).await?;
    let old = fixture.load().await?;
    fixture.overwrite_data(input()).await?;
    let dataset = fixture.load().await?;
    let store = &dataset.table_state.object_store;
    // Commit validation fills unknown sizes. Re-encode the old manifest directly
    // to reproduce a writer which omitted the file size.
    let mut manifest = old.manifest.as_ref().clone();
    let file = &mut Arc::make_mut(&mut manifest.fragments)[0].files[0];
    file.file_size_bytes = Default::default();
    let path = dataset.data_dir().join(file.path.as_str());
    lance_table::io::commit::write_manifest_file_to_path(
        store,
        &mut manifest,
        None,
        &old.manifest_location().path,
        None,
    )
    .await?;
    store.io_stats_incremental();
    let stats = dataset
        .cleanup(expire_below(2, false))
        .fast_path(true)
        .execute()
        .await?;
    assert_eq!(stats.old_versions, 1);
    let io = store.io_stats_incremental();
    assert!(
        io.requests
            .iter()
            .any(|r| r.method == "head" && r.path == path),
        "{io:?}"
    );
    Ok(())
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn fast_path_matches_encoded_sidecar_to_live_producer() -> Result<()> {
    #[derive(Debug)]
    struct Backend(Arc<dyn object_store::ObjectStore>);
    impl WrappingObjectStore for Backend {
        fn wrap(
            &self,
            _: &str,
            _: Arc<dyn object_store::ObjectStore>,
        ) -> Arc<dyn object_store::ObjectStore> {
            self.0.clone()
        }
        fn wrap_paginated(
            &self,
            _: &str,
            _: Arc<dyn object_store::list::PaginatedListStore>,
        ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
            None
        }
    }
    let fixture = MockDatasetFixture::try_new()?;
    let uri = fixture.dataset_path.as_str();
    let mut txn = InsertBuilder::new(uri)
        .execute_uncommitted(vec![managed_blob_batch()])
        .await?;
    let Operation::Overwrite { fragments, .. } = &mut txn.operation else {
        unreachable!()
    };
    let file = &mut fragments[0].files[0];
    let data = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
    std::fs::rename(data.join(&file.path), data.join("a.lance"))?;
    file.path = "a.lance".into();
    let mut dataset = CommitBuilder::new(uri)
        .with_store_params(fixture.os_params())
        .execute(txn)
        .await?;
    let alias = format!("data/%61/{:032b}.blob", 1);
    let mut descriptors = BlobDescriptorArrayBuilder::new("blob");
    descriptors.push(BlobDescriptor::Managed {
        base_id: None,
        uri: alias.clone(),
        offset: 0,
        size: 1,
    })?;
    let (field, array) = descriptors.finish()?.into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![2])), array],
    )?;
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await?;
    dataset.delete("id = 2").await?;
    let (adapter, _) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "s3://cleanup-test/table",
        &s3_params(true),
    )
    .await?;
    let mut adapter = adapter.as_ref().clone();
    adapter.apply_wrapper(&Backend(dataset.table_state.object_store.inner.clone()));
    let raw = Path::parse(format!("{}/{alias}", dataset.table_state.base))?;
    let physical = Path::parse(adapter.object_key(&raw))?;
    assert_eq!(
        physical,
        dataset
            .data_dir()
            .join("a")
            .join(format!("{:032b}.blob", 1))
    );
    adapter.put(&physical, b"x").await?;
    // The local backend preserves request spelling. Track both spellings so
    // an attempted delete through the alias also fails the test.
    adapter.put(&raw, b"x").await?;
    dataset.table_state.object_store = Arc::new(adapter);
    let stats = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true)
        .execute()
        .await?;
    assert_eq!(stats.data_files_removed, 1);
    for path in [raw, physical] {
        assert!(dataset.table_state.object_store.exists(&path).await?);
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn lineage_charges_rejected_multi_column_summary(
    #[values(false, true)] tight_plan: bool,
) -> Result<()> {
    // The summary alone costs over 64 KiB, while the two-column plan fits.
    let mut blobs = BlobDescriptorArrayBuilder::new("left");
    for i in 0..64 {
        blobs.push(BlobDescriptor::Managed {
            base_id: None,
            uri: format!("_blobs/{i}.blob"),
            offset: 0,
            size: 1,
        })?;
    }
    let (field, values) = blobs.finish()?.into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        field.clone(),
        field.with_name("right"),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values.clone(), values])?;
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    fixture
        .create_with_data(RecordBatchIterator::new([Ok(batch)], schema))
        .await?;
    let dataset = fixture.load().await?;
    let path = dataset
        .data_dir()
        .join(dataset.fragments()[0].files[0].path.as_str());
    let store = &dataset.table_state.object_store;
    let bytes = store.read_one_all(&path).await?;
    let offset = bytes.windows(4).position(|w| w == b"LBRS").unwrap() as u64;
    let pages = page_ranges(store, &path).await;
    let task = CleanupTask::new(
        &dataset
            .cleanup(expire_below(dataset.version_id(), false))
            .fast_path(true),
        CleanupAction::Execute,
    )?;
    let mut state = CleanupInspection {
        cached_reference_bytes: task.payload_merge.memory_budget_bytes / 4,
        ..Default::default()
    };
    state.column_plan.budget = tight_plan.then_some(64 << 10);
    let add_snapshot = |state: &mut CleanupInspection, source| {
        state.column_plan.add(
            &dataset.table_state.base,
            &dataset.manifest,
            dataset.manifest_location(),
            true,
            source,
        )
    };
    add_snapshot(&mut state, Some(dataset.version_id()))?;
    let inspection = Mutex::new(state);
    store.io_stats_incremental();
    let result = task.scan_branch_lineage(&inspection).await;
    {
        let mut state = inspection.lock().unwrap();
        assert_eq!(state.summary_hits, 2);
        assert!(state.cached_index_bytes < task.payload_merge.memory_budget_bytes / 8);
        if tight_plan {
            assert!(state.file_summaries.is_empty());
            assert!(
                matches!(result, Err(Error::Cleanup { message }) if message.contains("Blob column plan exceeds"))
            );
        } else {
            result?;
            assert_eq!(state.file_summaries.len(), 1);
            add_snapshot(&mut state, None)?;
        }
    }
    if !tight_plan {
        task.scan_column_plan(&inspection).await?;
        assert_eq!(inspection.into_inner().unwrap().summary_hits, 4);
    }
    assert_single_summary_read(store, &path, offset, &pages);
    Ok(())
}

#[tokio::test]
async fn nested_columns_share_one_summary_read() -> Result<()> {
    use arrow_array::{ArrayRef, LargeListArray, ListArray, StructArray};
    use arrow_buffer::OffsetBuffer;
    let mut blobs = BlobDescriptorArrayBuilder::new("item");
    blobs.push(BlobDescriptor::Managed {
        base_id: None,
        uri: "_blobs/live.blob".into(),
        offset: 0,
        size: 1,
    })?;
    let (field, values) = blobs.finish()?.into_parts();
    let field = Arc::new(field);
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StructArray::from(vec![(field.clone(), values.clone())])),
        Arc::new(ListArray::try_new(
            field.clone(),
            OffsetBuffer::from_lengths([1]),
            values.clone(),
            None,
        )?),
        Arc::new(LargeListArray::try_new(
            field,
            OffsetBuffer::from_lengths([1]),
            values,
            None,
        )?),
    ];
    let schema = Arc::new(managed_blob_schema(
        arrays
            .iter()
            .enumerate()
            .map(|(i, a)| Field::new(format!("nested{i}"), a.data_type().clone(), true))
            .collect(),
    ));
    let batch = RecordBatch::try_new(schema.clone(), arrays)?;
    let extra = batch.clone();
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    fixture
        .create_with_data(RecordBatchIterator::new([Ok(batch)], schema))
        .await?;
    let mut dataset = fixture.load().await?;
    dataset.update_config([("revision", "2")]).await?;
    let path = dataset
        .data_dir()
        .join(dataset.fragments()[0].files[0].path.as_str());
    let store = &dataset.table_state.object_store;
    let bytes = store.read_one_all(&path).await?;
    let offset = bytes.windows(4).position(|w| w == b"LBRS").unwrap() as u64;
    let pages = page_ranges(store, &path).await;
    store.io_stats_incremental();
    let stats = dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(true)
        .execute()
        .await?;
    assert_eq!(stats.old_versions, 1);
    fixture.assert_no_data_lists(&dataset);
    assert_single_summary_read(store, &path, offset, &pages);
    // Split the file across retained and expired views with both caches full.
    let mut original = dataset.clone();
    original
        .append(
            RecordBatchIterator::new(
                (0..9).map(|_| Ok(extra.clone())).collect::<Vec<_>>(),
                extra.schema(),
            ),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
    assert_eq!(original.fragments().len(), 10);
    let mut offsets = Vec::new();
    for fragment in original.fragments().iter() {
        let path = original.data_dir().join(fragment.files[0].path.as_str());
        let bytes = store.read_one_all(&path).await?;
        offsets.push((
            path,
            bytes.windows(4).position(|w| w == b"LBRS").unwrap() as u64,
        ));
    }
    let vanished = original.clone();
    original.update_config([("revision", "3")]).await?;
    let mut projected = original.clone();
    projected.drop_columns(&["nested2"]).await?;
    let task = CleanupTask::new(
        &projected
            .cleanup(expire_below(projected.version_id(), false))
            .fast_path(true),
        CleanupAction::Execute,
    )?;
    let mut full_cache = CleanupInspection {
        cached_index_bytes: task.payload_merge.memory_budget_bytes / 8,
        cached_reference_bytes: task.payload_merge.memory_budget_bytes / 4,
        ..Default::default()
    };
    for snapshot in [&vanished, &original, &projected] {
        full_cache.column_plan.add(
            &snapshot.table_state.base,
            &snapshot.manifest,
            snapshot.manifest_location(),
            snapshot.version_id() == projected.version_id(),
            None,
        )?;
    }
    // Force every expired projection to fall back to the next manifest.
    store.delete(&vanished.manifest_location().path).await?;
    let inspection = Mutex::new(full_cache);
    store.io_stats_incremental();
    task.scan_column_plan(&inspection).await?;
    assert_eq!(inspection.into_inner().unwrap().summary_hits, 30);
    let stats = store.io_stats_incremental();
    for snapshot in [&original, &projected] {
        let path = &snapshot.manifest_location().path;
        assert_eq!(
            stats
                .requests
                .iter()
                .filter(|r| r.path == *path && r.method.starts_with("get"))
                .count(),
            1,
            "{path}"
        );
    }
    for (path, offset) in offsets {
        assert_eq!(
            stats
                .requests
                .iter()
                .filter(|r| r.path == path
                    && r.range
                        .as_ref()
                        .is_some_and(|range| range.contains(&offset)))
                .count(),
            1,
            "{path}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn mismatched_packed_layout_scans_live_column_instead_of_adjacent_empty_summary() -> Result<()>
{
    let batch = managed_blob_batch();
    let mut inline = BlobDescriptorArrayBuilder::new("empty");
    for _ in 0..2 {
        inline.push_inline(b"a".as_slice())?;
    }
    let (empty, array) = inline.finish()?.into_parts();
    let pair = arrow_array::StructArray::from(vec![
        (
            Arc::new(Field::new("x", DataType::Int32, false)),
            batch.column(0).clone(),
        ),
        (
            Arc::new(Field::new("y", DataType::Int32, false)),
            batch.column(0).clone(),
        ),
    ]);
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("pair", DataType::Struct(pair.fields().clone()), false)
            .with_metadata(HashMap::from([("unused".into(), "true".into())])),
        batch.schema().field(1).clone(),
        empty,
        Field::new("tail", DataType::Struct(pair.fields().clone()), false).with_metadata(
            HashMap::from([("lance-encoding:packed".into(), "true".into())]),
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(pair.clone()),
            batch.column(1).clone(),
            array,
            Arc::new(pair),
        ],
    )?;
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    fixture
        .create_with_data(RecordBatchIterator::new([Ok(batch)], schema))
        .await?;
    let dataset = fixture.load().await?;
    let store = &dataset.table_state.object_store;
    let path = dataset
        .data_dir()
        .join(dataset.fragments()[0].files[0].path.as_str());
    let mut bytes = store.read_one_all(&path).await?.to_vec();
    // The real layout is x,y,blob,empty,tail. Swapping packing markers
    // preserves five columns but moves the empty summary onto column two.
    assert_eq!(
        dataset.fragments()[0].files[0]
            .column_indices
            .iter()
            .copied()
            .max(),
        Some(4)
    );
    let marker = b"lance-encoding:packed";
    let tail = bytes
        .windows(marker.len())
        .rposition(|w| w == marker)
        .unwrap();
    bytes[tail..tail + marker.len()].copy_from_slice(b"lance-encoding:ignore");
    let start = bytes.windows(6).rposition(|w| w == b"unused").unwrap();
    bytes[start..start + 6].copy_from_slice(b"packed");
    store.put(&path, &bytes).await?;
    let scheduler = lance_io::scheduler::ScanScheduler::new(
        store.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(store),
    );
    let file = scheduler.open_file(&path, &Default::default()).await?;
    let stored = lance_file::reader::FileReader::read_schema(&file).await?;
    assert!(stored.fields[0].is_packed_struct());
    assert!(!stored.fields[3].is_packed_struct());
    assert!(
        lance_file::reader::FileReader::read_managed_blob_column_summary(&file, 2)
            .await?
            .is_none()
    );
    assert_eq!(fixture.count_blob_files().await?, 2);
    dataset.cleanup(expire_below(1, true)).execute().await?;
    assert_eq!(fixture.count_blob_files().await?, 2);
    Ok(())
}

#[tokio::test]
async fn fast_path_cascade_does_not_list_data_roots() -> Result<()> {
    let (fixture, parent) = cascade_fixture().await;
    let lists = Arc::new(Mutex::new(Vec::new()));
    let observed = lists.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "record_lists",
        Arc::new(move |op, path| {
            if op.starts_with("list") {
                observed.lock().unwrap().push(path.clone());
            }
            Ok(())
        }),
    );
    let stats = parent
        .cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..expire_below(parent.version_id(), false)
        })
        .fast_path(true)
        .execute()
        .await?;
    assert!(stats.old_versions > 2);
    let lists = lists.lock().unwrap();
    assert!(!lists.is_empty());
    assert!(
        lists.iter().all(|path| !path
            .parts()
            .any(|part| matches!(part.as_ref(), "data" | "_blobs"))),
        "{lists:?}"
    );
    Ok(())
}

#[tokio::test]
async fn remapped_blob_summary_uses_physical_column() -> Result<()> {
    let batch = managed_blob_batch();
    let mut inline = BlobDescriptorArrayBuilder::new("other");
    for _ in 0..2 {
        inline.push_inline(b"a".as_slice())?;
    }
    let (field, array) = inline.finish()?.into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        batch.schema().field(1).clone(),
        field,
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![batch.column(1).clone(), array])?;
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await?;
    let fragments = Arc::make_mut(&mut Arc::make_mut(&mut dataset.manifest).fragments);
    let file = &mut fragments[0].files[0];
    // The only projected ID names the empty summary in the footer, but the
    // manifest maps it to the first physical column.
    let fields = Arc::make_mut(&mut file.fields);
    fields.swap(0, 1);
    fields[1] = -1;
    let task = CleanupTask::new(&dataset.cleanup(Default::default()), CleanupAction::Execute)?;
    let inspection = Mutex::new(CleanupInspection::default());
    assert!(
        task.inspect_managed_blobs(&dataset, true, &inspection)
            .await?
    );
    let state = inspection.into_inner().unwrap();
    assert_eq!((state.summary_hits, state.summary_fallbacks), (1, 0));
    assert_eq!(state.payloads.lock().await.reference_count(true), 2);
    Ok(())
}

fn blob_v2_batch(blob_len: usize) -> Box<dyn RecordBatchReader + Send> {
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(vec![0u8; blob_len]).unwrap();

    let schema = Arc::new(crate::dataset::blob::test_util::unmanaged_blob_schema(
        vec![
            Field::new("id", DataType::Int32, false),
            blob_field("blob", true),
        ],
    ));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1])), blobs.finish().unwrap()],
    )
    .unwrap();

    Box::new(RecordBatchIterator::new(
        vec![Ok(batch)].into_iter(),
        schema,
    ))
}

fn assert_single_summary_read(
    store: &ObjectStore,
    path: &Path,
    offset: u64,
    pages: &[std::ops::Range<u64>],
) {
    let stats = store.io_stats_incremental();
    let mut hits = 0;
    for request in stats
        .requests
        .iter()
        .filter(|r| &r.path == path && r.method.starts_with("get"))
    {
        let range = request.range.as_ref().unwrap();
        hits += usize::from(range.contains(&offset));
        assert!(
            pages
                .iter()
                .all(|page| range.end <= page.start || range.start >= page.end),
            "{request:?}"
        );
    }
    assert_eq!(hits, 1);
}

#[rstest]
#[tokio::test]
async fn fast_cleanup_reads_shared_branch_summary_once_with_full_caches(
    #[values(false, true)] payload_only: bool,
) -> Result<()> {
    let fixture = MockDatasetFixture::try_new_in_memory()?;
    let batch = managed_blob_batch();
    let rows = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    fixture.create_with_data(rows()).await?;
    let mut parent = fixture.load().await?;
    let fork = parent.version_id();
    let branch = fixture
        .create_branch_and_load(&mut parent, "keep", fork)
        .await?;
    let base_id = branch.fragments()[0].files[0].base_id.unwrap();
    let receipt = parent
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join("receipt.blob");
    parent
        .table_state
        .object_store
        .put(&receipt, b"receipt")
        .await?;
    let descriptor = super::base_paths::managed_descriptor_batch(Some(base_id));
    let mut branch = Dataset::write(
        RecordBatchIterator::new([Ok(descriptor.clone())], descriptor.schema()),
        Arc::new(branch),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await?;
    if payload_only {
        // Remove the inherited data file from branch history. Only the
        // branch-local descriptor now links the branch to the parent.
        branch
            .cleanup(expire_below(branch.version_id(), false))
            .execute()
            .await?;
    }
    let path = branch
        .data_dir()
        .join(branch.fragments()[0].files[0].path.as_str());
    branch.update_config([("revision", "2")]).await?;
    branch.update_config([("revision", "3")]).await?;
    parent.append(rows(), None).await?;
    parent.delete("true").await?;
    assert_eq!(fixture.count_blob_files().await?, 5);
    let store = &parent.table_state.object_store;
    let bytes = store.read_one_all(&path).await?;
    let offset = bytes.windows(4).position(|w| w == b"LBRS").unwrap() as u64;
    let pages = page_ranges(store, &path).await;
    store.io_stats_incremental();
    let cleanup = parent
        .cleanup(expire_below(parent.version_id(), false))
        .fast_path(true);
    FULL_BLOB_CACHES.scope((), cleanup.execute()).await?;
    fixture.assert_no_data_lists(&parent);
    assert_single_summary_read(store, &path, offset, &pages);
    let source = Arc::new(parent.checkout_version(fork).await?);
    assert_eq!(fixture.count_blob_files().await?, 3);
    let blobs = source.take_blobs_by_indices(&[0], "blob").await?;
    assert_eq!(blobs[0].as_ref().unwrap().read().await?.as_ref(), b"first");
    let blobs = Arc::new(branch).take_blobs_by_indices(&[0], "blob").await?;
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await?.as_ref(),
        b"receipt"
    );
    Ok(())
}

#[rstest]
#[case::unprotected(None)]
#[case::tag(Some("tag"))]
#[case::branch(Some("branch"))]
#[case::detached(Some("detached"))]
#[tokio::test]
async fn managed_cleanup_preserves_protected_rows(
    #[case] protection: Option<&str>,
    #[values(1, 2)] max_rows_per_file: usize,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            max_rows_per_file,
            store_params: Some(fixture.os_params()),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.update_config([("before", "delete")]).await.unwrap();
    let protected_version = dataset.version_id();
    let protected = match protection {
        Some("tag") => {
            dataset
                .tags()
                .create("keep", protected_version)
                .await
                .unwrap();
            Some(dataset.clone())
        }
        Some("branch") => Some(
            fixture
                .create_branch_and_load(&mut dataset, "keep", protected_version)
                .await
                .unwrap(),
        ),
        Some("detached") => {
            let version = commit_detached_delete(&Arc::new(dataset.clone()), "id = 1").await;
            Some(dataset.checkout_version(version).await.unwrap())
        }
        _ => None,
    };
    dataset.delete("id = 0").await.unwrap();
    dataset.update_config([("after", "delete")]).await.unwrap();
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            error_if_tagged_old_versions: false,
            ..Default::default()
        })
        .with_payload_merge_config(PayloadMergeConfig {
            memory_budget_bytes: 128,
            max_open_fds: 3,
            partition_count: 1,
            ..Default::default()
        })
        .unwrap()
        .execute()
        .await
        .unwrap();
    if max_rows_per_file == 2 {
        assert_eq!(fixture.count_blob_files().await.unwrap(), 2);
        let mut scan = dataset.scan();
        scan.with_row_id()
            .include_deleted_rows()
            .blob_handling(BlobHandling::AllBinary);
        let rows = scan.try_into_batch().await.unwrap();
        assert_eq!(rows.num_rows(), 2);
        assert_eq!(rows["blob"].as_binary::<i64>().value(0), b"first");
        compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        assert!(dataset.manifest.fragments[0].deletion_file.is_none());
        dataset
            .cleanup(CleanupPolicy {
                before_version: Some(dataset.version_id()),
                error_if_tagged_old_versions: false,
                ..Default::default()
            })
            .execute()
            .await
            .unwrap();
    }
    assert_eq!(
        fixture.count_blob_files().await.unwrap(),
        if protected.is_some() { 2 } else { 1 }
    );
    let values = Arc::new(dataset)
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();
    assert_eq!(
        values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"second"
    );
    if let Some(protected) = protected {
        let values = Arc::new(protected)
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"first"
        );
    }
}

#[rstest]
#[tokio::test]
async fn managed_cleanup_distinguishes_column_projections(
    #[values(false, true)] keep_old: bool,
    #[values(false, true)] fast: bool,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![
            batch.schema().field(0).clone(),
            batch.schema().field(1).clone(),
            batch.schema().field(1).clone().with_name("other"),
        ],
        batch.schema().metadata().clone(),
    ));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            batch.column(0).clone(),
            batch.column(1).clone(),
            batch.column(1).clone(),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.update_config([("before", "drop")]).await.unwrap();
    let old = dataset.clone();
    if keep_old {
        dataset
            .tags()
            .create("keep", dataset.version_id())
            .await
            .unwrap();
    }
    dataset.drop_columns(&["other"]).await.unwrap();
    assert_eq!(
        dataset.manifest.fragments[0].files[0].path,
        old.manifest.fragments[0].files[0].path
    );
    dataset.update_config([("after", "drop")]).await.unwrap();
    assert_eq!(fixture.count_blob_files().await.unwrap(), 4);
    if keep_old {
        // Both views are retained and share the physical file. Scanning the
        // narrower view first must not hide the old view's second column.
        let task = CleanupTask::new(
            &dataset.cleanup(CleanupPolicy::default()),
            CleanupAction::Execute,
        )
        .unwrap();
        let inspection = Mutex::new(CleanupInspection::default());
        task.inspect_managed_blobs(&dataset, true, &inspection)
            .await
            .unwrap();
        task.inspect_managed_blobs(&old, true, &inspection)
            .await
            .unwrap();
        assert_eq!(inspection.lock().unwrap().managed_scans.len(), 2);
        assert_eq!(
            inspection
                .lock()
                .unwrap()
                .payloads
                .try_lock()
                .unwrap()
                .reference_count(true),
            4
        );
    }
    dataset.table_state.object_store.io_stats_incremental();
    dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(fast)
        .execute()
        .await
        .unwrap();
    if fast {
        fixture.assert_no_data_lists(&dataset);
    }
    assert_eq!(
        fixture.count_blob_files().await.unwrap(),
        if keep_old { 4 } else { 2 }
    );
    let values = Arc::new(dataset)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    for (value, expected) in values
        .iter()
        .zip([b"first".as_slice(), b"second".as_slice()])
    {
        assert_eq!(
            value.as_ref().unwrap().read().await.unwrap().as_ref(),
            expected
        );
    }
}

#[rstest]
#[tokio::test]
async fn managed_cleanup_releases_replaced_column_in_shared_file(
    #[values(false, true)] fast: bool,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let old = dataset.manifest.fragments[0].files[0].path.clone();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    for _ in 0..2 {
        values.push_inline(b"new".as_slice()).unwrap();
    }
    let (field, column) = values.finish().unwrap().into_parts();
    let replacement =
        RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![field])), vec![column]).unwrap();
    let schema = dataset.schema().project(&["blob"]).unwrap();
    let group = dataset.get_fragments()[0]
        .write_columns_with_blob_sources(
            stream::iter([Ok((replacement, Default::default()))]),
            &schema,
            Default::default(),
        )
        .await
        .unwrap();
    let txn = Transaction::new(
        dataset.version_id(),
        Operation::DataReplacement {
            replacements: vec![group],
            data_change: true,
        },
        None,
    );
    let dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(txn)
        .await
        .unwrap();
    assert_eq!(fixture.count_blob_files().await.unwrap(), 2);
    dataset
        .cleanup(expire_below(dataset.version_id(), false))
        .fast_path(fast)
        .execute()
        .await
        .unwrap();
    assert_eq!(fixture.count_blob_files().await.unwrap(), 0);
    assert!(
        dataset
            .table_state
            .object_store
            .exists(&dataset.data_dir().join(old.as_str()))
            .await
            .unwrap()
    );
    let mut scan = dataset.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    assert_eq!(
        scan.try_into_batch().await.unwrap()["blob"]
            .as_binary::<i64>()
            .value(0),
        b"new"
    );
}

#[rstest]
#[case("data/values.lance")]
#[case("_versions/10000000000000000000000000000000.blob")]
#[case("_indices/10000000000000000000000000000000.blob")]
#[case("_deletions/10000000000000000000000000000000.blob")]
#[case("_transactions/10000000000000000000000000000000.blob")]
#[case("_fri/10000000000000000000000000000000.blob")]
#[case("_future/10000000000000000000000000000000.blob")]
#[case("data/stem/00000000000000000000000000000000.blob")]
#[case("data/stem/1234.blob")]
#[case("_blobs/attempt/value.payload")]
#[tokio::test]
async fn managed_blob_write_rejects_non_payload_paths(
    #[case] uri: &str,
    #[values(None, Some(7))] base_id: Option<u32>,
) {
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::Managed {
            base_id,
            uri: uri.into(),
            offset: 0,
            size: 1,
        })
        .unwrap();
    let (field, column) = values.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![column]).unwrap();
    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://table",
        Some(WriteParams {
            initial_bases: base_id.map(|id| {
                vec![BasePath::new(
                    id,
                    "memory://payloads".to_string(),
                    None,
                    false,
                )]
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert_contains!(error.to_string(), "outside the allowed payload namespace");
}

#[tokio::test]
async fn managed_cleanup_ignores_legacy_metadata_from_another_store() {
    let batch = managed_blob_batch();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://table",
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let (store, _) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "memory://table",
        &Default::default(),
    )
    .await
    .unwrap();
    assert!(!Arc::ptr_eq(
        &store.inner,
        &dataset.table_state.object_store.inner
    ));
    let legacy = dataset.with_object_store(store, None);
    let file = &dataset.fragments()[0].files[0];
    let path = legacy.data_dir().join(file.path.as_str());
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("blob", DataType::LargeBinary, false)
            .with_metadata(HashMap::from([(BLOB_META_KEY.into(), "true".into())])),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            batch["id"].clone(),
            Arc::new(LargeBinaryArray::from(vec![b"old".as_slice(); 2])),
        ],
    )
    .unwrap();
    let mut writer = lance_file::versions::v2_2::create_writer(
        legacy.table_state.object_store.create(&path).await.unwrap(),
        crate::datatypes::Schema::try_from(schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    writer.write_batch(&batch).await.unwrap();
    writer.finish().await.unwrap();
    // Prime the shared session through a real read of the other endpoint.
    let mut legacy_file = file.clone();
    legacy_file.file_size_bytes = Default::default();
    let reader = legacy.get_fragments()[0]
        .as_runtime()
        .open_reader_with_full_metadata(&legacy_file, None, &FragReadConfig::default())
        .await
        .unwrap()
        .unwrap();
    assert!(reader.is_legacy_blob(1));
    let stats = dataset
        .cleanup(expire_below(dataset.version_id(), true))
        .execute()
        .await
        .unwrap();
    assert_eq!(stats.bytes_removed, 0);
    let fresh = dataset
        .reconfigure(crate::dataset::DatasetRuntimeConfig {
            session: Some(Arc::new(Session::default())),
            ..Default::default()
        })
        .await
        .unwrap();
    let mut scan = fresh.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let rows = scan.try_into_batch().await.unwrap();
    let blobs = rows["blob"].as_binary::<i64>();
    assert_eq!(blobs.value(0), b"first");
    assert_eq!(blobs.value(1), b"second");
}

#[tokio::test]
async fn managed_cleanup_ambiguous_store_protects_but_does_not_verify() {
    let batch = managed_blob_batch();
    let snapshot = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://table",
        None,
    )
    .await
    .unwrap();
    // Independent stores with identical names model two endpoints serving the same bucket.
    let (store, _) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "memory://table",
        &Default::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        store.store_prefix,
        snapshot.table_state.object_store.store_prefix
    );
    assert!(!Arc::ptr_eq(
        &store.inner,
        &snapshot.table_state.object_store.inner
    ));
    let owner = snapshot.with_object_store(store, None);
    let task = CleanupTask::new(
        &owner.cleanup(CleanupPolicy::default()),
        CleanupAction::Execute,
    )
    .unwrap();
    let inspection = Mutex::new(CleanupInspection::default());
    task.inspect_managed_blobs(&snapshot, false, &inspection)
        .await
        .unwrap();
    assert_eq!(
        inspection
            .lock()
            .unwrap()
            .payloads
            .try_lock()
            .unwrap()
            .reference_count(false),
        0
    );
    task.inspect_managed_blobs(&snapshot, true, &inspection)
        .await
        .unwrap();
    assert_eq!(
        inspection
            .lock()
            .unwrap()
            .payloads
            .try_lock()
            .unwrap()
            .reference_count(true),
        2
    );
}

#[rstest]
#[case::current(false, false)]
#[case::cascade_current(true, false)]
#[case::cascade_expired_parent(true, true)]
#[case::expired(false, true)]
#[tokio::test]
async fn managed_cleanup_aborts_on_legacy_non_payload_path(
    #[case] cascade: bool,
    #[case] expired_only: bool,
    #[values(false, true)] fast: bool,
) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if cascade {
        let mut child = fixture
            .create_branch_and_load(&mut dataset, "child", (None, None))
            .await
            .unwrap();
        child
            .update_config([
                ("lance.auto_cleanup.interval", "1"),
                ("lance.auto_cleanup.retain_versions", "1"),
            ])
            .await
            .unwrap();
        child
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // Only the parent contains the malformed file. The child has an expirable history.
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
    } else {
        dataset.update_config([("version", "2")]).await.unwrap();
    }
    // Simulate an older writer by changing one URI in place, preserving offsets.
    let path = dataset.data_dir().join(
        dataset.manifest.fragments.last().unwrap().files[0]
            .path
            .as_str(),
    );
    base_paths::patch_legacy_blob_page(&dataset, &path, 1, |buffer| {
        let offset = buffer.windows(5).position(|w| w == b".blob").unwrap();
        buffer[offset - 1..offset + 5].copy_from_slice(b".lance");
    })
    .await;
    if expired_only {
        dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Arc::new(dataset),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(dataset.fragments().iter().all(|fragment| {
            fragment
                .files
                .iter()
                .all(|file| dataset.data_dir().join(file.path.as_str()) != path)
        }));
    }
    let first_reads = Arc::new(AtomicUsize::new(0));
    if fast && expired_only && !cascade {
        let first = dataset
            .checkout_version(1_u64)
            .await
            .unwrap()
            .manifest_location()
            .path
            .clone();
        let reads = first_reads.clone();
        let root = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/_versions");
        fixture.mock_store.policy.lock().unwrap().set_before_policy(
            "remove_first",
            Arc::new(move |op, path| {
                if op == "get_opts" && path == &first && reads.fetch_add(1, Ordering::Relaxed) == 1
                {
                    std::fs::remove_file(root.join(first.filename().unwrap()))?;
                }
                Ok(())
            }),
        );
    }
    let before = fixture.count_files().await.unwrap();
    let blobs = fixture.count_blob_files().await.unwrap();
    let deletes = super::base_paths::count_deletes(&fixture);
    let error = dataset
        .cleanup(CleanupPolicy {
            clean_referenced_branches: cascade,
            ..expire_below(dataset.version_id(), !fast)
        })
        .fast_path(fast)
        .execute()
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "outside the allowed payload namespace");
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    if fast && expired_only && !cascade {
        assert_eq!(first_reads.load(Ordering::Relaxed), 2);
    } else {
        assert_eq!(fixture.count_files().await.unwrap(), before);
    }
    assert_eq!(fixture.count_blob_files().await.unwrap(), blobs);
    if !cascade && !expired_only {
        let target = TempStrDir::default();
        let error = dataset
            .deep_clone(target.as_str(), dataset.version_id(), None)
            .await
            .unwrap_err();
        assert_contains!(error.to_string(), "outside the allowed payload namespace");
        assert!(Dataset::open(target.as_str()).await.is_err());
    }
}

#[rstest]
#[tokio::test]
async fn managed_cleanup_reads_base_and_overlay_columns(
    #[values(false, true)] missing_mapping: bool,
) {
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let fragments = Arc::make_mut(&mut Arc::make_mut(&mut dataset.manifest).fragments);
    let mut overlay = fragments.pop().unwrap().files.remove(0);
    if missing_mapping {
        let slot = overlay.fields.iter().position(|&id| id == 1).unwrap();
        Arc::make_mut(&mut overlay.column_indices)[slot] = -1;
    }
    fragments[0].overlays.push(DataOverlayFile {
        data_file: overlay,
        coverage: OverlayCoverage::Shared(Arc::new([0_u32].into_iter().collect())),
        committed_version: 1,
    });
    let task = CleanupTask::new(
        &dataset.cleanup(CleanupPolicy::default()),
        CleanupAction::Execute,
    )
    .unwrap();
    let inspection = Mutex::new(CleanupInspection::default());
    let result = task
        .inspect_managed_blobs(&dataset, true, &inspection)
        .await;
    if missing_mapping {
        assert_contains!(
            result.unwrap_err().to_string(),
            "Missing physical column mapping"
        );
        return;
    }
    result.unwrap();
    assert_eq!(
        inspection
            .lock()
            .unwrap()
            .payloads
            .try_lock()
            .unwrap()
            .reference_count(true),
        2
    );
}

#[tokio::test(start_paused = true)]
async fn managed_cleanup_scan_budget_and_cancellation() {
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let mut old = dataset.clone();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    // Pause real descriptor reads so polling exposes exactly which scans own
    // permits, without timing assumptions or a production-only test hook.
    dataset.table_state.object_store = Arc::new(ObjectStore::new(
        Arc::new(ThrottledStore::new(
            dataset.table_state.object_store.inner.clone(),
            ThrottleConfig {
                wait_get_per_call: Duration::from_secs(3600),
                ..Default::default()
            },
        )),
        url::Url::parse("memory://").unwrap(),
        None,
        None,
        false,
        true,
        2,
        0,
        None,
    ));
    old.table_state.object_store = dataset.table_state.object_store.clone();
    let operation = dataset.cleanup(CleanupPolicy::default());
    let task = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    let independent = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert!(!Arc::ptr_eq(
        &task.managed_scan_permits,
        &independent.managed_scan_permits
    ));
    let inspection = Mutex::new(CleanupInspection::default());
    let mut first = Box::pin(task.inspect_managed_blobs(&old, true, &inspection));
    assert!(futures::poll!(&mut first).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    let mut duplicate = Box::pin(task.inspect_managed_blobs(&old, true, &inspection));
    assert!(futures::poll!(&mut duplicate).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    let separate_inspection = Mutex::new(CleanupInspection::default());
    let mut separate =
        Box::pin(independent.inspect_managed_blobs(&old, true, &separate_inspection));
    assert!(futures::poll!(&mut separate).is_pending());
    assert_eq!(independent.managed_scan_permits.available_permits(), 1);
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    drop(separate);
    assert_eq!(independent.managed_scan_permits.available_permits(), 2);

    // Cancelling the initializer releases its permit and lets a duplicate retry.
    drop(first);
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert!(futures::poll!(&mut duplicate).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    let mut latest = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
    assert!(futures::poll!(&mut latest).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 0);
    assert_eq!(inspection.lock().unwrap().managed_scans.len(), 3);
    drop(latest);
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    drop(duplicate);
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    assert!(
        inspection
            .lock()
            .unwrap()
            .managed_scans
            .values()
            .all(|cell| cell.get().is_none())
    );

    // One manifest can use the full budget; its third fragment waits.
    let mut latest = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
    assert!(futures::poll!(&mut latest).is_pending());
    assert_eq!(task.managed_scan_permits.available_permits(), 0);
    assert!(latest.await.unwrap());
    assert_eq!(task.managed_scan_permits.available_permits(), 2);
    let permits = task.managed_scan_permits.acquire_many(2).await.unwrap();
    let mut replay = Box::pin(task.inspect_managed_blobs(&dataset, true, &inspection));
    assert!(futures::poll!(&mut replay).is_pending());
    drop(permits);
    assert!(replay.await.unwrap());
    let mut uncached = task.clone();
    uncached.payload_merge.memory_budget_bytes = 1;
    let tiny = Mutex::new(CleanupInspection::default());
    assert!(
        uncached
            .inspect_managed_blobs(&dataset, true, &tiny)
            .await
            .unwrap()
    );
    assert!(tiny.lock().unwrap().managed_scans.is_empty());
    assert_eq!(
        inspection
            .lock()
            .unwrap()
            .payloads
            .try_lock()
            .unwrap()
            .reference_count(true),
        4
    );
}

pub(super) async fn cascade_fixture() -> (MockDatasetFixture, Dataset) {
    let batch = managed_blob_batch();
    // Use the existing filesystem fixture so branch base-path resolution
    // can reopen the parent's objects through a separate object store.
    let fixture = MockDatasetFixture::try_new().unwrap();
    let mut parent = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            max_rows_per_file: 1,
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for name in ["first", "second"] {
        let mut child = fixture
            .create_branch_and_load(&mut parent, name, (None, None))
            .await
            .unwrap();
        child
            .update_config([
                ("lance.auto_cleanup.interval", "1"),
                ("lance.auto_cleanup.retain_versions", "1"),
            ])
            .await
            .unwrap();
        child
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 1,
                    skip_auto_cleanup: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        // Different source versions put the children in concurrent lineages.
        parent
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 1,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }
    (fixture, parent)
}

#[rstest]
#[case::plan(&FAIL_CHILD_PLAN, "Blob column plan exceeds 1 bytes")]
#[case::spill(&FAIL_CHILD_SPILL, "invalid payload run length")]
#[tokio::test]
async fn cascade_preparation_failure_precedes_payload_deletion(
    #[case] failure: &'static tokio::task::LocalKey<Arc<tokio::sync::Notify>>,
    #[case] expected: &str,
) -> Result<()> {
    let (fixture, mut parent) = cascade_fixture().await;
    let batch = managed_blob_batch();
    let overwrite = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    // The intermediate overwrite belongs only to the parent, so its payloads expire.
    for _ in 0..2 {
        parent = Dataset::write(
            overwrite(),
            Arc::new(parent),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await?;
    }
    let operation = parent
        .cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..expire_below(parent.version_id(), false)
        })
        .fast_path(true);
    let deletes = super::base_paths::count_deletes(&fixture);
    assert!(
        operation
            .explain()
            .await?
            .candidate_files
            .iter()
            .any(|f| f.path.ends_with(".blob"))
    );
    let error = failure
        .scope(Arc::new(tokio::sync::Notify::new()), operation.execute())
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), expected);
    assert_eq!(deletes.load(Ordering::Relaxed), 0);
    Ok(())
}

#[rstest]
#[case::parent(0)]
#[case::sibling(2)]
#[tokio::test]
async fn cascade_payload_error_preserves_all_descriptors_and_manifests(
    #[case] failed: usize,
) -> Result<()> {
    let (fixture, parent) = cascade_fixture().await;
    let datasets = [
        &parent,
        &parent.checkout_version(("first", None)).await?,
        &parent.checkout_version(("second", None)).await?,
    ];
    let mut payloads = Vec::new();
    let mut protected = Vec::new();
    for dataset in datasets {
        let store = &dataset.table_state.object_store;
        let descriptor = dataset.data_dir().join("dead.lance");
        let payload = dataset.data_dir().join("dead").join("x.blob");
        store.put(&descriptor, b"descriptor").await?;
        store.put(&payload, b"payload").await?;
        payloads.push(payload);
        protected.push(descriptor);
        protected.extend(
            store
                .read_dir_all(&dataset.versions_dir(), None)
                .map_ok(|o| o.location)
                .try_collect::<Vec<_>>()
                .await?,
        );
    }
    MockClock::advance_system_time(Duration::from_secs(10 * 86400));
    let target = payloads[failed].clone();
    let deletes = Arc::new(Mutex::new(Vec::new()));
    let observed = deletes.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_payload",
        Arc::new(move |op, path| {
            if op == "delete" {
                observed.lock().unwrap().push(path.clone());
                if path == &target {
                    return Err(Error::io("payload request failed"));
                }
            }
            Ok(())
        }),
    );
    let error = parent
        .cleanup(CleanupPolicy {
            before_version: Some(parent.version_id()),
            clean_referenced_branches: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap_err();
    assert_contains!(error.to_string(), "payload request failed");
    assert!(deletes.lock().unwrap().iter().all(|p| payloads.contains(p)));
    for path in protected {
        assert!(
            parent.table_state.object_store.exists(&path).await?,
            "{path}"
        );
    }
    Ok(())
}

#[rstest]
#[case::execute(CleanupAction::Execute)]
#[case::explain(CleanupAction::Explain { max_candidate_files: 100 })]
#[tokio::test]
async fn managed_cleanup_cascade_shares_scan_budget(#[case] action: CleanupAction) {
    let (fixture, parent) = cascade_fixture().await;
    let reads = Arc::new(AtomicUsize::new(0));
    let count = reads.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_descriptors",
        Arc::new(move |op, path| {
            if op.starts_with("get") && path.extension() == Some("lance") {
                count.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }),
    );
    let operation = parent.cleanup(CleanupPolicy {
        before_version: Some(parent.version_id()),
        clean_referenced_branches: true,
        ..Default::default()
    });
    let task = CleanupTask::new(&operation, action).unwrap();
    let branches = task.find_referenced_branches().await.unwrap();
    assert_eq!(branches.len(), 2);
    assert_ne!(branches[0].1, branches[1].1);
    assert_eq!(
        task.expiring_branch_sources(&branches, &legacy_expiry(&task))
            .await
            .unwrap()
            .len(),
        2
    );
    // A closed parent budget must stop the actual cascade before any child
    // can read descriptors. This avoids timing or scheduler assumptions.
    task.managed_scan_permits.close();
    let error = task.run().await.unwrap_err();
    assert!(matches!(error, Error::Internal { .. }));
    assert_contains!(error.to_string(), "cleanup managed scan semaphore closed");
    assert_eq!(reads.load(Ordering::SeqCst), 0);

    let task = CleanupTask::new(&operation, action).unwrap();
    let permits = task.managed_scan_permits.clone();
    task.run().await.unwrap();
    assert!(reads.load(Ordering::SeqCst) > 0);
    assert_eq!(
        permits.available_permits(),
        parent.table_state.object_store.io_parallelism()
    );
    assert_eq!(parent.count_rows(None).await.unwrap(), 6);
    for name in ["first", "second"] {
        let child = parent.checkout_version((name, None)).await.unwrap();
        let values = Arc::new(child)
            .take_blobs_by_indices(&[0], "blob")
            .await
            .unwrap();
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"first"
        );
    }
}

#[tokio::test]
async fn managed_cleanup_deduplicates_reads_and_retries_failures() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    let sibling = TempStrDir::default();
    let batch = managed_blob_batch();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &fixture.dataset_path,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(7, sibling.to_string(), None, false)]),
            store_params: Some(fixture.os_params()),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let read_count = reads.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_descriptors",
        Arc::new(move |op, path| {
            if op.starts_with("get") && path.extension() == Some("lance") {
                read_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(())
        }),
    );
    dataset.update_config([("version", "2")]).await.unwrap();
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "commit read descriptors for a sibling base"
    );
    let mut task = CleanupTask::new(
        &dataset.cleanup(CleanupPolicy::default()),
        CleanupAction::Execute,
    )
    .unwrap();
    task.managed_scan_permits = Arc::new(Semaphore::new(1));
    task.inspect_managed_blobs(&dataset, false, &Mutex::new(CleanupInspection::default()))
        .await
        .unwrap();
    let single_scan_reads = reads.load(std::sync::atomic::Ordering::SeqCst);
    assert!(single_scan_reads > 0);
    // Enabling cascade without any children must still scan this column once.
    reads.store(0, Ordering::SeqCst);
    dataset
        .cleanup(CleanupPolicy {
            clean_referenced_branches: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert_eq!(reads.load(Ordering::SeqCst), single_scan_reads);
    for order in [[false, true], [true, false]] {
        let inspection = Mutex::new(CleanupInspection::default());
        for (index, retained) in order.into_iter().enumerate() {
            let before = reads.load(std::sync::atomic::Ordering::SeqCst);
            let scans = (0..8).map(|_| task.inspect_managed_blobs(&dataset, retained, &inspection));
            for result in futures::future::join_all(scans).await {
                assert!(result.unwrap());
            }
            let after = reads.load(std::sync::atomic::Ordering::SeqCst);
            assert_eq!(
                after - before,
                if index == 0 { single_scan_reads } else { 0 }
            );
            task.inspect_managed_blobs(&dataset, retained, &inspection)
                .await
                .unwrap();
            assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), after);
        }
        assert_eq!(inspection.lock().unwrap().managed_scans.len(), 1);
        assert_eq!(
            inspection
                .lock()
                .unwrap()
                .payloads
                .try_lock()
                .unwrap()
                .reference_count(true),
            2
        );

        assert_eq!(
            inspection
                .lock()
                .unwrap()
                .payloads
                .try_lock()
                .unwrap()
                .reference_count(false),
            0
        );
        assert_eq!(task.managed_scan_permits.available_permits(), 1);
    }

    let file = dataset
        .data_dir()
        .join(dataset.manifest.fragments[0].files[0].path.as_str());
    let saved = dataset
        .table_state
        .object_store
        .read_object(&file)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    dataset
        .table_state
        .object_store
        .inner
        .delete(&file)
        .await
        .unwrap();
    let before = fixture.count_files().await.unwrap();
    let result = dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            ..Default::default()
        })
        .execute()
        .await;
    assert!(result.unwrap_err().is_not_found());
    assert_eq!(fixture.count_files().await.unwrap(), before);
    assert_eq!(fixture.count_blob_files().await.unwrap(), 2);

    let inspection = Mutex::new(CleanupInspection::default());
    let error = task
        .inspect_managed_blobs(&dataset, true, &inspection)
        .await
        .unwrap_err();
    assert!(error.is_not_found());
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    // A missing expired descriptor must not publish successful completion.
    assert!(
        !task
            .inspect_managed_blobs(&dataset, false, &inspection)
            .await
            .unwrap()
    );
    assert!(
        inspection
            .lock()
            .unwrap()
            .managed_scans
            .values()
            .all(|cell| cell.get().is_none())
    );
    assert_eq!(task.managed_scan_permits.available_permits(), 1);
    dataset
        .table_state
        .object_store
        .put_payload(&file, saved.into())
        .await
        .unwrap();
    assert!(
        task.inspect_managed_blobs(&dataset, false, &inspection)
            .await
            .unwrap()
    );
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(dataset.version_id()),
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert_eq!(fixture.count_blob_files().await.unwrap(), 2);
}

#[rstest]
#[case::packed(100 * 1024)]
#[case::dedicated(5 * 1024 * 1024)]
#[tokio::test]
async fn cleanup_blob_v2_sidecar_files(#[case] blob_len: usize) {
    let tmpdir = TempStrDir::default();
    let params = WriteParams {
        data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(
        blob_v2_batch(blob_len),
        tmpdir.as_str(),
        Some(params.clone()),
    )
    .await
    .unwrap();
    let mut dataset = Dataset::write(
        blob_v2_batch(blob_len),
        tmpdir.as_str(),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..params
        }),
    )
    .await
    .unwrap();

    let data_dir = std::path::Path::new(tmpdir.as_str()).join("data");
    let stale_dirs = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    assert_eq!(stale_dirs.len(), 2);

    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.manifest.fragments.len(), 1);

    let removed = cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(removed.data_files_removed, 4);
    for stale_dir in stale_dirs {
        assert!(!stale_dir.exists(), "{} remains", stale_dir.display());
    }
    let retained_dirs = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    assert_eq!(retained_dirs.len(), 1);
    assert!(
        std::fs::read_dir(&retained_dirs[0])
            .unwrap()
            .next()
            .is_some()
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn cleanup_recent_blob_v2_sidecar_files_when_verified() {
    let fixture = MockDatasetFixture::try_new().unwrap();

    Dataset::write(
        blob_v2_batch(100 * 1024),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Create,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let data_dir = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
    let sidecar_dir = std::fs::read_dir(&data_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_dir())
        .unwrap();

    Dataset::write(
        blob_v2_batch(1024),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            mode: WriteMode::Overwrite,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Old version is verified (referenced by an old manifest) even though the files are
    // recent; cleanup should remove them without waiting 7 days.
    fixture
        .run_cleanup(utc_now() + TimeDelta::seconds(1))
        .await
        .unwrap();

    assert_eq!(fixture.count_blob_files().await.unwrap(), 0);
    assert!(!sidecar_dir.exists());
}

#[rstest]
#[case::default_policy(false, 0, true)]
#[case::delete_unverified(true, 0, false)]
#[case::old_empty_directory(false, 10, false)]
#[tokio::test]
async fn cleanup_applies_sidecar_directory_retention_policy(
    #[case] delete_unverified: bool,
    #[case] days_elapsed: i64,
    #[case] should_preserve: bool,
) {
    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let dataset = fixture.open().await.unwrap();
    let data_dir = std::path::Path::new(fixture.tmpdir.as_str()).join("my_db/data");
    let retained_dir = data_dir.join(
        dataset.manifest.fragments[0].files[0]
            .path
            .strip_suffix(".lance")
            .unwrap(),
    );
    let in_progress_dir = data_dir.join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&retained_dir).unwrap();
    std::fs::create_dir_all(&in_progress_dir).unwrap();
    MockClock::set_system_time(
        real_now + TimeDelta::try_days(days_elapsed).unwrap().to_std().unwrap(),
    );

    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(utc_now())
        .delete_unverified(delete_unverified)
        .build();
    dataset.cleanup(policy.clone()).explain().await.unwrap();
    assert!(retained_dir.exists());
    assert!(in_progress_dir.exists());

    let removed = cleanup_old_versions(&dataset, policy).await.unwrap();
    assert_eq!(removed.data_files_removed, 0);
    assert!(data_dir.exists());
    assert!(retained_dir.exists());
    assert_eq!(in_progress_dir.exists(), should_preserve);
}

fn prepared_managed_batch(id: i32, base_id: Option<u32>, uri: &str) -> RecordBatch {
    let mut blobs = BlobDescriptorArrayBuilder::new("blob");
    blobs
        .push(BlobDescriptor::Managed {
            base_id,
            uri: uri.to_string(),
            offset: 0,
            size: 5,
        })
        .unwrap();
    let (blob_field, blob_array) = blobs.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field,
    ]));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(vec![id])), blob_array],
    )
    .unwrap()
}

async fn write_blob_object(dataset: &Dataset, name: &str, bytes: &[u8]) -> Path {
    let path = dataset.table_state.base.clone().join("_blobs").join(name);
    dataset
        .table_state
        .object_store
        .put(&path, bytes)
        .await
        .unwrap();
    path
}

async fn write_mem_wal_blob_object(
    dataset: &Dataset,
    dir_id: &str,
    shard_id: Uuid,
    generation: u64,
    bytes: &[u8],
) -> Path {
    use crate::dataset::mem_wal::util::mem_wal_blobs_suffix;

    let path = dataset
        .table_state
        .base
        .clone()
        .join("_blobs")
        .join(format!(
            "{}.{}.blob",
            Uuid::new_v4(),
            mem_wal_blobs_suffix(dir_id, &shard_id, generation)
        ));
    dataset
        .table_state
        .object_store
        .put(&path, bytes)
        .await
        .unwrap();
    path
}

async fn write_shard_manifest(
    dataset: &Dataset,
    dir_id: &str,
    shard_id: Uuid,
    mutate: impl Fn(&mut lance_index::mem_wal::ShardManifest),
) {
    use crate::dataset::mem_wal::ShardManifestStore;

    let store = ShardManifestStore::new(
        dataset.table_state.object_store.clone(),
        &dataset.table_state.base,
        dir_id,
        shard_id,
        2,
    );
    let epoch = match store.refresh_latest().await.unwrap() {
        Some(m) => m.writer_epoch,
        None => store.claim_epoch(0).await.unwrap().0,
    };
    store
        .commit_update(epoch, |m| {
            let mut next = m.clone();
            next.version = m.version + 1;
            mutate(&mut next);
            next
        })
        .await
        .unwrap();
}

async fn create_mem_wal_blob_dataset(fixture: &MockDatasetFixture) -> (Dataset, String) {
    use crate::dataset::mem_wal::DatasetMemWalExt;

    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blob", true),
    ]));
    let empty = RecordBatch::new_empty(schema.clone());
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(empty)], schema),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.initialize_mem_wal().execute().await.unwrap();
    let dir_id = dataset
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;
    (dataset, dir_id)
}

#[rstest]
#[tokio::test]
async fn cleanup_protects_mem_wal_active_and_rotated_generations_without_wal_reads(
    #[values(false, true)] delete_unverified: bool,
) {
    use crate::dataset::mem_wal::WalAppender;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    let (dataset, dir_id) = create_mem_wal_blob_dataset(&fixture).await;
    let shard_id = Uuid::new_v4();

    // Advance shard to `current_generation = 2` with a replayable WAL entry on disk.
    let appender = WalAppender::open(
        dataset.table_state.object_store.clone(),
        dataset.table_state.base.clone(),
        &dir_id,
        shard_id,
        0,
    )
    .await
    .unwrap();
    appender
        .append(vec![prepared_managed_batch(
            1,
            Some(1),
            "_blobs/dummy.blob",
        )])
        .await
        .unwrap();
    write_shard_manifest(&dataset, &dir_id, shard_id, |m| {
        m.current_generation = 2;
        m.replay_after_wal_entry_position = 1;
        m.wal_entry_position_last_seen = 1;
    })
    .await;

    let closed_orphan = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 1, b"old").await;
    let active_in_flight = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 2, b"live").await;
    let rotated_next = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 3, b"next").await;
    let flat_orphan = write_blob_object(&dataset, "flat-orphan.blob", b"flat").await;

    // Verify cleanup performs zero WAL GETs and exactly 1 shard manifest GET.
    let wal_gets = Arc::new(AtomicUsize::new(0));
    let manifest_gets = Arc::new(AtomicUsize::new(0));
    let (wal_gets_cb, manifest_gets_cb) = (wal_gets.clone(), manifest_gets.clone());
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_mem_wal_reads",
        Arc::new(move |op, path| {
            if op.contains("get") {
                if path.as_ref().contains("/wal/") {
                    wal_gets_cb.fetch_add(1, Ordering::Relaxed);
                } else if path.as_ref().contains("/manifest/") {
                    manifest_gets_cb.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(())
        }),
    );

    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(delete_unverified)
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(wal_gets.load(Ordering::Relaxed), 0);
    assert_eq!(manifest_gets.load(Ordering::Relaxed), 1);

    let store = &dataset.table_state.object_store;
    // Active (gen_2) and rotated (gen_3) generations stay protected even when delete_unverified=true.
    assert!(store.exists(&active_in_flight).await.unwrap());
    assert!(store.exists(&rotated_next).await.unwrap());
    // Closed gen_1 and non-MemWAL flat `_blobs/` follow normal `delete_unverified` semantics.
    assert_eq!(
        store.exists(&closed_orphan).await.unwrap(),
        !delete_unverified
    );
    assert_eq!(
        store.exists(&flat_orphan).await.unwrap(),
        !delete_unverified
    );
    assert_eq!(
        stats.data_files_removed,
        if delete_unverified { 2 } else { 0 }
    );
}

#[tokio::test]
async fn cleanup_protects_mem_wal_sstable_generations_and_ignores_partial_flushes() {
    use crate::dataset::mem_wal::util::shard_base_path;
    use lance_index::mem_wal::SsTable;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    let (mut dataset, dir_id) = create_mem_wal_blob_dataset(&fixture).await;
    let shard_id = Uuid::new_v4();

    // Shard at `current_generation = 4` with `gen_3` in manifest.sstables,
    // `gen_2` present as a committed on-disk SSTable (`_versions/1.manifest`),
    // and `gen_1` having only a crashed partial-flush marker (no `_versions/`).
    let shard_dir = shard_base_path(&dataset.table_state.base, &dir_id, &shard_id);
    let store = dataset.table_state.object_store.clone();
    store
        .put(
            &shard_dir
                .clone()
                .join("22222222_gen_2")
                .join("_versions")
                .join("1.manifest"),
            b"manifest",
        )
        .await
        .unwrap();
    store
        .put(
            &shard_dir.join("deadbeef_gen_1").join("partial.tmp"),
            b"partial",
        )
        .await
        .unwrap();
    write_shard_manifest(&dataset, &dir_id, shard_id, |m| {
        m.current_generation = 4;
        m.sstables
            .push(SsTable::unmeasured(3, "33333333_gen_3".to_string()));
    })
    .await;

    let gen1_orphan = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 1, b"aaaaa").await;
    let gen1_compacted = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 1, b"bbbbb").await;
    let gen2_ondisk = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 2, b"ccccc").await;
    let gen3_manifest = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 3, b"ddddd").await;
    let gen4_active = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 4, b"eeeee").await;

    // Commit `gen1_compacted` into a base-table manifest (simulating zero-copy compaction).
    let compacted_rel_uri = format!("_blobs/{}", gen1_compacted.filename().unwrap());
    let compacted_batch = prepared_managed_batch(1, None, &compacted_rel_uri);
    let schema = compacted_batch.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(compacted_batch)], schema),
            None,
        )
        .await
        .unwrap();

    // Assert zero SSTable reads during cleanup.
    let sstable_gets = Arc::new(AtomicUsize::new(0));
    let sstable_gets_cb = sstable_gets.clone();
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "count_sstable_reads",
        Arc::new(move |op, path| {
            if op.contains("get") && path.as_ref().contains("_gen_") {
                sstable_gets_cb.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }),
    );

    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(sstable_gets.load(Ordering::Relaxed), 0);
    assert_eq!(stats.data_files_removed, 1);

    // Closed gen_1 orphan is deleted while compacted blob is retained by base manifest;
    // gen_2 (committed on-disk SSTable), gen_3 (manifest SSTable), and gen_4 (active) stay kept.
    assert!(!store.exists(&gen1_orphan).await.unwrap());
    assert!(store.exists(&gen1_compacted).await.unwrap());
    assert!(store.exists(&gen2_ondisk).await.unwrap());
    assert!(store.exists(&gen3_manifest).await.unwrap());
    assert!(store.exists(&gen4_active).await.unwrap());

    // Delete the row referencing `gen1_compacted` and expire its version; normal GC reclaims it.
    dataset.delete("id = 1").await.unwrap();
    dataset.update_config([("after", "delete")]).await.unwrap();
    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicy {
            before_version: Some(dataset.version_id()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(stats.data_files_removed >= 1);
    assert!(!store.exists(&gen1_compacted).await.unwrap());
    assert!(store.exists(&gen2_ondisk).await.unwrap());
    assert!(store.exists(&gen3_manifest).await.unwrap());
    assert!(store.exists(&gen4_active).await.unwrap());
}

#[tokio::test]
async fn cleanup_protects_sealed_shard_current_generation_across_reversible_seal() {
    use lance_index::mem_wal::ShardStatus;

    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    let (dataset, dir_id) = create_mem_wal_blob_dataset(&fixture).await;
    let shard_id = Uuid::new_v4();
    write_shard_manifest(&dataset, &dir_id, shard_id, |m| {
        m.current_generation = 2;
        m.status = ShardStatus::Sealed;
        m.replay_after_wal_entry_position = 1;
        m.wal_entry_position_last_seen = 1;
    })
    .await;

    let closed_gen1 = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 1, b"old").await;
    let current_gen2 = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 2, b"new").await;

    // Closed `gen_1` falls through to normal GC, while `gen_2` (`>= current_generation`)
    // stays protected even when Sealed because `drop_mem_wal` rollback can reactivate it.
    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(stats.data_files_removed, 1);
    let store = &dataset.table_state.object_store;
    assert!(!store.exists(&closed_gen1).await.unwrap());
    assert!(store.exists(&current_gen2).await.unwrap());
}

#[tokio::test]
async fn cleanup_protects_late_discovered_mem_wal_dir_even_when_aged() {
    use crate::dataset::mem_wal::DatasetMemWalExt;

    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blob", true),
    ]));
    let empty = RecordBatch::new_empty(schema.clone());
    // Open a handle BEFORE MemWAL is initialized.
    let stale_handle = Dataset::write(
        RecordBatchIterator::new(vec![Ok(empty)], schema),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Initialize MemWAL on a newer version and write an aged `gen_1` blob
    // whose shard has already advanced to `current_generation = 2`.
    let mut newer = stale_handle.clone();
    newer.initialize_mem_wal().execute().await.unwrap();
    let dir_id = newer.mem_wal_index_details().await.unwrap().unwrap().dir_id;
    let shard_id = Uuid::new_v4();
    write_shard_manifest(&newer, &dir_id, shard_id, |m| {
        m.current_generation = 2;
    })
    .await;

    let aged_gen1 = write_mem_wal_blob_object(&newer, &dir_id, shard_id, 1, b"alive").await;
    MockClock::set_system_time(real_now + TimeDelta::days(10).to_std().unwrap());

    // Cleanup run from `stale_handle` discovers `dir_id` only during Phase 2
    // `process_manifests` and must keep all blobs under `dir_id` for this run.
    let stats = cleanup_old_versions(
        &stale_handle,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(stats.data_files_removed, 0);
    assert!(
        newer
            .table_state
            .object_store
            .exists(&aged_gen1)
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn cleanup_fails_closed_for_managed_blobs_on_mem_wal_read_error() {
    use lance_index::mem_wal::ShardStatus;

    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    let (dataset, dir_id) = create_mem_wal_blob_dataset(&fixture).await;
    let shard_id = Uuid::new_v4();
    write_shard_manifest(&dataset, &dir_id, shard_id, |m| {
        m.current_generation = 2;
        m.status = ShardStatus::Sealed;
    })
    .await;

    let mem_wal_blob = write_mem_wal_blob_object(&dataset, &dir_id, shard_id, 1, b"alive").await;
    let flat_blob = write_blob_object(&dataset, "protected-flat.blob", b"alive").await;
    let sidecar_blob = dataset
        .table_state
        .base
        .clone()
        .join("data")
        .join("orphan-file")
        .join("0001.blob");
    dataset
        .table_state
        .object_store
        .put(&sidecar_blob, b"sidecar")
        .await
        .unwrap();
    MockClock::set_system_time(real_now + TimeDelta::days(10).to_std().unwrap());

    // Inject a read failure on shard manifest reads.
    fixture.mock_store.policy.lock().unwrap().set_before_policy(
        "fail_shard_manifest",
        Arc::new(|op, path| {
            if op.contains("get") && path.as_ref().contains("/manifest/") {
                return Err(Error::io("simulated shard manifest read failure"));
            }
            Ok(())
        }),
    );

    let stats = cleanup_old_versions(
        &dataset,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(stats.data_files_removed, 0);
    let store = &dataset.table_state.object_store;
    assert!(store.exists(&mem_wal_blob).await.unwrap());
    assert!(store.exists(&flat_blob).await.unwrap());
    assert!(store.exists(&sidecar_blob).await.unwrap());
}
