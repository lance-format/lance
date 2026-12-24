// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::FeatureChange;
use crate::{
    dataset::{
        DeleteBuilder, InsertBuilder, ReadParams, WriteParams,
        blob::test_util::{managed_blob_schema, with_legacy_blob_reads},
        builder::DatasetBuilder,
        cleanup::CleanupPolicy,
    },
    utils::test::{AmbiguousCommitHandler, AmbiguousFailure, FailingProxyStore},
};
use arrow_array::{
    Array, ArrayRef, Int32Array, LargeListArray, ListArray, RecordBatch, RecordBatchIterator,
    StructArray, cast::AsArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field};
use lance_core::{Error, cache::LanceCache};
use lance_core::{ROW_ADDR, datatypes::BlobHandling, utils::tempfile::TempStrDir};
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_table::feature_flags::Feature;
use lance_table::{feature_flags::MANAGED_BLOBS_META_KEY, format::BasePath};
use lance_table_runtime::blob::evacuation::pinned_paths;
use lance_table_runtime::{
    blob::{
        BlobDescriptor, BlobDescriptorArrayBuilder, BlobRange, blob_field, locate::StoredBlob,
        sidecar_path_for_data_file,
    },
    fragment::FragReadConfig,
};
use rstest::rstest;
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::{fs, sync::Arc};

fn reference(offset: u64, size: u64) -> BlobDescriptor {
    BlobDescriptor::Managed {
        base_id: None,
        uri: "_blobs/shared.blob".into(),
        offset,
        size,
    }
}

async fn fixture(
    dir: &TempStrDir,
    values: BlobDescriptorArrayBuilder,
    nested: bool,
    handler: Option<Arc<AmbiguousCommitHandler>>,
) -> Dataset {
    let (mut field, mut array) = values.finish().unwrap().into_parts();
    let ids = Arc::new(Int32Array::from_iter_values(0..array.len() as i32));
    if nested {
        array = Arc::new(StructArray::from(vec![(Arc::new(field), array)]));
        field = Field::new("parent", array.data_type().clone(), false);
    }
    write_columns(
        dir,
        vec![
            (Field::new("id", DataType::Int32, false), ids),
            (field, array),
        ],
        WriteParams {
            allow_external_blob_outside_bases: true,
            commit_handler: handler.map(|h| h as _),
            ..Default::default()
        },
    )
    .await
}

async fn dense(
    dir: &TempStrDir,
    nested: bool,
    handler: Option<Arc<AmbiguousCommitHandler>>,
) -> Dataset {
    let mut values = BlobDescriptorArrayBuilder::for_field(&blob_field("blob", false)).unwrap();
    values.extend((0..10).map(|i| reference(i, 1))).unwrap();
    let mut ds = fixture(dir, values, nested, handler).await;
    ds.delete("id = 4").await.unwrap();
    ds
}

fn force() -> PackEvacuationOptions {
    PackEvacuationOptions {
        force: true,
        ..Default::default()
    }
}

async fn slots(ds: &Dataset) -> RecordBatch {
    let mut projection = ds.schema().clone();
    projection.fields = projection
        .fields
        .into_iter()
        .map(|f| BlobHandling::BlobsDescriptions.unload_if_needed(f))
        .collect();
    let fragment = &ds.get_fragments()[0];
    let reader = fragment
        .open(
            &projection,
            FragReadConfig::default().with_ignore_deletions(true),
        )
        .await
        .unwrap();
    reader
        .read_range_as_batch(0..fragment.metadata().physical_rows.unwrap())
        .await
        .unwrap()
}

#[rstest]
#[tokio::test]
async fn forced_purge(#[values(false, true)] nested: bool) {
    let dir = TempStrDir::default();
    let mut ds = dense(&dir, nested, None).await;
    let version = ds.version_id();
    assert_eq!(
        ds.evacuate_blob_packs(Default::default()).await.unwrap(),
        PackEvacuationMetrics::default()
    );
    assert_eq!(ds.version_id(), version);
    let before = ds.get_fragments()[0].storage_stats().await.unwrap();
    let name = if nested { "parent.blob" } else { "blob" };
    let result = ds
        .evacuate_blob_packs(PackEvacuationOptions {
            columns: vec![name.into()],
            ..force()
        })
        .await
        .unwrap();
    assert_eq!(
        result,
        PackEvacuationMetrics {
            fragments_rewritten: 1,
            objects_evacuated: 1,
            live_bytes_rewritten: 9,
            estimated_bytes_reclaimed: 1,
            packs_written: 1
        }
    );
    let after = ds.get_fragments()[0].storage_stats().await.unwrap();
    assert!(before[0].1 > 0);
    assert_eq!(before[0], after[0], "id must not inherit tombstoned bytes");
    let batch = slots(&ds).await;
    let blobs = if nested {
        batch["parent"].as_struct()["blob"].as_struct()
    } else {
        batch["blob"].as_struct()
    };
    assert_eq!(
        StoredBlob::parse(blobs, 4).unwrap(),
        Some(StoredBlob::Empty)
    );
    let Some(StoredBlob::Managed { uri, .. }) = StoredBlob::parse(blobs, 0).unwrap() else {
        panic!("missing relocated descriptor")
    };
    let replacement = ds.manifest.fragments[0].files.last().unwrap();
    let (store, path) = ds.resolve_data_file_location(replacement).await.unwrap();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let file = scheduler
        .open_file(&path, &replacement.file_size_bytes)
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file,
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let summary = reader
        .read_managed_blob_ref_summary()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(summary.len(), 1);
    let objects = summary.values().next().unwrap();
    assert_eq!(objects.len(), 1);
    let (object, extent) = objects.iter().next().unwrap();
    assert_eq!(object.blob_uri, uri);
    assert_ne!(uri, "_blobs/shared.blob");
    assert_eq!(extent.max_end, 9);
    let old = std::path::Path::new(dir.as_ref()).join("_blobs/shared.blob");
    assert!(old.exists());
    ds.cleanup_with_policy(CleanupPolicy {
        before_version: Some(ds.version_id()),
        delete_unverified: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(!old.exists());
    let mut bytes = vec![];
    for file in Arc::new(ds)
        .take_blobs_by_indices(&(0..9).collect::<Vec<_>>(), name)
        .await
        .unwrap()
    {
        bytes.extend_from_slice(&file.unwrap().read().await.unwrap());
    }
    assert_eq!(bytes, b"012356789");
}

#[tokio::test]
async fn replacement_rejects_wrong_footer_count() {
    let data = arrow_array::record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let file = dataset.manifest.fragments[1].files[0].clone();
    // Warm the session at the replacement path with a matching two-row footer
    // from a different store. The actual replacement has just one row.
    let (other, _) = ObjectStore::from_uri_and_params(
        Arc::new(ObjectStoreRegistry::default()),
        "memory://",
        &Default::default(),
    )
    .await
    .unwrap();
    assert!(!Arc::ptr_eq(
        &other.inner,
        &dataset.table_state.object_store.inner
    ));
    let first = &dataset.manifest.fragments[0].files[0];
    let bytes = dataset
        .table_state
        .object_store
        .read_one_all(&dataset.data_dir().join(first.path.as_str()))
        .await
        .unwrap();
    other
        .put(&dataset.data_dir().join(file.path.as_str()), &bytes)
        .await
        .unwrap();
    let warm = dataset.with_object_store(other, None);
    let mut alternate = first.clone();
    alternate.path = file.path.clone();
    let reader = warm.get_fragments()[0]
        .as_runtime()
        .open_reader_with_full_metadata(&alternate, None, &FragReadConfig::default())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reader.footer_rows(), 2);
    let version = dataset.version_id();
    let txn = Transaction::new(
        version,
        Operation::DataReplacement {
            replacements: vec![lance_table::transaction::DataReplacementGroup(0, file)],
            data_change: false,
        },
        None,
    );
    let err = dataset
        .apply_commit_with_expected_latest_version(
            txn,
            &Default::default(),
            &Default::default(),
            Some(version),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("1 physical_rows"), "{err}");
    assert_eq!(dataset.latest_version_id().await.unwrap(), version);
}

#[tokio::test]
async fn mixed_values_and_shared_ranges() {
    let dir = TempStrDir::default();
    let external = std::path::Path::new(dir.as_ref()).join("outside");
    fs::write(&external, b"external").unwrap();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .extend([
            reference(0, 3),
            reference(1, 3),
            reference(0, 3),
            reference(4, 6),
        ])
        .unwrap();
    values.push_inline(b"inline".as_slice()).unwrap();
    values
        .push_packed(1, BlobRange { offset: 1, size: 4 })
        .unwrap();
    values.push_dedicated(2, 5).unwrap();
    values
        .push_external(external.to_str().unwrap(), None)
        .unwrap();
    values.push_null().unwrap();
    values.push_inline(b"".as_slice()).unwrap();
    let mut ds = with_legacy_blob_reads(&fixture(&dir, values, false, None).await).await;
    let original = ds.manifest.fragments[0].files[0].clone();
    for (id, data) in [(1, b"-pack"), (2, b"whole")] {
        let path =
            sidecar_path_for_data_file(&ds.data_dir().join(original.path.as_str()), id).unwrap();
        ds.table_state
            .object_store
            .put(&path, data.as_slice())
            .await
            .unwrap();
    }
    let history = Arc::new(ds.clone());
    ds.delete("id = 3").await.unwrap();
    let before = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let dv = ds.manifest.fragments[0].deletion_file.clone();
    let opts = PackEvacuationOptions {
        max_bytes_to_rewrite: Some(3),
        ..Default::default()
    };
    assert_eq!(
        ds.evacuate_blob_packs(opts)
            .await
            .unwrap()
            .objects_evacuated,
        0
    );
    let metrics = ds.evacuate_blob_packs(Default::default()).await.unwrap();
    assert_eq!(
        (
            metrics.objects_evacuated,
            metrics.live_bytes_rewritten,
            metrics.estimated_bytes_reclaimed
        ),
        (1, 4, 6)
    );
    // The packed range is now an adopted sidecar. Its wide producer still
    // stores id, so even a one-byte hole cannot be reclaimed.
    let permissive = PackEvacuationOptions {
        min_dead_bytes_ratio: 0.0,
        min_reclaim_to_rewrite_ratio: 0.0,
        ..Default::default()
    };
    assert_eq!(
        ds.evacuate_blob_packs(permissive)
            .await
            .unwrap()
            .objects_evacuated,
        0
    );
    let fragment = &ds.manifest.fragments[0];
    assert_eq!(fragment.files.len(), 2);
    assert_eq!(fragment.files[0].path, original.path);
    assert_eq!(fragment.deletion_file, dv);
    let after = ds
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(before[ROW_ADDR].as_ref(), after[ROW_ADDR].as_ref());
    assert_eq!(before["id"].as_ref(), after["id"].as_ref());
    assert!(slots(&ds).await["blob"].is_null(3));
    let files = Arc::new(ds)
        .take_blobs_by_indices(&(0..9).collect::<Vec<_>>(), "blob")
        .await
        .unwrap();
    let expected = [
        Some("012"),
        Some("123"),
        Some("012"),
        Some("inline"),
        Some("pack"),
        Some("whole"),
        Some("external"),
        None,
        Some(""),
    ];
    assert_eq!(files.len(), expected.len());
    for (file, expected) in files.iter().zip(expected) {
        let actual = match file {
            Some(f) => Some(f.read().await.unwrap()),
            None => None,
        };
        assert_eq!(actual.as_deref(), expected.map(str::as_bytes));
    }
    let old = history.take_blobs_by_indices(&[3], "blob").await.unwrap();
    assert_eq!(
        old[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"456789"
    );
}

#[rstest]
#[tokio::test]
async fn snapshot_pins(#[values("branch", "tag", "detached")] pin: &str) {
    let dir = TempStrDir::default();
    let mut ds = dense(&dir, false, None).await;
    let version = ds.version_id();
    if pin == "detached" {
        let snapshot = Arc::new(ds.clone());
        let delete = DeleteBuilder::new(snapshot.clone(), "id = 0")
            .execute_uncommitted()
            .await
            .unwrap();
        CommitBuilder::new(snapshot)
            .with_detached(true)
            .execute(delete.transaction)
            .await
            .unwrap();
    } else if pin == "branch" {
        ds.create_branch("keep", version, None).await.unwrap();
    } else {
        ds.tags().create("keep", version).await.unwrap();
    }
    ds.delete("id < 4").await.unwrap();
    assert_eq!(
        ds.evacuate_blob_packs(Default::default())
            .await
            .unwrap()
            .objects_evacuated,
        0
    );
    assert_eq!(
        ds.evacuate_blob_packs(force())
            .await
            .unwrap()
            .objects_evacuated,
        1
    );
}

fn data_files(dir: &TempStrDir) -> HashSet<std::path::PathBuf> {
    fs::read_dir(std::path::Path::new(dir.as_ref()).join("data"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "lance"))
        .collect()
}

#[tokio::test]
async fn unchanged_retained_column_is_read_once() {
    let dir = TempStrDir::default();
    let mut ds = dense(&dir, false, None).await;
    let mut pinned = PinnedObjects::default();
    pinned_paths(&ds.table_view().to_table(), &mut pinned)
        .await
        .unwrap();
    ds.delete("id = 0").await.unwrap();
    // A second physical read of the same column would now fail.
    let file = data_files(&dir).into_iter().next().unwrap();
    fs::rename(&file, file.with_extension("hidden")).unwrap();
    pinned_paths(&ds.table_view().to_table(), &mut pinned)
        .await
        .unwrap();
}

#[tokio::test]
async fn failed_second_rewrite_reclaims_staged_files() {
    let dir = TempStrDir::default();
    let columns = ["a", "b"].map(|name| {
        let mut values = BlobDescriptorArrayBuilder::new(name);
        values.push(reference(0, 1)).unwrap();
        values.finish().unwrap().into_parts()
    });
    write_columns(&dir, columns.into(), WriteParams::default()).await;
    let original = data_files(&dir);
    let failing = Arc::new(FailingProxyStore::new());
    for method in ["put", "put_multipart"] {
        failing.fail_after_n(method, "/data/", 1, "second replacement failed");
    }
    let mut ds = DatasetBuilder::from_uri(dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                object_store_wrapper: Some(failing),
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let error = ds.evacuate_blob_packs(force()).await.unwrap_err();
    assert!(
        error.to_string().contains("second replacement failed"),
        "{error:?}"
    );
    assert_eq!(data_files(&dir), original);
    let root = std::path::Path::new(dir.as_ref()).join("_blobs");
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    assert_eq!(fs::read(root.join("shared.blob")).unwrap(), b"0123456789");
}

#[rstest]
#[case::unverified(AmbiguousFailure::LandAndErrorWithoutVerification)]
#[case::verified(AmbiguousFailure::LandAndError)]
#[case::delayed(AmbiguousFailure::LandAfterError)]
#[case::absent(AmbiguousFailure::FailOutright)]
#[tokio::test]
async fn commit_failure(#[case] failure: AmbiguousFailure) {
    let dir = TempStrDir::default();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let mut ds = dense(&dir, false, Some(handler.clone())).await;
    let original = data_files(&dir);
    handler
        .propagate_error_after_success
        .store(true, Ordering::SeqCst);
    handler.fail_next(failure);
    let error = ds.evacuate_blob_packs(force()).await.unwrap_err();
    match failure {
        AmbiguousFailure::LandAfterError => {
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error:?}"
            );
            handler.land_delayed_write().await;
        }
        AmbiguousFailure::LandAndErrorWithoutVerification => {
            assert!(error.is_commit_status_unknown())
        }
        AmbiguousFailure::LandAndError => assert!(
            error
                .to_string()
                .contains("simulated ambiguous commit failure"),
            "{error}"
        ),
        AmbiguousFailure::FailOutright => assert!(
            error
                .to_string()
                .contains("simulated outright commit failure"),
            "{error}"
        ),
        _ => unreachable!(),
    }
    // Even an absent manifest after an I/O error does not rule out a late PUT.
    let files = data_files(&dir);
    assert!(files.is_superset(&original));
    assert_eq!(files.len(), original.len() + 1);
    let root = std::path::Path::new(dir.as_ref()).join("_blobs");
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
    let latest = Arc::new(Dataset::open(&dir).await.unwrap());
    if failure != AmbiguousFailure::FailOutright {
        assert_eq!(latest.version_id(), ds.version_id() + 1);
        let batch = slots(&latest).await;
        let Some(StoredBlob::Managed { uri, .. }) =
            StoredBlob::parse(batch["blob"].as_struct(), 0).unwrap()
        else {
            panic!("expected relocated descriptor")
        };
        assert_ne!(uri, "_blobs/shared.blob");
        assert!(std::path::Path::new(dir.as_ref()).join(uri).is_file());
    }
    let files = latest
        .take_blobs_by_indices(&(0..9).collect::<Vec<_>>(), "blob")
        .await
        .unwrap();
    assert_eq!(files.len(), 9);
    for (file, byte) in files.iter().zip(b"012356789") {
        assert_eq!(
            file.as_ref().unwrap().read().await.unwrap().as_ref(),
            &[*byte]
        );
    }
}

#[tokio::test]
async fn concurrent_delete_rejects_staged_replacements() {
    let dir = TempStrDir::default();
    let mut ds = dense(&dir, false, None).await;
    let original = data_files(&dir);
    let mut artifacts = CommitArtifacts::new();
    let (replacements, _) = stage(
        &ds.table_view().to_table(),
        &force(),
        &PinnedObjects::default(),
        &mut artifacts,
    )
    .await
    .unwrap();
    let root = std::path::Path::new(dir.as_ref()).join("_blobs");
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
    assert_eq!(data_files(&dir).len(), original.len() + 1);
    let mut concurrent = Dataset::open(&dir).await.unwrap();
    concurrent.delete("id < 4").await.unwrap();
    let err = ds
        .commit_evacuation(replacements, artifacts)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "{err:?}"
    );
    assert_eq!(fs::read_dir(root).unwrap().count(), 1);
    let latest = Arc::new(Dataset::open(&dir).await.unwrap());
    assert_eq!(data_files(&dir), original);
    assert_eq!(latest.version_id(), concurrent.version_id());
    assert_eq!(latest.count_rows(None).await.unwrap(), 5);
    let files = latest.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        files[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"5"
    );
}

#[tokio::test]
async fn missing_empty_object() {
    let dir = TempStrDir::default();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .extend([
            BlobDescriptor::Managed {
                base_id: None,
                uri: "_blobs/missing-empty.blob".into(),
                offset: 99,
                size: 0,
            },
            reference(0, 10),
        ])
        .unwrap();
    let mut ds = fixture(&dir, values, false, None).await;
    assert_eq!(
        ds.evacuate_blob_packs(Default::default())
            .await
            .unwrap()
            .objects_evacuated,
        0
    );
    let metrics = ds.evacuate_blob_packs(force()).await.unwrap();
    assert_eq!(
        (metrics.packs_written, metrics.live_bytes_rewritten),
        (1, 10)
    );
    let files = Arc::new(Dataset::open(&dir).await.unwrap())
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert!(files[0].as_ref().unwrap().read().await.unwrap().is_empty());
    assert_eq!(
        files[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"0123456789"
    );
}

#[tokio::test]
async fn disabled_managed_writes_preserve_policy() {
    let dir = TempStrDir::default();
    let mut ds = dense(&dir, false, None).await;
    ds.update_schema_metadata([(MANAGED_BLOBS_META_KEY, "false")])
        .await
        .unwrap();
    let metadata = ds.schema().metadata.clone();
    ds.delete("id = 0").await.unwrap();
    assert_eq!(
        ds.evacuate_blob_packs(force())
            .await
            .unwrap()
            .live_bytes_rewritten,
        8
    );
    let latest = Dataset::open(&dir).await.unwrap();
    assert_eq!(latest.schema().metadata, metadata);
    assert_eq!(latest.schema().metadata[MANAGED_BLOBS_META_KEY], "false");
}

#[tokio::test]
async fn tag_protects_only_deleted_reference() {
    let dir = TempStrDir::default();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values.push(reference(0, 10)).unwrap();
    values.push_inline(b"live".as_slice()).unwrap();
    let mut ds = fixture(&dir, values, false, None).await;
    ds.delete("id = 0").await.unwrap();
    ds.tags().create("keep", ds.version_id()).await.unwrap();
    assert_eq!(
        ds.evacuate_blob_packs(Default::default())
            .await
            .unwrap()
            .objects_evacuated,
        0
    );
    ds.tags().delete("keep").await.unwrap();
    let metrics = ds.evacuate_blob_packs(Default::default()).await.unwrap();
    assert_eq!(
        (
            metrics.estimated_bytes_reclaimed,
            metrics.live_bytes_rewritten
        ),
        (10, 0)
    );
}

async fn write_columns(
    dir: &TempStrDir,
    columns: Vec<(Field, ArrayRef)>,
    params: WriteParams,
) -> Dataset {
    let (fields, arrays) = columns.into_iter().unzip();
    let schema = Arc::new(managed_blob_schema(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    let write_params = WriteParams {
        data_storage_version: params.data_storage_version.or(Some(LanceFileVersion::V2_2)),
        ..params
    };
    let mut insert = InsertBuilder::new(dir).with_params(&write_params);
    if write_params.max_rows_per_file >= batch.num_rows() {
        insert = insert.with_preassigned_data_file_name(format!("{}.lance", uuid::Uuid::new_v4()));
    }
    let ds = insert
        .execute_stream(RecordBatchIterator::new([Ok(batch)], schema))
        .await
        .unwrap();
    let root = std::path::Path::new(dir.as_ref()).join("_blobs");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("shared.blob"), b"0123456789").unwrap();
    ds
}

#[tokio::test]
async fn mixed_version_rejects_unsupported_default_before_copy() {
    let dir = TempStrDir::default();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values.extend([reference(0, 1), reference(2, 1)]).unwrap();
    let ds = fixture(&dir, values, false, None).await;
    let overwrite = Operation::Overwrite {
        schema: ds.schema().clone(),
        fragments: ds.manifest.fragments.to_vec(),
        config_upsert_values: None,
        initial_bases: None,
    };
    let version = ds.version_id();
    let mut ds = CommitBuilder::new(Arc::new(ds))
        .with_storage_format(LanceFileVersion::V2_1)
        .with_feature_change(FeatureChange::enabling([Feature::MixedDataFileVersions]))
        .execute(Transaction::new(version, overwrite, None))
        .await
        .unwrap();
    assert_eq!(
        ds.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_1
    );
    assert_eq!(
        ds.manifest.fragments[0].files[0].file_version().unwrap(),
        ConcreteFileVersion::V2_2
    );
    let version = ds.version_id();
    let files = data_files(&dir);
    let error = ds.evacuate_blob_packs(force()).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("cannot write Blob v2"),
        "{error}"
    );

    // Inspect staging before the public API can reclaim failed writes.
    let mut artifacts = CommitArtifacts::new();
    let error = stage(
        &ds.table_view().to_table(),
        &force(),
        &PinnedObjects::default(),
        &mut artifacts,
    )
    .await
    .unwrap_err();
    assert!(artifacts.is_empty(), "{error}");
    assert!(
        error.to_string().contains("cannot write Blob v2"),
        "{error}"
    );
    let reopened = Arc::new(Dataset::open(&dir).await.unwrap());
    assert_eq!(reopened.version_id(), version);
    assert_eq!(data_files(&dir), files);
    let blobs = std::path::Path::new(dir.as_ref()).join("_blobs");
    assert_eq!(fs::read_dir(blobs).unwrap().count(), 1);
    let values = reopened.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"0"
    );
}

#[rstest]
#[tokio::test]
async fn projected_siblings(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    #[values(false, true)] list: bool,
) {
    let dir = TempStrDir::default();
    let blob = |name, start| {
        let mut values = BlobDescriptorArrayBuilder::new(name);
        values
            .extend((start..start + 3).map(|i| reference(i, 1)))
            .unwrap();
        let (field, array) = values.finish().unwrap().into_parts();
        (Arc::new(field), array)
    };
    let children = vec![
        blob("a", 0),
        blob("b", 3),
        (
            Arc::new(Field::new("other", DataType::Int32, false)),
            Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef,
        ),
    ];
    let (fields, arrays): (Vec<_>, Vec<_>) = children.into_iter().unzip();
    let parent = StructArray::new(fields.into(), arrays, Some(vec![true, false, true].into()));
    let mut parent: ArrayRef = Arc::new(parent);
    let prefix = if list {
        parent = Arc::new(ListArray::new(
            Arc::new(Field::new("item", parent.data_type().clone(), true)),
            OffsetBuffer::new(vec![0, 2, 3].into()),
            parent,
            None,
        ));
        "parent.item"
    } else {
        "parent"
    };
    let mut ds = write_columns(
        &dir,
        vec![(
            Field::new("parent", parent.data_type().clone(), true),
            parent,
        )],
        WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        },
    )
    .await;
    let options = PackEvacuationOptions {
        columns: vec![format!("{prefix}.a")],
        ..force()
    };
    let original_version = ds.version_id();
    let original_files = data_files(&dir);
    let result = ds.evacuate_blob_packs(options).await;
    let ds = Arc::new(Dataset::open(&dir).await.unwrap());
    if version == LanceFileVersion::V2_2 {
        let error = result.unwrap_err();
        assert!(
            error.to_string().contains("would split a nested column"),
            "{error}"
        );
        assert_eq!(ds.version_id(), original_version);
        assert_eq!(data_files(&dir), original_files);
        let blobs = std::path::Path::new(dir.as_ref()).join("_blobs");
        assert_eq!(fs::read_dir(blobs).unwrap().count(), 1);

        // A v15 projection of `b` must find its ancestors in the same file,
        // without restoring `a` as a validity carrier.
        let files = &ds.manifest.fragments[0].files;
        assert_eq!(files.len(), 1);
        assert_eq!(
            files[0].covered_field_ids(ds.schema()),
            ds.schema().field_ids().into_iter().collect::<HashSet<_>>()
        );

        // Routine evacuation of both leaves would also split the parent.
        // Inspect staging directly so cleanup cannot hide a payload write.
        let mut artifacts = CommitArtifacts::new();
        let error = stage(
            &ds.table_view().to_table(),
            &PackEvacuationOptions::default(),
            &PinnedObjects::default(),
            &mut artifacts,
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("would split a nested column"),
            "{error}"
        );
        assert!(artifacts.is_empty());
    } else {
        assert_eq!(result.unwrap().fragments_rewritten, 1);
    }
    if !list {
        for (name, expected) in [("parent.a", b"02"), ("parent.b", b"35")] {
            let files = ds.take_blobs_by_indices(&[0, 2], name).await.unwrap();
            assert_eq!(files.len(), 2);
            for (file, byte) in files.iter().zip(expected) {
                assert_eq!(
                    file.as_ref().unwrap().read().await.unwrap().as_ref(),
                    &[*byte]
                );
            }
        }
    }
    for name in ["a", "b", "other"] {
        let projection = ds.schema().project(&[format!("{prefix}.{name}")]).unwrap();
        let batch = ds
            .scan()
            .project_with_schema(&projection)
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .try_into_batch()
            .await
            .unwrap();
        let parent = if list {
            let lists = batch["parent"].as_list::<i32>();
            assert_eq!(lists.value_offsets(), &[0, 2, 3]);
            lists.values().as_struct()
        } else {
            batch["parent"].as_struct()
        };
        assert_eq!(
            parent.nulls().unwrap().iter().collect::<Vec<_>>(),
            [true, false, true]
        );
        assert_eq!(parent.column_names(), [name]);
        if name == "other" {
            let values = parent
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            assert_eq!([values.value(0), values.value(2)], [10, 30]);
        } else {
            let values = parent.column(0).as_binary::<i64>();
            let expected = if name == "a" {
                [b"0", b"2"]
            } else {
                [b"3", b"5"]
            };
            assert_eq!([values.value(0), values.value(2)], expected);
        }
    }
}

#[tokio::test]
async fn primary_alias_combines_live_ranges() {
    let dir = TempStrDir::default();
    check_alias(&dir, dir.to_string()).await;
}

#[cfg(unix)]
#[tokio::test]
async fn symlinked_base_combines_live_ranges() {
    let dir = TempStrDir::default();
    let alias = TempStrDir::default();
    let root = format!("{alias}/link");
    std::os::unix::fs::symlink(dir.as_ref(), &root).unwrap();
    check_alias(&dir, root).await;
}

async fn check_alias(dir: &TempStrDir, root: String) {
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .extend([
            reference(0, 5),
            BlobDescriptor::Managed {
                base_id: Some(7),
                uri: "_blobs/shared.blob".into(),
                offset: 5,
                size: 5,
            },
        ])
        .unwrap();
    let mut ds = write_columns(
        dir,
        vec![values.finish().unwrap().into_parts()],
        WriteParams {
            initial_bases: Some(vec![BasePath::new(7, root, None, true)]),
            ..Default::default()
        },
    )
    .await;
    assert_eq!(
        ds.evacuate_blob_packs(Default::default()).await.unwrap(),
        PackEvacuationMetrics::default()
    );
    let metrics = ds.evacuate_blob_packs(force()).await.unwrap();
    assert_eq!(
        (
            metrics.objects_evacuated,
            metrics.estimated_bytes_reclaimed,
            metrics.live_bytes_rewritten
        ),
        (1, 0, 10)
    );
}

#[tokio::test]
async fn nested_base_is_rejected_for_sources_and_pins() {
    let dir = TempStrDir::default();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::Managed {
            base_id: Some(7),
            uri: "_blobs/shared.blob".into(),
            offset: 0,
            size: 5,
        })
        .unwrap();
    let ds = write_columns(
        &dir,
        vec![values.finish().unwrap().into_parts()],
        WriteParams {
            initial_bases: Some(vec![BasePath::new(7, dir.to_string(), None, true)]),
            ..Default::default()
        },
    )
    .await;
    // Model a historical binding that current writers reject.
    let mut table = ds.table_view().to_table();
    Arc::make_mut(&mut table.manifest)
        .base_paths
        .get_mut(&7)
        .unwrap()
        .path = format!("{dir}/nested");
    let mut pinned = PinnedObjects::default();
    let pin_error = pinned_paths(&table, &mut pinned).await.unwrap_err();
    let source_error = stage(
        &table,
        &force(),
        &PinnedObjects::default(),
        &mut CommitArtifacts::new(),
    )
    .await
    .unwrap_err();
    for error in [pin_error, source_error] {
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("nested inside table root"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn deleted_non_target_slot_protects_alias() {
    let dir = TempStrDir::default();
    let mut a = BlobDescriptorArrayBuilder::new("a");
    a.extend([reference(0, 2), reference(2, 8)]).unwrap();
    let mut b = BlobDescriptorArrayBuilder::new("b");
    b.push_null().unwrap();
    b.push(BlobDescriptor::Managed {
        base_id: Some(7),
        uri: "_blobs/shared.blob".into(),
        offset: 2,
        size: 8,
    })
    .unwrap();
    let mut ds = write_columns(
        &dir,
        vec![
            (
                Field::new("id", DataType::Int32, false),
                Arc::new(Int32Array::from(vec![0, 1])),
            ),
            a.finish().unwrap().into_parts(),
            b.finish().unwrap().into_parts(),
        ],
        WriteParams {
            initial_bases: Some(vec![BasePath::new(7, dir.to_string(), None, true)]),
            ..Default::default()
        },
    )
    .await;
    ds.delete("id = 1").await.unwrap();
    assert_eq!(
        ds.evacuate_blob_packs(PackEvacuationOptions {
            columns: vec!["a".into()],
            ..Default::default()
        })
        .await
        .unwrap()
        .objects_evacuated,
        0
    );
    assert_eq!(
        ds.evacuate_blob_packs(Default::default())
            .await
            .unwrap()
            .objects_evacuated,
        1
    );
}

#[rstest]
#[tokio::test]
async fn sibling_blob_producer_liveness(
    #[values(false, true)] separate_base: bool,
    #[values(false, true)] packed_sibling: bool,
) {
    let dir = TempStrDir::default();
    let base = TempStrDir::default();
    let mut a = BlobDescriptorArrayBuilder::new("a");
    a.push_packed(1, BlobRange { offset: 0, size: 2 }).unwrap();
    let mut b = BlobDescriptorArrayBuilder::new("b");
    if packed_sibling {
        b.push_packed(1, BlobRange { offset: 2, size: 2 }).unwrap();
    } else {
        b.push_inline(b"other".as_slice()).unwrap();
    }
    let mut ds = write_columns(
        &dir,
        vec![
            a.finish().unwrap().into_parts(),
            b.finish().unwrap().into_parts(),
        ],
        WriteParams {
            initial_bases: separate_base
                .then(|| vec![BasePath::new(7, base.to_string(), None, false)]),
            ..Default::default()
        },
    )
    .await;
    if separate_base {
        let mut fragments = ds.manifest.fragments.to_vec();
        let file = &mut fragments[0].files[0];
        let src = std::path::Path::new(dir.as_ref())
            .join("data")
            .join(&file.path);
        let dst = std::path::Path::new(base.as_ref()).join(&file.path);
        fs::rename(&src, &dst).unwrap();
        file.base_id = Some(7);
        let overwrite = Operation::Overwrite {
            schema: ds.schema().clone(),
            fragments,
            config_upsert_values: None,
            initial_bases: None,
        };
        let version = ds.version_id();
        ds = CommitBuilder::new(Arc::new(ds))
            .execute(Transaction::new(version, overwrite, None))
            .await
            .unwrap();
    }
    let file = &ds.manifest.fragments[0].files[0];
    let producer_path = file.path.clone();
    assert_eq!(file.fields.len(), 2);
    assert_eq!(file.base_id, separate_base.then_some(7));
    let (store, path) = ds.resolve_data_file_location(file).await.unwrap();
    let sidecar = sidecar_path_for_data_file(&path, 1).unwrap();
    store.put(&sidecar, b"0123456789".as_slice()).await.unwrap();
    let options = PackEvacuationOptions {
        columns: vec!["a".into()],
        ..Default::default()
    };
    assert_eq!(
        ds.evacuate_blob_packs(options.clone())
            .await
            .unwrap()
            .objects_evacuated,
        0
    );
    let metrics = ds.evacuate_blob_packs(Default::default()).await.unwrap();
    if packed_sibling {
        assert_eq!(metrics.objects_evacuated, 1);
        assert_eq!(metrics.live_bytes_rewritten, 4);
        assert!(
            !ds.manifest.fragments[0]
                .files
                .iter()
                .any(|f| f.path == producer_path)
        );
        return;
    }
    assert_eq!(metrics, PackEvacuationMetrics::default());
    assert_eq!(
        ds.evacuate_blob_packs(PackEvacuationOptions {
            force: true,
            ..options
        })
        .await
        .unwrap()
        .live_bytes_rewritten,
        2
    );
}

#[rstest]
#[case::list(false)]
#[case::large_list(true)]
#[tokio::test]
async fn nested_shared_pack_across_fragments(#[case] large: bool) {
    let dir = TempStrDir::default();
    let mut values = BlobDescriptorArrayBuilder::new("item");
    values
        .extend([reference(0, 3), reference(2, 2), reference(1, 3)])
        .unwrap();
    let (field, values) = values.finish().unwrap().into_parts();
    let list: ArrayRef = if large {
        Arc::new(LargeListArray::new(
            Arc::new(field),
            OffsetBuffer::new(vec![0, 2, 3].into()),
            values,
            None,
        ))
    } else {
        Arc::new(ListArray::new(
            Arc::new(field),
            OffsetBuffer::new(vec![0, 2, 3].into()),
            values,
            None,
        ))
    };
    let mut ds = write_columns(
        &dir,
        vec![(Field::new("images", list.data_type().clone(), false), list)],
        WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        },
    )
    .await;
    let metrics = ds.evacuate_blob_packs(Default::default()).await.unwrap();
    assert_eq!(
        (
            metrics.fragments_rewritten,
            metrics.objects_evacuated,
            metrics.live_bytes_rewritten,
            metrics.packs_written
        ),
        (2, 1, 4, 1)
    );
    let ds = Dataset::open(&dir).await.unwrap();
    let mut projection = ds.schema().clone();
    projection.fields = projection
        .fields
        .into_iter()
        .map(|f| BlobHandling::BlobsDescriptions.unload_if_needed(f))
        .collect();
    let mut relocated = None;
    let mut payloads = Vec::new();
    for fragment in ds.get_fragments() {
        let batch = fragment
            .open(&projection, FragReadConfig::default())
            .await
            .unwrap()
            .read_range_as_batch(0..1)
            .await
            .unwrap();
        let children = if large {
            batch["images"].as_list::<i64>().value(0)
        } else {
            batch["images"].as_list::<i32>().value(0)
        };
        for i in 0..children.len() {
            let Some(StoredBlob::Managed {
                uri,
                position,
                size,
                ..
            }) = StoredBlob::parse(children.as_struct(), i).unwrap()
            else {
                panic!("expected Managed list item")
            };
            assert_ne!(uri, "_blobs/shared.blob");
            assert_eq!(relocated.get_or_insert_with(|| uri.to_string()), uri);
            let pack = fs::read(std::path::Path::new(dir.as_ref()).join(uri)).unwrap();
            payloads.push(pack[position as usize..(position + size) as usize].to_vec());
        }
    }
    assert_eq!(
        payloads,
        vec![b"012".to_vec(), b"23".to_vec(), b"123".to_vec()]
    );
}
