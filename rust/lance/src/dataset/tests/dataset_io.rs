// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::Duration;
use std::vec;

use super::dataset_common::{create_file, require_send};
use super::dataset_take_deletions::DelayedDeletionReads;
use super::dataset_versioning::memory_config;
use lance_io::utils::testing::TestObjectStoreProvider;

use crate::dataset::WriteDestination;
use crate::dataset::WriteMode::Overwrite;
use crate::dataset::blob::data_file_key_from_path;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::dataset::schema_evolution::ColumnAlteration;
use crate::dataset::transaction::{DataReplacementGroup, Operation, Transaction};
use crate::dataset::{
    DatasetRuntimeConfig, ReadParams, deep_clone_copy_parallelism,
    parse_deep_clone_stream_concurrency, sample_row_offsets, validate_dataset_root_for_drop,
    write_manifest_file,
};
use crate::session::caches::ManifestKey;
use crate::session::{Session, UnregisteredExternalBlobPolicy};
use crate::utils::test::copy_test_data_to_tmp;
use crate::{BlobArrayBuilder, BlobFieldOptions, Dataset, Error, Result, blob_field_with_options};
use lance_table::format::{DataStorageFormat, ManifestBuildConfig};

use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::write::{CommitBuilder, InsertBuilder, WriteMode, WriteParams};
use arrow::array::as_struct_array;
use arrow::compute::concat_batches;
use arrow_array::RecordBatch;
use arrow_array::RecordBatchReader;
use arrow_array::cast::AsArray;
use arrow_array::{Array, FixedSizeListArray, Int16Array, Int16DictionaryArray, StructArray};
use arrow_array::{
    ArrayRef, BooleanArray, Decimal32Array, Decimal64Array, Decimal128Array, Int8Array,
    Int8DictionaryArray, Int32Array, Int64Array, RecordBatchIterator, StringArray, UInt8Array,
    UInt8DictionaryArray, UInt32Array,
    builder::{MapBuilder, StringBuilder, StringDictionaryBuilder},
    cast::as_string_array,
    types::{Float32Type, Int8Type, Int32Type},
};
use arrow_ord::sort::sort_to_indices;
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, TimeUnit};
use bytes::Bytes;
use futures::stream::BoxStream;
use lance_arrow::bfloat16::{self, BFLOAT16_EXT_NAME};
use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY};
use lance_core::utils::tempfile::{TempStdDir, TempStrDir};
use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
use lance_file::{
    reader::FileReaderOptions,
    version::{ConcreteFileVersion, LanceFileVersion},
    writer::FileWriterOptions,
};
use lance_io::assert_io_eq;
use lance_table::feature_flags;
use lance_table::format::{BasePath, DataFile, DeletionFile, DeletionFileType, Fragment, pb};
use prost::Message;

use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use futures::{StreamExt, TryStreamExt};
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::object_store::{
    ObjectStore, ObjectStoreParams, ObjectStoreProvider, StorageOptionsAccessor,
    StorageOptionsProvider,
};
use lance_io::storage::{
    BackendConfig, BackendWrapper, CopyOptions, Error as OSError, GetOptions, GetResult,
    ListResult, MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend,
};
use lance_io::utils::testing::memory_backend;
use lance_io::utils::tracking_store::IOTracker;
use lance_linalg::distance::MetricType;
use lance_table::io::commit::{ConditionalPutCommitHandler, write_manifest_file_to_path};
use lance_table::io::manifest::read_manifest;
use rand::{SeedableRng, rngs::StdRng};
use roaring::RoaringBitmap;
use rstest::rstest;

#[tokio::test]
async fn store_scoped_file_metadata_is_reused_without_aliasing() {
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};

    let uri = "shared-memory://metadata-cache-primary/table";
    let bases = [
        BasePath::new(
            1,
            "shared-memory://metadata-cache-a/table".into(),
            None,
            true,
        ),
        BasePath::new(
            2,
            "shared-memory://metadata-cache-b/table".into(),
            None,
            true,
        ),
    ];
    let session = Arc::new(Session::default());
    let batch =
        |values: &[i32]| arrow_array::record_batch!(("id", Int32, values.to_vec())).unwrap();
    let initial = batch(&[10]);
    let schema = initial.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema),
        uri,
        Some(WriteParams {
            session: Some(session.clone()),
            initial_bases: Some(bases.to_vec()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for (base, values) in bases.iter().zip([&[20, 21][..], &[30][..]]) {
        let dataset_handle = Arc::new(dataset);
        let mut tx = InsertBuilder::new(dataset_handle.clone())
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                target_bases: Some(vec![base.id]),
                ..Default::default()
            })
            .execute_uncommitted(vec![batch(values)])
            .await
            .unwrap();
        let Operation::Append { fragments } = &mut tx.operation else {
            panic!("expected an append");
        };
        let file = &mut fragments[0].files[0];
        assert_eq!(file.base_id, Some(base.id));
        let (store, path) = ObjectStore::from_uri_and_params(
            session.store_registry(),
            &base.path,
            &ObjectStoreParams::default(),
        )
        .await
        .unwrap();
        let directory = path.join("data");
        store
            .copy(
                &directory.clone().join(file.path.as_str()),
                &directory.join("shared.lance"),
            )
            .await
            .unwrap();
        file.path = "shared.lance".into();
        dataset = CommitBuilder::new(dataset_handle)
            .execute(tx)
            .await
            .unwrap();
    }

    let mut reader = DatasetBuilder::from_uri(uri).with_session(session.clone());
    for base in &bases {
        reader = reader.with_base_store_params(&base.path, ObjectStoreParams::default());
    }
    let dataset = reader.load().await.unwrap();
    let fragments = dataset.get_fragments();
    let read = async |index: usize, expected: &[i32]| {
        let batch = dataset
            .scan()
            .with_fragments(vec![fragments[index].metadata().clone()])
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            expected,
        );
    };
    read(1, &[20, 21]).await;
    read(2, &[30]).await;

    for (index, expected_rows) in [(1, 2), (2, 1)] {
        let fragment = &fragments[index];
        let data_file = &fragment.metadata().files[0];
        let (store, path) = dataset.resolve_data_file_location(data_file).await.unwrap();
        let config = SchedulerConfig::max_bandwidth(&store);
        let scheduler = ScanScheduler::new(store, config);
        let file = scheduler
            .open_file(&path, &data_file.file_size_bytes)
            .await
            .unwrap();
        let metadata = fragment.get_file_metadata(&file).await.unwrap();
        let cached = fragment.get_file_metadata(&file).await.unwrap();
        assert_eq!(metadata.num_rows, expected_rows);
        assert!(Arc::ptr_eq(&metadata, &cached));
    }

    // The spill reader uses a different projection path from ordinary scans.
    // Give its two files the same relative key and different physical layouts.
    let table = dataset.table_view().to_table();
    for (base, expected_ids) in bases.iter().zip([100..102, 300..301]) {
        let ids = lance_table::rowids::RowIdSequence::from(expected_ids.clone());
        let created =
            lance_table::format::RowDatasetVersionSequence::from_uniform_row_count(ids.len(), 1);
        let lineage =
            crate::dataset::rowids::place_carried_row_lineage(&dataset, 0, &ids, &created)
                .await
                .unwrap();
        let mut fragment = Fragment::new(u64::from(base.id));
        fragment.physical_rows = Some(ids.len() as usize);
        lineage.apply(&mut fragment);
        let [file] = fragment.files.as_mut_slice() else {
            panic!("expected one spilled lineage file");
        };
        let (primary, original) = dataset.resolve_data_file_location(file).await.unwrap();
        let (store, root) = ObjectStore::from_uri_and_params(
            session.store_registry(),
            &base.path,
            &ObjectStoreParams::default(),
        )
        .await
        .unwrap();
        let data = primary.read_one_all(&original).await.unwrap();
        file.path = "shared-lineage.lance".into();
        file.base_id = Some(base.id);
        store
            .put(&root.join("data").join(file.path.as_str()), &data)
            .await
            .unwrap();

        let actual = lance_table_runtime::rowids::read_spilled_row_ids(&table, &fragment)
            .await
            .unwrap();
        assert!(actual.iter().eq(expected_ids));
    }
}

pub(super) fn file_object_store_uri(path: &std::path::Path) -> String {
    let path = path.to_str().unwrap().replace('\\', "/");
    let path_prefix = if path.starts_with('/') { "" } else { "/" };
    format!("file-object-store://{path_prefix}{path}")
}

#[tokio::test]
async fn test_file_reader_options_preserve_dataset_defaults() {
    let dir = TempStrDir::default();
    let reader = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(4), BatchCount::from(1));
    let dataset = Dataset::write(
        reader,
        &dir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.file_reader_options().is_none());
    Dataset::write(
        gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(4), BatchCount::from(1)),
        &dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dataset = DatasetBuilder::from_uri(&dir)
        .with_read_params(ReadParams {
            file_reader_options: Some(FileReaderOptions {
                read_chunk_size: 1234,
                batch_size_bytes: Some(4096),
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let mut per_read = dataset.file_reader_options().unwrap().clone();
    per_read.batch_size_bytes = Some(2048);
    assert_eq!(per_read.read_chunk_size, 1234);
    for (snapshot, expected_rows) in [
        (dataset.clone(), 8),
        (dataset.checkout_version(1).await.unwrap(), 4),
    ] {
        let defaults = snapshot.file_reader_options().unwrap();
        assert_eq!(defaults.read_chunk_size, 1234);
        assert_eq!(defaults.batch_size_bytes, Some(4096));
        let batch = snapshot
            .scan()
            .with_file_reader_options(per_read.clone())
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), expected_rows);
        assert_eq!(
            snapshot.file_reader_options().unwrap().batch_size_bytes,
            Some(4096)
        );
    }
}

#[rstest]
#[case::empty("")]
#[case::zero("0")]
#[case::negative("-1")]
#[case::not_a_number("many")]
fn test_parse_deep_clone_stream_concurrency_rejects_invalid_values(#[case] value: &str) {
    let error = parse_deep_clone_stream_concurrency(value).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("LANCE_DEEP_CLONE_STREAM_CONCURRENCY"));
    assert!(message.contains(&format!("{value:?}")));
}

#[test]
fn test_parse_deep_clone_stream_concurrency_accepts_positive_value() {
    assert_eq!(parse_deep_clone_stream_concurrency("17").unwrap(), 17);
}

#[rstest]
#[case::direct_local_copy(64, false, None, 64)]
#[case::streaming_default_cap(64, true, None, 4)]
#[case::streaming_configured_below_cap(2, true, None, 2)]
#[case::streaming_override(64, true, Some(17), 17)]
fn test_deep_clone_copy_parallelism(
    #[case] configured: usize,
    #[case] uses_streaming_copy: bool,
    #[case] stream_override: Option<usize>,
    #[case] expected: usize,
) {
    assert_eq!(
        deep_clone_copy_parallelism(configured, uses_streaming_copy, stream_override),
        expected
    );
}

#[tokio::test]
async fn test_truncate_table() {
    let tmpdir = tempfile::tempdir().unwrap();
    let path = tmpdir.path();
    create_file(path, WriteMode::Create, LanceFileVersion::V2_2).await;

    let uri = path.to_str().unwrap();
    let mut ds = Dataset::open(uri).await.unwrap();
    let rows_before = ds.count_rows(None).await.unwrap();
    assert!(rows_before > 0);

    ds.truncate_table().await.unwrap();

    let rows_after = ds.count_rows(None).await.unwrap();
    assert_eq!(rows_after, 0);
    assert_eq!(ds.count_fragments(), 0);

    let expected_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("i", DataType::Int32, false),
        ArrowField::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Utf8)),
            false,
        ),
    ]));
    let actual_schema = ArrowSchema::from(ds.schema());
    assert_eq!(&actual_schema, expected_schema.as_ref());
}

async fn drain_scan(dataset: &Dataset) {
    dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
}

#[tokio::test]
async fn test_with_object_store_clone_preserves_shared_state_and_overrides_store_binding() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let uri = test_dir.to_str().unwrap();
    let dataset = Dataset::open(uri).await.unwrap();

    let io_tracker = Arc::new(IOTracker::default());
    let store_params = ObjectStoreParams {
        backend_wrappers: vec![io_tracker],
        ..Default::default()
    };
    let (wrapped_store, _) = ObjectStore::from_uri_and_params(
        dataset.session().store_registry(),
        dataset.uri(),
        &store_params,
    )
    .await
    .unwrap();
    let wrapped_dataset = dataset.with_object_store(wrapped_store, Some(store_params));
    assert!(Arc::ptr_eq(&dataset.session(), &wrapped_dataset.session()));
    assert!(
        !dataset
            .table_state
            .object_store
            .same_backend(&wrapped_dataset.table_state.object_store)
    );
}

#[tokio::test]
async fn test_with_object_store_enables_isolated_per_request_io_tracking() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let uri = test_dir.to_str().unwrap();
    let dataset = Dataset::open(uri).await.unwrap();

    let tracker_a = Arc::new(IOTracker::default());
    let store_params_a = ObjectStoreParams {
        backend_wrappers: vec![tracker_a.clone()],
        ..Default::default()
    };
    let (wrapped_store_a, _) = ObjectStore::from_uri_and_params(
        dataset.session().store_registry(),
        dataset.uri(),
        &store_params_a,
    )
    .await
    .unwrap();
    let wrapped_a = dataset.with_object_store(wrapped_store_a, Some(store_params_a));

    let tracker_b = Arc::new(IOTracker::default());
    let store_params_b = ObjectStoreParams {
        backend_wrappers: vec![tracker_b.clone()],
        ..Default::default()
    };
    let (wrapped_store_b, _) = ObjectStore::from_uri_and_params(
        dataset.session().store_registry(),
        dataset.uri(),
        &store_params_b,
    )
    .await
    .unwrap();
    let wrapped_b = dataset.with_object_store(wrapped_store_b, Some(store_params_b));

    let _ = tracker_a.incremental_stats(); // reset
    let _ = tracker_b.incremental_stats(); // reset

    // Request A uses only wrapper A.
    drain_scan(&wrapped_a).await;
    assert!(tracker_a.incremental_stats().read_iops > 0);
    assert_eq!(tracker_b.incremental_stats().read_iops, 0);

    // Request B uses only wrapper B.
    drain_scan(&wrapped_b).await;
    assert_eq!(tracker_a.incremental_stats().read_iops, 0);
    assert!(tracker_b.incremental_stats().read_iops > 0);

    // Base dataset does not use request-specific wrappers.
    drain_scan(&dataset).await;
    assert_eq!(tracker_a.incremental_stats().read_iops, 0);
    assert_eq!(tracker_b.incremental_stats().read_iops, 0);
}

#[tokio::test]
async fn test_with_object_store_wrappers_wraps_primary_store() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let uri = test_dir.to_str().unwrap();
    let dataset = Dataset::open(uri).await.unwrap();

    let tracker = Arc::new(IOTracker::default());
    let wrapped =
        dataset.with_object_store_wrappers(vec![tracker.clone() as Arc<dyn BackendWrapper>]);

    let _ = tracker.incremental_stats();
    drain_scan(&wrapped).await;
    assert!(tracker.incremental_stats().read_iops > 0);
}

#[tokio::test]
async fn test_with_object_store_wrappers_wraps_base_store_params() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let uri = test_dir.to_str().unwrap();
    let dataset = Arc::new(Dataset::open(uri).await.unwrap());

    let base_dir = tempfile::tempdir().unwrap();
    let base_uri = file_object_store_uri(base_dir.path());
    let base = BasePath::new(1, base_uri, Some("base".to_string()), true);
    dataset.add_bases(vec![base.clone()], None).await.unwrap();

    let existing_tracker = Arc::new(IOTracker::default());
    let base_store_params = ObjectStoreParams {
        backend_wrappers: vec![existing_tracker.clone()],
        ..Default::default()
    };
    let dataset = DatasetBuilder::from_uri(uri)
        .with_base_store_params(&base.path, base_store_params)
        .load()
        .await
        .unwrap();

    let request_tracker = Arc::new(IOTracker::default());
    let wrapped = dataset
        .with_object_store_wrappers(vec![request_tracker.clone() as Arc<dyn BackendWrapper>]);
    let base_store = wrapped.object_store(Some(1)).await.unwrap();
    let base_location = base
        .extract_path(wrapped.session().store_registry())
        .unwrap()
        .join("data")
        .join("probe.lance");

    base_store.put(&base_location, b"hello").await.unwrap();
    let _ = existing_tracker.incremental_stats();
    let _ = request_tracker.incremental_stats();

    base_store.read_range(&base_location, 0..1).await.unwrap();

    assert!(existing_tracker.incremental_stats().read_iops > 0);
    assert!(request_tracker.incremental_stats().read_iops > 0);
}

#[tokio::test]
async fn test_store_params_for_base_resolves_base_scoped_options() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let uri = test_dir.to_str().unwrap();
    let dataset = Arc::new(Dataset::open(uri).await.unwrap());

    let base_dir = tempfile::tempdir().unwrap();
    let base_uri = file_object_store_uri(base_dir.path());
    let base = BasePath::new(1, base_uri, Some("base".to_string()), true);
    dataset.add_bases(vec![base.clone()], None).await.unwrap();

    // Reopen with a single flat storage options map carrying base-scoped
    // entries (`base_<id>.<key>`) next to shared defaults.
    let dataset = DatasetBuilder::from_uri(uri)
        .with_storage_options(HashMap::from([
            ("shared_option".to_string(), "shared".to_string()),
            (
                "base_1.scoped_option".to_string(),
                "base1-value".to_string(),
            ),
        ]))
        .load()
        .await
        .unwrap();

    // Scoped options resolve for reads without creating an explicit binding.
    assert!(dataset.base_storage_options().is_empty());

    // The registered base resolves the scoped entry on top of shared defaults.
    let base_path = dataset.manifest.base_paths.get(&1).unwrap().clone();
    let params = dataset.store_params_for_base(Some(&base_path));
    assert_eq!(
        params.storage_options().unwrap(),
        &HashMap::from([
            ("shared_option".to_string(), "shared".to_string()),
            ("scoped_option".to_string(), "base1-value".to_string()),
        ])
    );

    // The default scope keeps only the shared defaults.
    let params = dataset.store_params_for_base(None);
    assert_eq!(
        params.storage_options().unwrap(),
        &HashMap::from([("shared_option".to_string(), "shared".to_string())])
    );

    // The base store resolved from scoped options is usable end to end.
    let base_store = dataset.object_store(Some(1)).await.unwrap();
    let probe = base
        .extract_path(dataset.session().store_registry())
        .unwrap()
        .join("data")
        .join("probe.lance");
    base_store.put(&probe, b"hello").await.unwrap();
    let read = base_store.read_range(&probe, 0..5).await.unwrap();
    assert_eq!(read.as_ref(), b"hello");
}

#[tokio::test]
async fn test_with_object_store_wrappers_wraps_refs_store() {
    let test_dir = tempfile::tempdir().unwrap();
    let uri = file_object_store_uri(test_dir.path());
    let batch = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(2))
        .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .tags()
        .create("v1", dataset.manifest().version)
        .await
        .unwrap();

    let tracker = Arc::new(IOTracker::default());
    let wrapped =
        dataset.with_object_store_wrappers(vec![tracker.clone() as Arc<dyn BackendWrapper>]);

    let _ = tracker.incremental_stats();
    wrapped.tags().get("v1").await.unwrap();
    assert!(tracker.incremental_stats().read_iops > 0);
}

#[tokio::test]
async fn test_create_data_file_uses_base_object_store() {
    let primary_dir = tempfile::tempdir().unwrap();
    let source_dir = tempfile::tempdir().unwrap();
    let primary_uri = file_object_store_uri(primary_dir.path());
    let source_uri = file_object_store_uri(source_dir.path());

    let source_batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(8))
        .unwrap();
    let source = Dataset::write(
        RecordBatchIterator::new(vec![Ok(source_batch.clone())], source_batch.schema()),
        &source_uri,
        None,
    )
    .await
    .unwrap();
    let primary = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(source_batch.clone())], source_batch.schema()),
            &primary_uri,
            None,
        )
        .await
        .unwrap(),
    );

    let base = BasePath::new(1, source_uri.clone(), Some("source".to_string()), true);
    primary.add_bases(vec![base.clone()], None).await.unwrap();

    let tracker = Arc::new(IOTracker::default());
    let dataset = DatasetBuilder::from_uri(&primary_uri)
        .with_base_store_params(
            &base.path,
            ObjectStoreParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            },
        )
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let source_file = &source.manifest().fragments[0].files[0];

    let _ = tracker.incremental_stats();
    let data_file = dataset
        .create_data_file(&source_file.path, Some(base.id))
        .await
        .unwrap();

    assert_eq!(data_file.base_id, Some(base.id));
    assert!(tracker.incremental_stats().read_iops > 0);
}

#[tokio::test]
async fn test_native_data_file_path_scan_and_cleanup() {
    check_data_file_path_scan_and_cleanup(memory_config().await, false).await;
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn test_opendal_data_file_path_scan_and_cleanup() {
    check_data_file_path_scan_and_cleanup(ObjectStore::opendal_memory_backend_for_test(), true)
        .await;
}

async fn check_data_file_path_scan_and_cleanup(config: BackendConfig, opendal: bool) {
    let session = Arc::new(Session::default());
    session
        .store_registry()
        .insert("memory", Arc::new(TestObjectStoreProvider(config)));
    let uri = "memory:///table";
    let input = arrow_array::record_batch!(("id", Int32, [0, 1])).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(input.clone())], input.schema()),
        uri,
        Some(WriteParams {
            session: Some(session.clone()),
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let store = dataset.table_state.object_store.clone();
    let nested = Path::parse("table/data/shard/part.lance").unwrap();
    let flat = if opendal {
        Path::parse("table/data/shard%252Fpart.lance").unwrap()
    } else {
        Path::parse("table/data/shard%2Fpart.lance").unwrap()
    };
    for (path, value) in [(&nested, 11), (&flat, 22)] {
        let batch = arrow_array::record_batch!(("id", Int32, [value])).unwrap();
        let mut writer = lance_file::versions::v2_2::create_writer(
            store.create(path).await.unwrap(),
            dataset.schema().clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();
    }
    let sidecar = Path::from("table/data/part/00000000000000000000000000000000.blob");
    store.put(&sidecar, b"sidecar contents").await.unwrap();
    let (live, orphan, value) = if opendal {
        (&nested, &flat, 11)
    } else {
        (&flat, &nested, 22)
    };
    let file = dataset
        .create_data_file("shard/part.lance", None)
        .await
        .unwrap();
    assert_eq!(file.path, "shard/part.lance");
    assert_eq!(
        dataset.resolve_data_file_location(&file).await.unwrap().1,
        *live
    );
    let read_version = dataset.version_id();
    CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::DataReplacement {
                replacements: vec![DataReplacementGroup(0, file)],
                data_change: true,
            },
            None,
        ))
        .await
        .unwrap();
    let mut dataset = DatasetBuilder::from_uri(uri)
        .with_session(session)
        .load()
        .await
        .unwrap();
    let expected = arrow_array::record_batch!(("id", Int32, [value, 1])).unwrap();
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
    dataset
        .cleanup_old_versions(chrono::TimeDelta::zero(), Some(true), None)
        .await
        .unwrap();
    assert!(store.exists(live).await.unwrap());
    assert!(!store.exists(orphan).await.unwrap());
    assert!(store.exists(&sidecar).await.unwrap());
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);

    let version = dataset.version_id();
    let cloned = dataset
        .deep_clone("memory:///clone", version, None)
        .await
        .unwrap();
    assert_eq!(cloned.scan().try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn test_create_data_file_rejects_nested_schema_mismatch() {
    let dataset_uri = format!(
        "memory://test_create_data_file_rejects_nested_schema_mismatch/{}",
        uuid::Uuid::new_v4()
    );

    let dataset_struct_fields = vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ];
    let dataset_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        DataType::Struct(dataset_struct_fields.clone().into()),
        true,
    )]));
    let dataset_struct = StructArray::try_new(
        dataset_struct_fields.clone().into(),
        vec![
            Arc::new(Int32Array::from(vec![1])) as ArrayRef,
            Arc::new(Int32Array::from(vec![2])) as ArrayRef,
        ],
        None,
    )
    .unwrap();
    let dataset_batch =
        RecordBatch::try_new(dataset_schema.clone(), vec![Arc::new(dataset_struct)]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(dataset_batch)], dataset_schema),
        &dataset_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    async fn write_replacement_file(
        dataset: &Dataset,
        file_name: &str,
        struct_fields: Vec<ArrowField>,
    ) {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(struct_fields.clone().into()),
            true,
        )]));
        let values = struct_fields
            .iter()
            .enumerate()
            .map(|(idx, _)| Arc::new(Int32Array::from(vec![idx as i32])) as ArrayRef)
            .collect::<Vec<_>>();
        let struct_array = StructArray::try_new(struct_fields.into(), values, None).unwrap();
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(struct_array) as ArrayRef]).unwrap();

        let object_writer = dataset
            .table_state
            .object_store
            .create(&dataset.data_dir().join(file_name))
            .await
            .unwrap();
        let mut writer = lance_file::versions::v2_2::create_writer(
            object_writer,
            crate::datatypes::Schema::try_from(schema.as_ref()).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();
    }

    write_replacement_file(
        &dataset,
        "nested_reordered.lance",
        vec![
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("a", DataType::Int32, true),
        ],
    )
    .await;
    let err = dataset
        .create_data_file("nested_reordered.lance", None)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("Schema mismatch"),
        "unexpected error: {err}"
    );

    write_replacement_file(
        &dataset,
        "nested_unknown.lance",
        vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("y", DataType::Int32, true),
        ],
    )
    .await;
    let err = dataset
        .create_data_file("nested_unknown.lance", None)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("Schema mismatch"),
        "unexpected error: {err}"
    );
}

/// A replacement file must store each column's values as the dataset field's
/// type: reads decode it as the dataset type, so `x: double` under `x: int64`
/// returns the doubles' bit patterns. Nullability, list offset width and the
/// name of a timestamp's time zone may differ.
#[rstest::rstest]
#[case::same_width(DataType::Int64, DataType::Float64, false)]
#[case::narrower(DataType::Int64, DataType::Int32, false)]
#[case::wider_string(DataType::Utf8, DataType::LargeUtf8, false)]
#[case::other_timestamp_unit(
    DataType::Timestamp(TimeUnit::Microsecond, None),
    DataType::Timestamp(TimeUnit::Millisecond, None),
    false
)]
#[case::list_item(
    DataType::LargeList(Arc::new(ArrowField::new("item", DataType::Float32, true))),
    DataType::List(Arc::new(ArrowField::new("item", DataType::Float64, true))),
    false
)]
#[case::timestamp_gains_time_zone(
    DataType::Timestamp(TimeUnit::Microsecond, Some("Asia/Shanghai".into())),
    DataType::Timestamp(TimeUnit::Microsecond, None),
    false
)]
#[case::same_type(DataType::Int64, DataType::Int64, true)]
#[case::list_offset_width(
    DataType::LargeList(Arc::new(ArrowField::new("item", DataType::Float32, true))),
    DataType::List(Arc::new(ArrowField::new("item", DataType::Float32, true))),
    true
)]
#[case::timestamp_time_zone(
    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
    DataType::Timestamp(TimeUnit::Microsecond, Some("+00:00".into())),
    true
)]
#[tokio::test]
async fn test_create_data_file_checks_column_types(
    #[case] dataset_type: DataType,
    #[case] file_type: DataType,
    #[case] accepted: bool,
) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int64, false),
        ArrowField::new("x", dataset_type.clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef,
            column_of(&dataset_type, &[10, 11, 12]),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // A non-nullable column under the dataset's nullable `x` is still allowed.
    let file_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "x", file_type, false,
    )]));
    let values = column_of(file_schema.field(0).data_type(), &[20, 21, 22]);
    let file_batch = RecordBatch::try_new(file_schema.clone(), vec![values]).unwrap();
    let object_writer = dataset
        .table_state
        .object_store
        .create(&dataset.data_dir().join("x.lance"))
        .await
        .unwrap();
    let mut writer = lance_file::versions::v2_2::create_writer(
        object_writer,
        crate::datatypes::Schema::try_from(file_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    writer.write_batch(&file_batch).await.unwrap();
    writer.finish().await.unwrap();

    let result = dataset.create_data_file("x.lance", None).await;
    if accepted {
        // The accepted file reads back as its own values, in the dataset type.
        let data_file = result.unwrap();
        let read_version = dataset.version().version;
        let dataset = Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset)),
            Operation::DataReplacement {
                replacements: vec![crate::dataset::transaction::DataReplacementGroup(
                    0, data_file,
                )],
                data_change: true,
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();
        let batch = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["x"].as_ref(),
            column_of(&dataset_type, &[20, 21, 22]).as_ref()
        );
    } else {
        let err = result.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains("Schema mismatch: field 'x"),
            "{err}"
        );
    }

    fn column_of(data_type: &DataType, values: &[i64]) -> ArrayRef {
        let values: ArrayRef = Arc::new(Int64Array::from(values.to_vec()));
        match data_type {
            DataType::List(item) | DataType::LargeList(item) => {
                let items = arrow::compute::cast(&values, item.data_type()).unwrap();
                let offsets = arrow_buffer::OffsetBuffer::from_lengths(vec![1; values.len()]);
                if matches!(data_type, DataType::List(_)) {
                    Arc::new(arrow_array::ListArray::new(
                        item.clone(),
                        offsets,
                        items,
                        None,
                    ))
                } else {
                    let offsets =
                        arrow_buffer::OffsetBuffer::<i64>::from_lengths(vec![1; values.len()]);
                    Arc::new(arrow_array::LargeListArray::new(
                        item.clone(),
                        offsets,
                        items,
                        None,
                    ))
                }
            }
            _ => arrow::compute::cast(&values, data_type).unwrap(),
        }
    }
}

async fn write_multi_fragment_source(uri: &str) -> Dataset {
    let batch = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(64))
        .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            max_rows_per_file: 8,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn tag_and_shallow_clone(source: &mut Dataset, clone_uri: &str) -> Dataset {
    source
        .tags()
        .create("to_clone", source.version().version)
        .await
        .unwrap();
    source
        .shallow_clone(clone_uri, "to_clone", None)
        .await
        .unwrap()
}

fn registry_attempts(dataset: &Dataset) -> u64 {
    let stats = dataset.session.store_registry().stats();
    stats.hits + stats.misses
}

#[derive(Debug, Default)]
struct CountingBackendWrapper {
    wraps: AtomicUsize,
}

impl BackendWrapper for CountingBackendWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        self.wraps.fetch_add(1, Ordering::Relaxed);
        original
    }
}

impl CountingBackendWrapper {
    fn wraps(&self) -> usize {
        self.wraps.load(Ordering::Relaxed)
    }
}

fn first_base_id(dataset: &Dataset) -> u32 {
    dataset.get_fragments()[0].metadata().files[0]
        .base_id
        .expect("shallow clone data files must reference the source base")
}

#[tokio::test]
async fn test_shallow_clone_base_artifacts_use_base_object_store() {
    let source_dir = tempfile::tempdir().unwrap();
    let clone_dir = tempfile::tempdir().unwrap();
    let source_uri = file_object_store_uri(source_dir.path());
    let clone_uri = file_object_store_uri(clone_dir.path());

    let mut source = write_multi_fragment_source(&source_uri).await;
    source
        .create_index(
            &["id"],
            IndexType::Scalar,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    source.delete("id < 4").await.unwrap();
    let cloned = tag_and_shallow_clone(&mut source, &clone_uri).await;
    let base = cloned
        .manifest()
        .base_paths
        .values()
        .next()
        .unwrap()
        .clone();
    let tracker = Arc::new(IOTracker::default());
    let cloned = DatasetBuilder::from_uri(&clone_uri)
        .with_base_store_params(
            &base.path,
            ObjectStoreParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            },
        )
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();

    let fragment = cloned
        .get_fragments()
        .into_iter()
        .find(|fragment| fragment.metadata().deletion_file.is_some())
        .unwrap();
    assert_eq!(
        fragment.metadata().deletion_file.as_ref().unwrap().base_id,
        Some(base.id)
    );

    let _ = tracker.incremental_stats();
    fragment.get_deletion_vector().await.unwrap().unwrap();
    assert!(tracker.incremental_stats().read_iops > 0);

    let indices = cloned.load_indices().await.unwrap();
    assert_eq!(indices[0].base_id, Some(base.id));

    let _ = tracker.incremental_stats();
    cloned.index_statistics("id_idx").await.unwrap();
    assert!(tracker.incremental_stats().read_iops > 0);
}

/// A prefiltered vector search builds the deletion mask and runs the filter
/// scan concurrently, and both load the deletion vector of every fragment. On a
/// cold metadata cache the two loads of the same file must share one read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_cold_prefiltered_vector_search_reads_each_deletion_file_once() {
    let dir = tempfile::tempdir().unwrap();
    let uri = file_object_store_uri(dir.path());
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(16)))
        .into_reader_rows(RowCount::from(800), BatchCount::from(1));
    let mut dataset = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            max_rows_per_file: 100,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
        )
        .await
        .unwrap();
    dataset.delete("id % 10 = 0").await.unwrap();
    let deletion_files = dataset
        .get_fragments()
        .iter()
        .filter(|fragment| fragment.metadata().deletion_file.is_some())
        .count();
    assert_eq!(deletion_files, 8);

    // Re-open with a fresh session (cold metadata cache) on a store that counts
    // and delays deletion-file reads.
    let deletion_reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(25)));
    let dataset = DatasetBuilder::from_uri(&uri)
        .with_store_params(ObjectStoreParams {
            backend_wrappers: vec![deletion_reads.clone()],
            ..Default::default()
        })
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    assert_eq!(deletion_reads.reads(), 0);

    let query = arrow_array::Float32Array::from(vec![0.5f32; 16]);
    let results = dataset
        .scan()
        .nearest("vec", &query, 10)
        .unwrap()
        .filter("id > 5")
        .unwrap()
        .prefilter(true)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(results.num_rows(), 10);
    assert_eq!(deletion_reads.reads(), deletion_files);
}

#[tokio::test]
async fn test_shallow_clone_reuses_base_object_store() {
    let source_dir = tempfile::tempdir().unwrap();
    let clone_dir = tempfile::tempdir().unwrap();
    let source_uri = file_object_store_uri(source_dir.path());
    let clone_uri = file_object_store_uri(clone_dir.path());

    let mut source = write_multi_fragment_source(&source_uri).await;
    let cloned = tag_and_shallow_clone(&mut source, &clone_uri).await;
    let base_id = first_base_id(&cloned);

    let first = cloned.object_store(Some(base_id)).await.unwrap();
    let second = cloned.object_store(Some(base_id)).await.unwrap();
    assert!(
        Arc::ptr_eq(&first, &second),
        "repeated lookups must reuse the cached base object store"
    );

    let third = cloned.clone().object_store(Some(base_id)).await.unwrap();
    assert!(
        Arc::ptr_eq(&first, &third),
        "dataset clones must share the base object store cache"
    );

    let tracker = Arc::new(IOTracker::default());
    let wrapped =
        cloned.with_object_store_wrappers(vec![tracker.clone() as Arc<dyn BackendWrapper>]);
    let wrapped_store = wrapped.object_store(Some(base_id)).await.unwrap();
    assert!(
        !Arc::ptr_eq(&first, &wrapped_store),
        "the wrapped clone must not serve the undecorated store"
    );
    let _ = tracker.incremental_stats();
    wrapped.scan().try_into_batch().await.unwrap();
    assert!(
        tracker.incremental_stats().read_iops > 0,
        "reads on the wrapped clone must go through the wrapper"
    );

    let fresh = DatasetBuilder::from_uri(&clone_uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    let attempts_before = registry_attempts(&fresh);
    let stores = futures::future::try_join_all((0..8).map(|_| fresh.object_store(Some(base_id))))
        .await
        .unwrap();
    assert!(
        stores.iter().all(|store| Arc::ptr_eq(store, &stores[0])),
        "concurrent resolutions must share one store"
    );
    assert_eq!(
        registry_attempts(&fresh) - attempts_before,
        1,
        "concurrent resolutions must resolve the store exactly once"
    );

    // A caller can derive wrapper-scoped datasets by applying the same shared
    // wrapper to a cached dataset. Each derived dataset must retain one base
    // store for its own lifetime without sharing it with another scope.
    let shared_wrapper = Arc::new(CountingBackendWrapper::default());
    let scope_a =
        fresh.with_object_store_wrappers([shared_wrapper.clone() as Arc<dyn BackendWrapper>]);
    let scope_b =
        fresh.with_object_store_wrappers([shared_wrapper.clone() as Arc<dyn BackendWrapper>]);
    let wraps_before = shared_wrapper.wraps();
    let attempts_before = registry_attempts(&fresh);

    let scope_a_first = scope_a.object_store(Some(base_id)).await.unwrap();
    let scope_a_second = scope_a.object_store(Some(base_id)).await.unwrap();
    assert!(
        Arc::ptr_eq(&scope_a_first, &scope_a_second),
        "one wrapper scope must reuse its resolved base store"
    );

    let scope_b_first = scope_b.object_store(Some(base_id)).await.unwrap();
    let scope_b_second = scope_b.object_store(Some(base_id)).await.unwrap();
    assert!(
        Arc::ptr_eq(&scope_b_first, &scope_b_second),
        "one wrapper scope must reuse its resolved base store"
    );
    assert!(
        !Arc::ptr_eq(&scope_a_first, &scope_b_first),
        "separate wrapper scopes must not share a stateful base store"
    );
    assert!(
        !scope_a_first.same_backend(&scope_b_first),
        "separate wrapper scopes must not share provider-local layers"
    );
    assert_eq!(
        registry_attempts(&fresh) - attempts_before,
        0,
        "wrapper-scoped base stores must bypass the global registry cache"
    );
    assert_eq!(
        shared_wrapper.wraps() - wraps_before,
        2,
        "each wrapper scope must build its base store exactly once"
    );

    let read = cloned.scan().try_into_batch().await.unwrap();
    assert_eq!(read.num_rows(), 64);
}

#[tokio::test]
async fn test_base_files_share_one_scheduler_per_scan() {
    use crate::dataset::fragment::{BaseSchedulers, FragReadConfig};
    use futures::StreamExt;

    // A shallow clone whose data files all reference the source base.
    let source_dir = tempfile::tempdir().unwrap();
    let clone_dir = tempfile::tempdir().unwrap();
    let source_uri = file_object_store_uri(source_dir.path());
    let clone_uri = file_object_store_uri(clone_dir.path());

    let mut source = write_multi_fragment_source(&source_uri).await;
    let cloned = tag_and_shallow_clone(&mut source, &clone_uri).await;
    let fragments = cloned.get_fragments();
    assert!(
        fragments.len() > 1,
        "need multiple base fragments to exercise sharing"
    );
    assert!(
        fragments
            .iter()
            .all(|f| f.metadata().files.iter().all(|df| df.base_id.is_some())),
        "shallow clone data files must reference the source base"
    );

    // Open every base fragment through one shared cache, as a scan does.
    let cache = BaseSchedulers::new(4 * 1024 * 1024);
    let projection = cloned.schema().clone();
    for fragment in &fragments {
        let read_config = FragReadConfig::default().with_base_schedulers(cache.clone());
        let reader = fragment.open(&projection, read_config).await.unwrap();
        // Drive the read so the base file is actually opened and its scheduler
        // resolved through the cache.
        reader
            .read_all(1024)
            .await
            .unwrap()
            .buffered(1)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
    }

    // Every fragment shares the source base, so opening all of them built
    // exactly one scheduler. Reverting the open_current_file_reader change
    // (a fresh scheduler per file) leaves the cache empty and fails this.
    assert_eq!(
        cache.num_cached_bases(),
        1,
        "all files of one base must share a single scheduler"
    );
}

#[rstest]
#[case::dataset_defaults(false)]
#[case::source_bindings(true)]
#[tokio::test]
async fn test_base_object_store_cache_invalidation(#[case] has_source_bindings: bool) {
    let source_dir = tempfile::tempdir().unwrap();
    let clone_dir = tempfile::tempdir().unwrap();
    let extra_dir = tempfile::tempdir().unwrap();
    let source_uri = file_object_store_uri(source_dir.path());
    let clone_uri = file_object_store_uri(clone_dir.path());

    let mut source = write_multi_fragment_source(&source_uri).await;
    let cloned = tag_and_shallow_clone(&mut source, &clone_uri).await;
    // Reopening without runtime source bindings exercises dataset-level fallback params.
    let mut cloned = if has_source_bindings {
        cloned
    } else {
        DatasetBuilder::from_uri(&clone_uri)
            .with_session(cloned.session.clone())
            .load()
            .await
            .unwrap()
    };
    let base_id = first_base_id(&cloned);
    let store = cloned.object_store(Some(base_id)).await.unwrap();

    let rebound = cloned.with_object_store(
        cloned.table_state.object_store.clone(),
        Some(ObjectStoreParams {
            block_size: Some(32 * 1024),
            ..Default::default()
        }),
    );
    let attempts_before = registry_attempts(&rebound);
    let rebound_store = rebound.object_store(Some(base_id)).await.unwrap();
    assert_eq!(
        registry_attempts(&rebound) - attempts_before,
        1,
        "changed store params must invalidate the dataset's base store cache"
    );
    assert_eq!(
        Arc::ptr_eq(&store, &rebound_store),
        has_source_bindings,
        "explicit source bindings must take precedence over changed dataset defaults"
    );
    assert_eq!(
        rebound_store.block_size(),
        if has_source_bindings {
            store.block_size()
        } else {
            32 * 1024
        }
    );

    cloned.delete("id = 0").await.unwrap();
    let attempts_before = registry_attempts(&cloned);
    let retained = cloned.object_store(Some(base_id)).await.unwrap();
    assert!(
        Arc::ptr_eq(&store, &retained),
        "commits that keep base_paths must keep the cache"
    );
    assert_eq!(
        registry_attempts(&cloned) - attempts_before,
        0,
        "commits that keep base_paths must not re-resolve the store"
    );

    let with_extra = Arc::new(cloned)
        .add_bases(
            vec![lance_table::format::BasePath::new(
                0,
                file_object_store_uri(extra_dir.path()),
                Some("extra".to_string()),
                true,
            )],
            None,
        )
        .await
        .unwrap();
    let attempts_before = registry_attempts(&with_extra);
    with_extra.object_store(Some(base_id)).await.unwrap();
    assert_eq!(
        registry_attempts(&with_extra) - attempts_before,
        1,
        "base_paths changes must reset the cache and re-resolve the store"
    );
}

#[cfg(feature = "azure")]
#[tokio::test]
async fn test_object_store_uses_runtime_base_store_params() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let uri = test_dir.to_str().unwrap();
    let dataset = Arc::new(Dataset::open(uri).await.unwrap());

    let base_a = BasePath::new(
        1,
        "az://container/path-a".to_string(),
        Some("base-a".to_string()),
        true,
    );
    let base_b = BasePath::new(
        2,
        "az://container/path-b".to_string(),
        Some("base-b".to_string()),
        true,
    );
    dataset
        .add_bases(vec![base_a.clone(), base_b.clone()], None)
        .await
        .unwrap();

    let base_a_store_params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("account_name".to_string(), "account-a".to_string()),
                ("account_key".to_string(), "dGVzdA==".to_string()),
            ]),
        ))),
        ..Default::default()
    };
    let default_store_params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("account_name".to_string(), "account-b".to_string()),
                ("account_key".to_string(), "dGVzdA==".to_string()),
            ]),
        ))),
        ..Default::default()
    };

    let dataset = DatasetBuilder::from_uri(uri)
        .with_base_store_params(&base_b.path, default_store_params)
        .with_base_store_params(&base_a.path, base_a_store_params)
        .load()
        .await
        .unwrap();

    let store_a = dataset.object_store(Some(1)).await.unwrap();
    let store_a_again = dataset.object_store(Some(1)).await.unwrap();
    let store_b = dataset.object_store(Some(2)).await.unwrap();

    assert!(Arc::ptr_eq(&store_a, &store_a_again));
    assert!(!Arc::ptr_eq(&store_a, &store_b));
    assert_eq!(store_a.store_prefix, "az$container@account-a");
    assert_eq!(store_b.store_prefix, "az$container@account-b");
}

#[rstest]
#[lance_test_macros::test(tokio::test)]
async fn test_create_dataset(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // Appending / Overwriting a dataset that does not exist is treated as Create
    for mode in [WriteMode::Create, WriteMode::Append, Overwrite] {
        let test_dir = TempStdDir::default();
        create_file(&test_dir, mode, data_storage_version).await
    }
}

#[rstest]
#[lance_test_macros::test(tokio::test)]
async fn test_create_and_fill_empty_dataset(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let i32_array: ArrayRef = Arc::new(Int32Array::new(vec![].into(), None));
    let batch = RecordBatch::try_from_iter(vec![("i", i32_array)]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());
    // check schema of reader and original is same
    assert_eq!(schema.as_ref(), reader.schema().as_ref());
    let result = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // check dataset empty
    assert_eq!(result.count_rows(None).await.unwrap(), 0);
    // Since the dataset is empty, will return None.
    assert_eq!(result.manifest.max_fragment_id(), None);

    // append rows to dataset
    let mut write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    // We should be able to append even if the metadata doesn't exactly match.
    let schema_with_meta = Arc::new(
        schema
            .as_ref()
            .clone()
            .with_metadata(HashMap::from([("key".to_string(), "value".to_string())])),
    );
    let batches = vec![
        RecordBatch::try_new(
            schema_with_meta,
            vec![Arc::new(Int32Array::from_iter_values(0..10))],
        )
        .unwrap(),
    ];
    write_params.mode = WriteMode::Append;
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();

    let expected_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..10))],
    )
    .unwrap();

    // get actual dataset
    let actual_ds = Dataset::open(&test_uri).await.unwrap();
    // confirm schema is same
    let actual_schema = ArrowSchema::from(actual_ds.schema());
    assert_eq!(&actual_schema, schema.as_ref());
    // check num rows is 10
    assert_eq!(actual_ds.count_rows(None).await.unwrap(), 10);
    // Max fragment id is still 0 since we only have 1 fragment.
    assert_eq!(actual_ds.manifest.max_fragment_id(), Some(0));
    // check expected batch is correct
    let actual_batches = actual_ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    // sort
    let actual_batch = concat_batches(&schema, &actual_batches).unwrap();
    let idx_arr = actual_batch.column_by_name("i").unwrap();
    let sorted_indices = sort_to_indices(idx_arr, None, None).unwrap();
    let struct_arr: StructArray = actual_batch.into();
    let sorted_arr = arrow_select::take::take(&struct_arr, &sorted_indices, None).unwrap();
    let expected_struct_arr: StructArray = expected_batch.into();
    assert_eq!(&expected_struct_arr, as_struct_array(sorted_arr.as_ref()));
}

#[tokio::test]
async fn test_scan_constant_boolean_inline_value_v2_2() {
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "flag",
        DataType::Boolean,
        false,
    )]));

    let rows = 1024usize;
    let flags: ArrayRef = Arc::new(BooleanArray::from_iter(std::iter::repeat_n(true, rows)));
    let batch = RecordBatch::try_new(schema.clone(), vec![flags]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());

    Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let ds = Dataset::open(&test_uri).await.unwrap();
    let batches = ds
        .scan()
        .project(&["flag"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, rows);
    for batch in batches {
        let flags = batch
            .column_by_name("flag")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        for i in 0..flags.len() {
            assert!(flags.value(i));
        }
    }
}

#[rstest]
#[lance_test_macros::test(tokio::test)]
async fn test_create_with_empty_iter(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let reader = RecordBatchIterator::new(vec![].into_iter().map(Ok), schema.clone());
    // check schema of reader and original is same
    assert_eq!(schema.as_ref(), reader.schema().as_ref());
    let write_params = Some(WriteParams {
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    });
    let result = Dataset::write(reader, &test_uri, write_params)
        .await
        .unwrap();

    // check dataset empty
    assert_eq!(result.count_rows(None).await.unwrap(), 0);
    // Since the dataset is empty, will return None.
    assert_eq!(result.manifest.max_fragment_id(), None);
}

#[tokio::test]
async fn test_load_manifest_iops() {
    // Use consistent session so memory store can be reused.
    let session = Arc::new(Session::default());
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let _original_ds = Dataset::write(
        batches,
        "memory://test",
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let _ = _original_ds
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental(); //reset

    let _dataset = DatasetBuilder::from_uri("memory://test")
        .with_session(session)
        .load()
        .await
        .unwrap();

    // The write above committed on this same Session, so the manifest is already
    // in the metadata cache. Opening therefore issues a single IOP:
    // 1. List _versions directory to resolve the latest manifest location.
    // The manifest body is served from the cache instead of being read from storage.
    let io_stats = _dataset
        .table_state
        .object_store
        .as_ref()
        .io_stats_incremental();
    assert_io_eq!(io_stats, read_iops, 1);
}

#[tokio::test]
async fn test_checkout_removed_version_not_served_from_cache() {
    let test_uri = TempStrDir::default();
    let session = Arc::new(Session::default());
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        &test_uri,
        Some(WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let version = dataset.manifest().version;
    let location = dataset.manifest_location().clone();
    let cache = session
        .metadata_cache()
        .for_dataset(&dataset.table_state.uri);

    assert!(
        cache
            .get_with_key(&ManifestKey {
                version,
                e_tag: location.e_tag.as_deref(),
            })
            .await
            .is_some(),
        "manifest should be cached after the write"
    );
    dataset.checkout_version(version).await.unwrap();

    // Remove the version from storage, as cleanup (or a manual delete) would.
    dataset
        .table_state
        .object_store
        .delete(&location.path)
        .await
        .unwrap();

    let resolved = dataset
        .table_state
        .commit_handler
        .resolve_version_location(
            &dataset.table_state.base,
            version,
            &dataset.table_state.object_store,
        )
        .await
        .unwrap();
    assert!(
        resolved.size.is_none(),
        "resolving a removed version must fall back to a size-less location, got {:?}",
        resolved.size
    );

    cache
        .insert_with_key(
            &ManifestKey {
                version,
                e_tag: None,
            },
            Arc::new(dataset.manifest().clone()),
        )
        .await;
    assert!(
        dataset.checkout_version(version).await.is_err(),
        "checkout of a version removed from storage must not be served from cache"
    );
}

#[rstest]
#[tokio::test]
async fn test_write_params(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    use crate::dataset::fragment::FragReadConfig;

    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let num_rows: usize = 1_000;
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows as i32))],
        )
        .unwrap(),
    ];

    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());

    let write_params = WriteParams {
        max_rows_per_file: 100,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let dataset = Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();

    assert_eq!(dataset.count_rows(None).await.unwrap(), num_rows);

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 10);
    assert_eq!(dataset.count_fragments(), 10);
    for fragment in &fragments {
        assert_eq!(fragment.count_rows(None).await.unwrap(), 100);
        // No group / batch concept in v2
        if data_storage_version == LanceFileVersion::Legacy {
            let reader = fragment
                .open_v1_fragment_reader(dataset.schema(), &FragReadConfig::default())
                .await
                .unwrap();
            assert_eq!(reader.num_batches(), 10);
            for i in 0..reader.num_batches() as u32 {
                assert_eq!(reader.num_rows_in_batch(i).unwrap(), 10);
            }
        }
    }
}

#[rstest]
#[tokio::test]
async fn test_write_manifest(
    #[values(
        LanceFileVersion::Legacy,
        LanceFileVersion::Stable,
        LanceFileVersion::Next
    )]
    data_storage_version: LanceFileVersion,
) {
    use lance_table::feature_flags::FLAG_UNKNOWN;

    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];

    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let write_fut = Dataset::write(
        batches,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            auto_cleanup: None,
            ..Default::default()
        }),
    );
    let write_fut = require_send(write_fut);
    let mut dataset = write_fut.await.unwrap();

    // New datasets retain legacy field-ID allocation until explicitly migrated.
    let manifest = read_manifest(
        dataset.table_state.object_store.as_ref(),
        &dataset
            .table_state
            .commit_handler
            .resolve_latest_location(
                &dataset.table_state.base,
                dataset.table_state.object_store.as_ref(),
            )
            .await
            .unwrap()
            .path,
        None,
    )
    .await
    .unwrap();

    assert_eq!(
        manifest.data_storage_format,
        DataStorageFormat::new(data_storage_version.resolve())
    );
    assert!(!matches!(
        manifest.data_storage_format.version.to_manifest_string(),
        "stable" | "next"
    ));
    assert_eq!(manifest.reader_feature_flags, 0);
    assert_eq!(manifest.table_uuid, None);
    assert_eq!(manifest.writer_feature_flags, 0);

    // Create one with deletions
    dataset.delete("i < 10").await.unwrap();
    dataset.validate().await.unwrap();

    // Check it set the flag
    let mut manifest = read_manifest(
        dataset.table_state.object_store.as_ref(),
        &dataset
            .table_state
            .commit_handler
            .resolve_latest_location(
                &dataset.table_state.base,
                dataset.table_state.object_store.as_ref(),
            )
            .await
            .unwrap()
            .path,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        manifest.writer_feature_flags,
        feature_flags::FLAG_DELETION_FILES
    );
    assert_eq!(
        manifest.reader_feature_flags,
        feature_flags::FLAG_DELETION_FILES
    );

    // Write with custom manifest
    manifest.writer_feature_flags |= FLAG_UNKNOWN; // Set another flag
    manifest.reader_feature_flags |= FLAG_UNKNOWN;
    manifest.version += 1;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        // Previously classified from a None inline copy, which validated.
        true,
    )
    .await
    .unwrap();

    // Check it rejects reading it
    let read_result = Dataset::open(&test_uri).await;
    assert!(matches!(read_result, Err(Error::NotSupported { .. })));

    // Check it rejects writing to it.
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let write_result = Dataset::write(
        batches,
        &test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await;

    assert!(matches!(write_result, Err(Error::NotSupported { .. })));
}

#[tokio::test]
async fn test_clone_rejects_unknown_writer_requirements() {
    let source_uri = TempStrDir::default();
    let shallow_clone_uri = TempStrDir::default();
    let deep_clone_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &source_uri,
        None,
    )
    .await
    .unwrap();

    let mut unknown_writer = dataset.manifest.as_ref().clone();
    unknown_writer.version += 1;
    unknown_writer.writer_feature_flags |= feature_flags::FLAG_UNKNOWN;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut unknown_writer,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        true,
    )
    .await
    .unwrap();

    let mut source = Dataset::open(&source_uri).await.unwrap();
    let error = source
        .shallow_clone(shallow_clone_uri.as_str(), source.version().version, None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    let error = source
        .deep_clone(deep_clone_uri.as_str(), source.version().version, None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
}

#[tokio::test]
async fn open_rejects_mixed_file_versions_without_capability() {
    let uri = TempStdDir::default();
    create_file(&uri, WriteMode::Create, LanceFileVersion::V2_0).await;
    let dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    let mut manifest = read_manifest(
        dataset.table_state.object_store.as_ref(),
        &dataset.table_state.manifest_location.path,
        dataset.table_state.manifest_location.size,
    )
    .await
    .unwrap();
    let file = &mut Arc::make_mut(&mut manifest.fragments)[0].files[0];
    file.file_major_version = 2;
    file.file_minor_version = 1;
    manifest.version += 1;

    dataset
        .table_state
        .commit_handler
        .commit(
            &mut manifest,
            None,
            &dataset.table_state.base,
            dataset.table_state.object_store.as_ref(),
            write_manifest_file_to_path,
            dataset.table_state.manifest_location.naming_scheme,
            None,
        )
        .await
        .unwrap();

    let err = Dataset::open(uri.to_str().unwrap()).await.unwrap_err();
    assert!(err.to_string().contains("not enabled"), "{err}");
}

#[tokio::test]
async fn mixed_v2_snapshot_supports_scan_filter_and_take() {
    let uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let first =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![0, 1]))]).unwrap();
    let second =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![2, 3]))]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(first.clone())], schema.clone()),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let file_name = "mixed-v2_1.lance";
    let object_writer = dataset
        .table_state
        .object_store
        .create(&dataset.data_dir().join(file_name))
        .await
        .unwrap();
    let mut writer = lance_file::versions::create_lazy_writer(
        ConcreteFileVersion::V2_1,
        object_writer,
        FileWriterOptions::default(),
    )
    .unwrap();
    writer.write_batch(&second).await.unwrap();
    writer.finish().await.unwrap();
    let data_file = dataset.create_data_file(file_name, None).await.unwrap();

    let mut manifest = dataset.manifest.as_ref().clone();
    Arc::make_mut(&mut manifest.fragments).push(Fragment {
        id: 1,
        files: vec![data_file],
        overlays: vec![],
        deletion_file: None,
        row_id_meta: None,
        physical_rows: Some(second.num_rows()),
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        clustering_id: None,
        metadata: Default::default(),
    });
    manifest.reader_feature_flags |= feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    manifest.writer_feature_flags |= feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    manifest.version += 1;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();

    let mixed = Dataset::open(&uri).await.unwrap();
    let actual = mixed.scan().try_into_batch().await.unwrap();
    let expected = concat_batches(&schema, &[first, second]).unwrap();
    assert_eq!(actual, expected);

    let mut filtered_scan = mixed.scan();
    filtered_scan.filter("i >= 2").unwrap();
    assert_eq!(filtered_scan.try_into_batch().await.unwrap().num_rows(), 2);

    let taken = mixed
        .take(&[0, 3], Arc::new(mixed.schema().clone()))
        .await
        .unwrap();
    assert_eq!(taken.num_rows(), 2);
}

#[tokio::test]
async fn same_fragment_mixed_v2_files_validate_and_scan() {
    let uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, false),
        ArrowField::new("b", DataType::Int32, false),
    ]));
    let initial = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 0])),
            Arc::new(Int32Array::from(vec![0, 0])),
        ],
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema.clone()),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let columns = [
        (
            "mixed-a-v2_0.lance",
            ConcreteFileVersion::V2_0,
            RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "a",
                    DataType::Int32,
                    false,
                )])),
                vec![Arc::new(Int32Array::from(vec![1, 2]))],
            )
            .unwrap(),
        ),
        (
            "mixed-b-v2_1.lance",
            ConcreteFileVersion::V2_1,
            RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "b",
                    DataType::Int32,
                    false,
                )])),
                vec![Arc::new(Int32Array::from(vec![3, 4]))],
            )
            .unwrap(),
        ),
    ];
    let mut data_files = Vec::with_capacity(columns.len());
    for (file_name, version, batch) in columns {
        let object_writer = dataset
            .table_state
            .object_store
            .create(&dataset.data_dir().join(file_name))
            .await
            .unwrap();
        let mut writer = lance_file::versions::create_lazy_writer(
            version,
            object_writer,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        writer.finish().await.unwrap();
        data_files.push(dataset.create_data_file(file_name, None).await.unwrap());
    }

    let mut manifest = dataset.manifest.as_ref().clone();
    Arc::make_mut(&mut manifest.fragments)[0].files = data_files;
    manifest.reader_feature_flags |= feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    manifest.writer_feature_flags |= feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    manifest.version += 1;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();

    let mixed = Dataset::open(&uri).await.unwrap();
    mixed.validate().await.unwrap();
    let actual = mixed.scan().try_into_batch().await.unwrap();
    let expected = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![3, 4])),
        ],
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::unknown_flags(false, None, feature_flags::FLAG_UNKNOWN)]
#[case::different_table_uuid(true, Some(uuid::Uuid::new_v4()), feature_flags::FLAG_TABLE_UUID)]
#[case::current_without_uuid(false, Some(uuid::Uuid::new_v4()), feature_flags::FLAG_TABLE_UUID)]
#[case::target_without_uuid(true, None, 0)]
#[tokio::test]
async fn test_restore_target_manifest(
    #[case] enable_table_uuid: bool,
    #[case] target_uuid: Option<uuid::Uuid>,
    #[case] target_flags: u64,
) {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1), BatchCount::from(1));
    let params = WriteParams {
        enable_table_uuid,
        ..Default::default()
    };
    let dataset = Dataset::write(data, &test_uri, Some(params)).await.unwrap();

    let write_config = ManifestBuildConfig::default().with_auto_set_feature_flags(false);
    let mut target = dataset.manifest.as_ref().clone();
    target.version = 2;
    target.table_uuid = target_uuid;
    target.writer_feature_flags = target_flags;
    target.reader_feature_flags = target_flags & feature_flags::FLAG_UNKNOWN;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut target,
        None,
        &write_config,
        dataset.table_state.manifest_location.naming_scheme,
        None,
        // No inline transaction to classify from, so validate.
        true,
    )
    .await
    .unwrap();

    let mut supported_manifest = dataset.manifest.as_ref().clone();
    supported_manifest.version = 3;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut supported_manifest,
        None,
        &write_config,
        dataset.table_state.manifest_location.naming_scheme,
        None,
        // No inline transaction to classify from, so validate.
        true,
    )
    .await
    .unwrap();

    let result = Dataset::commit(
        &test_uri,
        Operation::Restore { version: 2 },
        Some(3),
        None,
        None,
        Default::default(),
        false,
    )
    .await;

    if target_flags == feature_flags::FLAG_UNKNOWN {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    } else if target_uuid.is_some() {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("table_uuid"), "{error}");
    } else {
        assert_eq!(result.unwrap().uuid(), Some(dataset.uuid().unwrap()));
    }
}

#[tokio::test]
async fn test_checkout_latest_rejects_unsupported_reader_before_caching() {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1), BatchCount::from(1));
    let mut dataset = Dataset::write(data, &test_uri, None).await.unwrap();
    let original_version = dataset.version().version;

    let mut unsupported_manifest = dataset.manifest.as_ref().clone();
    unsupported_manifest.version += 1;
    unsupported_manifest.reader_feature_flags |= feature_flags::FLAG_UNKNOWN;
    unsupported_manifest.writer_feature_flags |= feature_flags::FLAG_UNKNOWN;
    let location = write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut unsupported_manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        // No inline transaction to classify from, so validate.
        true,
    )
    .await
    .unwrap();

    let error = dataset.checkout_latest().await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert_eq!(dataset.version().version, original_version);
    assert!(
        dataset
            .table_state
            .metadata_cache
            .get_with_key(&ManifestKey {
                version: location.version,
                e_tag: location.e_tag.as_deref(),
            })
            .await
            .is_none(),
        "unsupported manifest must not be cached"
    );
}

#[tokio::test]
async fn test_serialized_manifest_rejects_unsupported_reader() {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1), BatchCount::from(1));
    let dataset = Dataset::write(data, &test_uri, None).await.unwrap();

    let mut unsupported_manifest = dataset.manifest.as_ref().clone();
    unsupported_manifest.reader_feature_flags |= feature_flags::FLAG_UNKNOWN;
    unsupported_manifest.writer_feature_flags |= feature_flags::FLAG_UNKNOWN;
    let serialized_manifest = pb::Manifest::from(&unsupported_manifest).encode_to_vec();

    let error = DatasetBuilder::from_uri(&test_uri)
        .with_serialized_manifest(&serialized_manifest)
        .unwrap()
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
}

#[tokio::test]
async fn test_serialized_manifest_rejects_missing_mixed_version_capability() {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1), BatchCount::from(1));
    let dataset = Dataset::write(data, &test_uri, None).await.unwrap();

    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.data_storage_format = DataStorageFormat::new(ConcreteFileVersion::V2_0);
    let serialized_manifest = pb::Manifest::from(&manifest).encode_to_vec();

    let error = DatasetBuilder::from_uri(&test_uri)
        .with_serialized_manifest(&serialized_manifest)
        .unwrap()
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error.to_string().contains("not enabled"),
        "unexpected message: {error}"
    );
}

#[tokio::test]
async fn test_rle_v2_v23_write_and_append() {
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![7; 1000]))],
    )
    .unwrap();

    let batches = RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema.clone());
    let mut dataset = Dataset::write(
        batches,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let manifest = read_manifest(
        dataset.table_state.object_store.as_ref(),
        &dataset
            .table_state
            .commit_handler
            .resolve_latest_location(
                &dataset.table_state.base,
                dataset.table_state.object_store.as_ref(),
            )
            .await
            .unwrap()
            .path,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_3
    );

    let append_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![9; 1000]))],
    )
    .unwrap();
    let append_batches =
        RecordBatchIterator::new(vec![Ok(append_batch)].into_iter(), schema.clone());
    dataset = Dataset::write(
        append_batches,
        &test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_3
    );

    let actual = dataset.scan().try_into_batch().await.unwrap();
    let expected = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(
            [vec![7; 1000], vec![9; 1000]].concat(),
        ))],
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn test_rle_v2_uncommitted_create_commits_v23_storage() {
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![7; 1000]))],
    )
    .unwrap();

    let transaction = InsertBuilder::new(test_uri.as_str())
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap();

    let dataset = CommitBuilder::new(test_uri.as_str())
        .execute(transaction)
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_3
    );
}

#[tokio::test]
async fn test_rle_v2_shallow_clone_preserves_v23_storage() {
    let test_uri = TempStrDir::default();
    let clone_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![7; 1000]))],
    )
    .unwrap();

    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert!(dataset.manifest.base_paths.is_empty());
    assert!(!dataset.manifest.has_managed_blobs());

    let clone = dataset
        .shallow_clone(clone_uri.as_str(), dataset.version().version, None)
        .await
        .unwrap();
    assert_eq!(
        clone.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_3
    );
}

#[rstest]
#[tokio::test]
async fn append_dataset(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];

    let mut write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(20..40))],
        )
        .unwrap(),
    ];
    write_params.mode = WriteMode::Append;
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    let expected_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..40))],
    )
    .unwrap();

    let actual_ds = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(actual_ds.version().version, 2);
    let actual_schema = ArrowSchema::from(actual_ds.schema());
    assert_eq!(&actual_schema, schema.as_ref());

    let actual_batches = actual_ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    // sort
    let actual_batch = concat_batches(&schema, &actual_batches).unwrap();
    let idx_arr = actual_batch.column_by_name("i").unwrap();
    let sorted_indices = sort_to_indices(idx_arr, None, None).unwrap();
    let struct_arr: StructArray = actual_batch.into();
    let sorted_arr = arrow_select::take::take(&struct_arr, &sorted_indices, None).unwrap();

    let expected_struct_arr: StructArray = expected_batch.into();
    assert_eq!(&expected_struct_arr, as_struct_array(sorted_arr.as_ref()));

    // Each fragments has different fragment ID
    assert_eq!(
        actual_ds
            .fragments()
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        (0..2).collect::<Vec<_>>()
    )
}

#[rstest]
#[tokio::test]
async fn test_deep_clone(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
    #[values(false, true)] local_fsync: bool,
) {
    // Setup source and target dirs
    let test_dir = TempStdDir::default();
    let base_dir = test_dir.join("base_ds");
    let test_uri = base_dir.to_str().unwrap();
    let clone_dir = test_dir.join("clone_ds");
    let cloned_uri = clone_dir.to_str().unwrap();

    // Generate test data
    let data_reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("val", array::fill_utf8("deep".to_string()))
        .into_reader_rows(RowCount::from(64), BatchCount::from(1));

    // Create source dataset
    let mut dataset = Dataset::write(
        data_reader,
        test_uri,
        Some(WriteParams {
            max_rows_per_file: 32,
            max_rows_per_group: 16,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut branch = dataset
        .create_branch("branch", dataset.version().version, None)
        .await
        .unwrap();

    // Create a scalar index to validate index copy
    branch
        .create_index(
            &["id"],
            IndexType::Scalar,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Create a deletion file by deleting some rows
    branch.delete("id < 10").await.unwrap();

    let original_version = branch.version().version;
    branch
        .tags()
        .create("tag", ("branch", original_version))
        .await
        .unwrap();

    let store_params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([("local_fsync".to_owned(), local_fsync.to_string())]),
        ))),
        ..Default::default()
    };
    let preview = branch
        .explain_deep_clone(cloned_uri, "tag", Some(store_params.clone()))
        .await
        .unwrap();
    assert_eq!(preview.version, original_version);
    assert_eq!(preview.branch.as_deref(), Some("branch"));
    assert!(!preview.may_retain_external_blobs);
    assert!(
        !clone_dir.exists(),
        "preview must not create the destination"
    );

    // Perform deep clone
    let cloned_dataset = branch
        .deep_clone(cloned_uri, "tag", Some(store_params.clone()))
        .await
        .unwrap();

    // Validate target dataset rows
    let batches = cloned_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 54); // 64 rows - 10 deletions
    assert_eq!(cloned_dataset.version().version, original_version);
    assert!(cloned_dataset.manifest().base_paths.is_empty());

    // Validate internal file counts are equal between source and cloned datasets
    let store = branch.table_state.object_store.as_ref();
    let src_root = dataset.table_state.base.clone();
    let branch_root = branch.table_state.base.clone();
    let dst_root = cloned_dataset.table_state.base.clone();

    let src_data = count_files(store, &src_root, "data").await;
    let dst_data = count_files(store, &dst_root, "data").await;
    assert_eq!(src_data, dst_data);

    let src_idx = count_files(store, &branch_root, "_indices").await;
    let dst_idx = count_files(store, &dst_root, "_indices").await;
    assert_eq!(src_idx, dst_idx);

    let src_del = count_files(store, &branch_root, "_deletions").await;
    let dst_del = count_files(store, &dst_root, "_deletions").await;
    assert_eq!(src_del, dst_del);
    let mut copied_bytes = 0;
    for prefix in ["data", "_indices", "_deletions"] {
        let root = dst_root.clone().join(prefix);
        let mut files = store.read_dir_all(&root, None);
        while let Some(meta) = files.next().await.transpose().unwrap() {
            copied_bytes += meta.size;
        }
    }
    assert_eq!(
        preview.copy_operations,
        (dst_data + dst_idx + dst_del) as u64
    );
    assert_eq!(preview.source_bytes, copied_bytes);

    // Validate index exists in cloned dataset
    let cloned_indices = cloned_dataset.load_indices().await.unwrap();
    assert!(!cloned_indices.is_empty());
    assert_eq!(cloned_indices.first().unwrap().name, "id_idx");

    // Verify base_id cleared in cloned manifest and indices
    for frag in cloned_dataset.manifest().fragments.iter() {
        for df in &frag.files {
            assert!(df.base_id.is_none());
        }
        if let Some(del) = &frag.deletion_file {
            assert!(del.base_id.is_none());
        }
    }
    for idx in cloned_indices.iter() {
        assert!(idx.base_id.is_none());
    }

    // Attempt cloning again to the same target should error
    let res = dataset.deep_clone(cloned_uri, "tag", None).await;
    assert!(matches!(res, Err(Error::DatasetAlreadyExists { .. })));

    // Invalid tag should error
    let res_invalid = dataset
        .deep_clone(&format!("{}/clone_invalid", test_uri), "no_such_tag", None)
        .await;
    assert!(matches!(res_invalid, Err(Error::RefNotFound { .. })));

    // deep_clone version before the deletion
    let clone_dir = test_dir.join("clone_ds_old_ver");
    let cloned_ds = clone_dir.to_str().unwrap();
    let cloned_dataset = branch
        .deep_clone(
            cloned_ds,
            ("branch", original_version - 1),
            Some(store_params),
        )
        .await
        .unwrap();
    let store = branch.table_state.object_store.as_ref();
    let dst_root = cloned_dataset.table_state.base.clone();

    // Validate target dataset rows
    let batches = cloned_dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 64);
    assert_eq!(cloned_dataset.version().version, original_version - 1);
    assert!(cloned_dataset.manifest().base_paths.is_empty());
    assert_eq!(count_files(store, &dst_root, "_deletions").await, 0);

    std::fs::remove_dir_all(base_dir).unwrap();
    for (uri, expected_rows) in [(cloned_uri, 54), (cloned_ds, 64)] {
        let reopened = Dataset::open(uri).await.unwrap();
        let batch = reopened.scan().try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), expected_rows);
    }
}

#[rstest]
#[tokio::test]
async fn test_deep_clone_copies_blob_v2_sidecars(#[values(false, true)] managed_blobs: bool) {
    let test_dir = TempStdDir::default();
    let source_dir = test_dir.join("blob_source");
    let clone_dir = test_dir.join("blob_clone");
    let expected_blobs: [&[u8]; 2] = [b"packed!!", b"this payload uses a dedicated sidecar"];
    let blob_field = blob_field_with_options(
        "blob",
        false,
        BlobFieldOptions::default()
            .with_inline_size_threshold(4)
            .with_dedicated_size_threshold(NonZeroUsize::new(12).unwrap()),
    );
    let schema = Arc::new(
        ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            blob_field,
        ])
        .with_metadata(HashMap::from([(
            "lance.blob.managed".to_string(),
            managed_blobs.to_string(),
        )])),
    );
    let mut blobs = BlobArrayBuilder::new(2);
    for value in expected_blobs {
        blobs.push_bytes(value).unwrap();
    }
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap();

    let mut source = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        source_dir.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 1,
            max_rows_per_group: 1,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(source.count_fragments(), 2);
    source
        .create_index(
            &["id"],
            IndexType::Scalar,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let source_index_file_count = count_files(
        source.table_state.object_store.as_ref(),
        &source.table_state.base,
        "_indices",
    )
    .await;

    let preview = source
        .explain_deep_clone(clone_dir.to_str().unwrap(), source.version().version, None)
        .await
        .unwrap();
    assert!(preview.may_retain_external_blobs);
    assert!(!clone_dir.exists());
    let cloned = Arc::new(
        source
            .deep_clone(clone_dir.to_str().unwrap(), source.version().version, None)
            .await
            .unwrap(),
    );
    // Managed Blob v2 tables use _blobs; the opt-out path uses
    // sidecars under data. Neither should be omitted from the estimate.
    let mut copied_files = 0;
    let mut copied_bytes = 0;
    for prefix in ["data", "_indices", "_blobs"] {
        let root = cloned.table_state.base.clone().join(prefix);
        let mut files = cloned.table_state.object_store.read_dir_all(&root, None);
        while let Some(meta) = files.next().await.transpose().unwrap() {
            copied_files += 1;
            copied_bytes += meta.size;
        }
    }
    assert_eq!(preview.copy_operations, copied_files);
    assert_eq!(preview.source_bytes, copied_bytes);
    let cloned_indices = cloned.load_indices().await.unwrap();
    assert_eq!(cloned_indices.len(), 1);
    assert_eq!(cloned_indices[0].name, "id_idx");
    assert_eq!(
        count_files(
            cloned.table_state.object_store.as_ref(),
            &cloned.table_state.base,
            "_indices"
        )
        .await,
        source_index_file_count
    );

    let cloned_blobs = cloned.take_blobs_by_indices(&[0, 1], "blob").await.unwrap();
    for (blob, expected) in cloned_blobs.into_iter().zip(expected_blobs) {
        let actual = blob.unwrap().read().await.unwrap();
        assert_eq!(actual.as_ref(), expected);
    }
}

#[rstest]
#[case::data_file("shared.lance", None)]
#[case::blob_sidecar("nested/shared.lance", None)]
#[case::deletion_file("other.lance", Some("_deletions/shared.bin"))]
#[tokio::test]
async fn test_deep_clone_rejects_path_collisions_before_copying(
    #[case] second_filename: &str,
    #[case] deletion_path: Option<&str>,
) {
    let test_dir = TempStdDir::default();
    let source_dir = test_dir.join("source");
    let target_dir = test_dir.join("target");
    let bases = [source_dir.join("a"), source_dir.join("b")];
    let schema = Arc::new(crate::dataset::blob::test_util::unmanaged_blob_schema(
        vec![
            ArrowField::new("id", DataType::Int32, false),
            blob_field_with_options(
                "blob",
                false,
                BlobFieldOptions::default().with_inline_size_threshold(1),
            ),
        ],
    ));
    let reader = |start| {
        let mut blobs = BlobArrayBuilder::new(3);
        for _ in 0..3 {
            blobs
                .push_bytes(if start == 0 {
                    b"payload-a"
                } else {
                    b"payload-b"
                })
                .unwrap();
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![start, start + 1, start + 2])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        RecordBatchIterator::new([Ok(batch)], schema.clone())
    };
    let source = Dataset::write(
        reader(0),
        source_dir.to_str().unwrap(),
        Some(WriteParams {
            initial_bases: Some(
                bases
                    .iter()
                    .enumerate()
                    .map(|(i, base)| {
                        BasePath::new(i as u32 + 1, base.to_str().unwrap().to_string(), None, true)
                    })
                    .collect(),
            ),
            target_bases: Some(vec![1]),
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut source = Dataset::write(
        reader(100),
        Arc::new(source),
        Some(WriteParams {
            mode: WriteMode::Append,
            target_bases: Some(vec![2]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Model externally named files in two bases, including distinct data names
    // whose Blob V2 sidecars share the same derived directory.
    let mut manifest = source.manifest.as_ref().clone();
    let fragments = Arc::make_mut(&mut manifest.fragments);
    assert_eq!(fragments.len(), 2);
    for (i, (fragment, filename)) in fragments
        .iter_mut()
        .zip(["shared.lance", second_filename])
        .enumerate()
    {
        let file = &mut fragment.files[0];
        let original = file.path.clone();
        let store = source.object_store(file.base_id).await.unwrap();
        let data_dir = bases[i].join("data");
        let data_path = Path::from_absolute_path(&data_dir).unwrap();
        store
            .copy(
                &file.path_in(data_path.clone(), &store),
                &DataFile::resolve_path(data_path, filename, &store),
            )
            .await
            .unwrap();
        std::fs::rename(
            data_dir.join(data_file_key_from_path(&original)),
            data_dir.join(data_file_key_from_path(filename)),
        )
        .unwrap();
        file.path = filename.to_string();
        if let Some(path) = deletion_path {
            let mut encoded = Vec::new();
            RoaringBitmap::from_iter([i as u32])
                .serialize_into(&mut encoded)
                .unwrap();
            let stored = bases[i].join(path);
            std::fs::create_dir_all(stored.parent().unwrap()).unwrap();
            std::fs::write(stored, encoded).unwrap();
            fragment.deletion_file = Some(DeletionFile {
                read_version: manifest.version,
                id: 0,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: Some(i as u32 + 1),
                path: Some(path.to_string()),
                inline: None,
            });
        }
    }
    manifest.version += 1;
    write_manifest_file(
        source.table_state.object_store.as_ref(),
        source.table_state.commit_handler.as_ref(),
        &source.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default(),
        source.table_state.manifest_location.naming_scheme,
        None,
        true,
    )
    .await
    .unwrap();
    source = source.checkout_version(manifest.version).await.unwrap();
    let expected = if deletion_path.is_some() {
        vec![1, 2, 100, 102]
    } else {
        vec![0, 1, 2, 100, 101, 102]
    };
    let batch = source.scan().try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &expected);

    let error = source
        .deep_clone(target_dir.to_str().unwrap(), manifest.version, None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    let message = error.to_string();
    assert!(message.contains("conflicting sources"), "{message}");
    assert!(
        message.contains(deletion_path.unwrap_or("data/shared")),
        "{message}"
    );
    for base in &bases {
        assert!(
            message.contains(Path::from_absolute_path(base).unwrap().as_ref()),
            "{message}"
        );
    }
    assert!(!target_dir.exists());
}

#[tokio::test]
async fn test_deep_clone_allows_repeated_source_paths() {
    let mut source = Dataset::write(
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(3), BatchCount::from(1)),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let manifest = Arc::make_mut(&mut source.manifest);
    let fragments = Arc::make_mut(&mut manifest.fragments);
    let mut repeated = fragments[0].clone();
    repeated.id = 1;
    fragments.push(repeated);

    let paths = source
        .collect_paths(&source.table_state.object_store)
        .await
        .unwrap();
    assert_eq!(paths.len(), 2);
    assert_eq!(paths[0], paths[1]);
}

#[tokio::test]
async fn test_deep_clone_rejects_unsupported_writer_before_copying() {
    let test_dir = TempStdDir::default();
    let source_dir = test_dir.join("source");
    let target_dir = test_dir.join("target");
    let mut source = Dataset::write(
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(32), BatchCount::from(1)),
        source_dir.to_str().unwrap(),
        None,
    )
    .await
    .unwrap();

    let mut unsupported_manifest = source.manifest.as_ref().clone();
    unsupported_manifest.version += 1;
    unsupported_manifest.writer_feature_flags |= feature_flags::FLAG_UNKNOWN << 1;
    write_manifest_file(
        source.table_state.object_store.as_ref(),
        source.table_state.commit_handler.as_ref(),
        &source.table_state.base,
        &mut unsupported_manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        source.table_state.manifest_location.naming_scheme,
        None,
        // No inline transaction to classify from, so validate.
        true,
    )
    .await
    .unwrap();

    let error = source
        .deep_clone(
            target_dir.to_str().unwrap(),
            unsupported_manifest.version,
            None,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }));
    assert!(!target_dir.exists());
}

#[tokio::test]
async fn test_shallow_clone_rejects_unsupported_writer_before_writing_target() {
    let test_dir = TempStdDir::default();
    let source_dir = test_dir.join("source");
    let target_dir = test_dir.join("target");
    let mut source = Dataset::write(
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(32), BatchCount::from(1)),
        source_dir.to_str().unwrap(),
        None,
    )
    .await
    .unwrap();

    let mut unsupported_manifest = source.manifest.as_ref().clone();
    unsupported_manifest.version += 1;
    unsupported_manifest.writer_feature_flags |= feature_flags::FLAG_UNKNOWN << 1;
    write_manifest_file(
        source.table_state.object_store.as_ref(),
        source.table_state.commit_handler.as_ref(),
        &source.table_state.base,
        &mut unsupported_manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        source.table_state.manifest_location.naming_scheme,
        None,
        // No inline transaction to classify from, so validate.
        true,
    )
    .await
    .unwrap();

    let error = source
        .shallow_clone(
            target_dir.to_str().unwrap(),
            unsupported_manifest.version,
            None,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(!target_dir.exists());
}

#[tokio::test]
async fn test_deep_clone_recognizes_ambiguous_commit_as_own() {
    use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure};

    let test_dir = TempStdDir::default();
    let source_dir = test_dir.join("source");
    let source_uri = source_dir.to_str().unwrap();
    let target_dir = test_dir.join("target");
    let target_uri = target_dir.to_str().unwrap();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let data_reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(32), BatchCount::from(1));
    let mut source = Dataset::write(
        data_reader,
        source_uri,
        Some(WriteParams {
            commit_handler: Some(handler.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let source_transaction_file = source.manifest().transaction_file.clone();

    handler.fail_next(AmbiguousFailure::LandAndConflict);
    let cloned = source
        .deep_clone(target_uri, source.version().version, None)
        .await
        .expect("readback must identify the deep-clone transaction that landed");

    assert_eq!(cloned.count_rows(None).await.unwrap(), 32);
    assert_ne!(cloned.manifest().transaction_file, source_transaction_file);
    assert!(cloned.manifest().transaction_section.is_some());
}

// Uses an in-memory source store to force a cross-store copy. The in-memory store has
// known platform-specific quirks on Windows (it reads back empty there; see the note in
// tests/resource_tests.rs), so this test is gated to non-Windows. The local write side is
// covered on Windows by `test_deep_clone`, and streaming copies against real cloud stores
// use platform-agnostic std/tokio I/O.
#[cfg(not(windows))]
#[rstest]
#[tokio::test]
async fn test_deep_clone_cross_store(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // Source lives in an in-memory store while the target is a local directory. Their
    // different `store_prefix`es exercise separate source and destination implementations.
    let session = Arc::new(Session::default());
    let test_dir = TempStdDir::default();
    let clone_dir = test_dir.join("clone_ds");
    let cloned_uri = clone_dir.to_str().unwrap();

    // 64 rows across 4 files exercises the multi-fragment copy path.
    let data_reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("val", array::fill_utf8("deep".to_string()))
        .into_reader_rows(RowCount::from(64), BatchCount::from(1));

    let mut dataset = Dataset::write(
        data_reader,
        "memory://cross_store_src",
        Some(WriteParams {
            max_rows_per_file: 16,
            max_rows_per_group: 16,
            data_storage_version: Some(data_storage_version),
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_ne!(dataset.table_state.object_store.store_prefix, "");

    // Create a scalar index so the index files and the manifest index section are also
    // copied across stores (the index section is read through the source store at commit).
    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            Some("id_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    // Delete some rows so a deletion file is also streamed across stores.
    dataset.delete("id < 10").await.unwrap();
    let cloned_dataset = dataset
        .deep_clone(cloned_uri, dataset.version().version, None)
        .await
        .unwrap();

    // The clone targets a local store, distinct from the in-memory source.
    assert_ne!(
        cloned_dataset.table_state.object_store.store_prefix,
        dataset.table_state.object_store.store_prefix
    );
    assert!(cloned_dataset.manifest().base_paths.is_empty());

    // Re-open the clone from a fresh session to prove the files were physically copied
    // into the target store and the clone is fully independent of the source store.
    let reopened = DatasetBuilder::from_uri(cloned_uri).load().await.unwrap();
    let batches = reopened
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 54); // 64 rows - 10 deletions

    // The scalar index must have been copied and resolve against the target store, with its
    // base reference normalized to local (no external base_paths).
    let cloned_indices = reopened.load_indices().await.unwrap();
    assert_eq!(cloned_indices.len(), 1);
    assert_eq!(cloned_indices.first().unwrap().name, "id_idx");
    assert!(cloned_indices.iter().all(|idx| idx.base_id.is_none()));
}

#[rstest]
#[case::empty_target(false, false)]
#[case::target_path_exists_only_in_source(true, false)]
#[case::target_path_exists_only_in_target(false, true)]
#[tokio::test]
async fn test_shallow_clone_cross_store(
    #[case] source_has_target: bool,
    #[case] target_has_target: bool,
) {
    #[derive(Debug)]
    struct OverrideBackend(Arc<dyn StorageBackend>);
    impl BackendWrapper for OverrideBackend {
        fn wrap(&self, _: &str, _: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            self.0.clone()
        }
    }

    let source_store = memory_backend();
    let target_store = memory_backend();
    let source_uri = "memory:///source";
    let target_uri = "memory:///target";
    let store_params = |store: Arc<dyn StorageBackend>, _uri: &str| ObjectStoreParams {
        backend_wrappers: vec![Arc::new(OverrideBackend(store))],
        ..Default::default()
    };
    let data = || {
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(8), BatchCount::from(1))
    };
    let mut source = Dataset::write(
        data(),
        source_uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            store_params: Some(store_params(source_store.clone(), source_uri)),
            commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(source.fragments().len(), 2);
    let expected = source.scan().try_into_batch().await.unwrap();

    for (store, has_target) in [
        (&source_store, source_has_target),
        (&target_store, target_has_target),
    ] {
        if has_target {
            Dataset::write(
                data(),
                target_uri,
                Some(WriteParams {
                    store_params: Some(store_params(store.clone(), target_uri)),
                    commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        }
    }
    let source_before = source_store
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let target_before = target_store
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let result = source
        .shallow_clone(
            target_uri,
            source.version().version,
            Some(store_params(target_store.clone(), target_uri)),
        )
        .await;

    assert_eq!(
        source_store
            .list(None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap(),
        source_before,
        "cloning must not write anything to the source store"
    );
    if target_has_target {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::DatasetAlreadyExists { .. }));
        assert!(error.to_string().contains(target_uri));
        assert_eq!(
            target_store
                .list(None)
                .try_collect::<Vec<_>>()
                .await
                .unwrap(),
            target_before,
            "rejecting an existing target must leave it unchanged"
        );
        return;
    }

    let cloned = result.unwrap();
    assert_eq!(cloned.uri(), target_uri);
    assert_eq!(cloned.version().version, 1);
    target_store
        .head(&cloned.table_state.manifest_location.path)
        .await
        .unwrap();
    assert!(cloned.read_transaction().await.unwrap().is_some());
    assert_eq!(
        count_files(
            &cloned.table_state.object_store,
            &cloned.table_state.base,
            "data"
        )
        .await,
        0
    );
    let base_id = first_base_id(&cloned);
    assert_eq!(cloned.manifest().base_paths[&base_id].path, source_uri);
    assert_eq!(cloned.scan().try_into_batch().await.unwrap(), expected);

    // Omitting target params must keep supporting the source's custom store.
    let inherited = source
        .shallow_clone("memory:///same-store", source.version().version, None)
        .await
        .unwrap();
    assert!(
        inherited
            .table_state
            .manifest_location
            .path
            .as_ref()
            .starts_with("same-store/_versions/")
    );
    assert_eq!(inherited.scan().try_into_batch().await.unwrap(), expected);

    let mut reopened = DatasetBuilder::from_uri(target_uri)
        .with_read_params(ReadParams {
            store_options: Some(store_params(target_store, target_uri)),
            commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
            ..Default::default()
        })
        .with_base_store_params(source_uri, store_params(source_store, source_uri))
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), expected);

    let chained_uri = "memory:///chained";
    let chained = reopened
        .shallow_clone(
            chained_uri,
            reopened.version().version,
            Some(store_params(memory_backend(), chained_uri)),
        )
        .await
        .unwrap();
    assert_eq!(chained.scan().try_into_batch().await.unwrap(), expected);
}

#[rstest]
#[case::index_cache(Some(0), None, None)]
#[case::metadata_cache(None, Some(0), None)]
#[case::replacement_session(Some(0), Some(0), Some(UnregisteredExternalBlobPolicy::Allow))]
#[tokio::test]
async fn test_reconfigure_keeps_selected_session_blob_policy(
    #[case] index_cache_size_bytes: Option<usize>,
    #[case] metadata_cache_size_bytes: Option<usize>,
    #[case] replacement_policy: Option<UnregisteredExternalBlobPolicy>,
) {
    let initial_policy = UnregisteredExternalBlobPolicy::Deny;
    let initial_session =
        Arc::new(Session::default().with_unregistered_external_blob_policy(initial_policy));
    let dataset = Dataset::write(
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(1), BatchCount::from(1)),
        "memory://",
        Some(WriteParams {
            session: Some(initial_session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let replacement_session = replacement_policy
        .map(|policy| Arc::new(Session::default().with_unregistered_external_blob_policy(policy)));
    let configured = dataset
        .reconfigure(DatasetRuntimeConfig {
            index_cache_size_bytes,
            metadata_cache_size_bytes,
            session: replacement_session.clone(),
            ..Default::default()
        })
        .await
        .unwrap();

    let session = configured.session();
    assert!(!Arc::ptr_eq(&session, &initial_session));
    if let Some(replacement_session) = replacement_session {
        assert!(Arc::ptr_eq(&session, &replacement_session));
    }
    let expected_policy = replacement_policy.unwrap_or(initial_policy);
    assert_eq!(session.unregistered_external_blob_policy(), expected_policy);
    assert_eq!(
        configured
            .table_view()
            .to_table()
            .session()
            .unregistered_external_blob_policy(),
        expected_policy
    );
}

#[tokio::test]
async fn test_reconfigure_preserves_clone_bindings_and_read_options() {
    #[derive(Debug)]
    struct OverrideBackend(Arc<dyn StorageBackend>);
    impl BackendWrapper for OverrideBackend {
        fn wrap(&self, _: &str, _: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            self.0.clone()
        }
    }

    let source_store = memory_backend();
    let target_store = memory_backend();
    let source_uri = "memory:///reconfigure-source";
    let target_uri = "memory:///reconfigure-target";
    let store_params = |store: Arc<dyn StorageBackend>, _uri: &str| ObjectStoreParams {
        backend_wrappers: vec![Arc::new(OverrideBackend(store))],
        ..Default::default()
    };
    let data = || {
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(8), BatchCount::from(1))
    };
    let mut source = Dataset::write(
        data(),
        source_uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            store_params: Some(store_params(source_store.clone(), source_uri)),
            commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let expected = source.scan().try_into_batch().await.unwrap();
    let cloned = source
        .shallow_clone(
            target_uri,
            source.version().version,
            Some(store_params(target_store, target_uri)),
        )
        .await
        .unwrap();
    let session = cloned.session();

    let mut configured = cloned
        .reconfigure(DatasetRuntimeConfig {
            block_size: Some(1024),
            base_store_params: HashMap::from([(
                source_uri.to_string(),
                store_params(source_store, source_uri),
            )]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&session, &configured.session()));
    assert_eq!(configured.scan().try_into_batch().await.unwrap(), expected);

    configured = configured.with_file_reader_options(Some(FileReaderOptions {
        decoder_config: lance_encoding::decoder::DecoderConfig {
            cache_repetition_index: false,
            validate_on_decode: true,
            ..Default::default()
        },
        ..Default::default()
    }));
    let options = configured.file_reader_options().unwrap();
    assert!(!options.decoder_config.cache_repetition_index);
    assert!(options.decoder_config.validate_on_decode);
    assert_eq!(configured.scan().try_into_batch().await.unwrap(), expected);
}

/// Storage option carrying the credential the fixture backend authenticates with.
const TEST_CREDENTIAL_KEY: &str = "test_credential";
const EXPIRED_CREDENTIAL: &str = "expired-temporary";
const REFRESHED_CREDENTIAL: &str = "refreshed-temporary";

#[derive(Debug)]
struct RotatingStorageOptionsProvider {
    fetches: Arc<AtomicUsize>,
}

#[lance_derive::async_trait]
impl StorageOptionsProvider for RotatingStorageOptionsProvider {
    async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
        self.fetches.fetch_add(1, Ordering::SeqCst);
        Ok(Some(HashMap::from([(
            TEST_CREDENTIAL_KEY.to_string(),
            REFRESHED_CREDENTIAL.to_string(),
        )])))
    }

    fn provider_id(&self) -> String {
        "shallow-clone-rotating-credentials".to_string()
    }
}

#[tokio::test]
async fn test_base_storage_options_follow_handle_bindings() {
    let test_dir = TempStdDir::default();
    create_file(&test_dir, WriteMode::Create, LanceFileVersion::Stable).await;
    let base = "memory:///source";
    let options = HashMap::from([("region".to_string(), "us-west-2".to_string())]);
    let dataset = DatasetBuilder::from_uri(test_dir.to_str().unwrap())
        .with_base_store_params(
            base,
            ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(options.clone()),
                )),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();

    let fetches = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(RotatingStorageOptionsProvider {
        fetches: fetches.clone(),
    });
    let dynamic = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_provider(provider))),
        ..Default::default()
    };
    let configured = dataset
        .reconfigure(DatasetRuntimeConfig {
            base_store_params: HashMap::from([
                (base.to_string(), ObjectStoreParams::default()),
                ("memory:///dynamic".to_string(), dynamic),
            ]),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(
        dataset.base_storage_options(),
        HashMap::from([(base.to_string(), options)])
    );
    assert_eq!(
        configured.base_storage_options(),
        HashMap::from([
            (base.to_string(), HashMap::new()),
            ("memory:///dynamic".to_string(), HashMap::new()),
        ])
    );
    assert_eq!(fetches.load(Ordering::SeqCst), 0);
}

/// Serves a shared in-memory backend through stores that reject I/O once the
/// test marks credentials expired, unless the accessor captured when the store
/// was built vends the refreshed credential.
#[derive(Debug)]
struct CredentialCheckingProvider {
    backend: Arc<dyn StorageBackend>,
    expired: Arc<AtomicBool>,
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for CredentialCheckingProvider {
    async fn new_backend(
        &self,
        base_path: url::Url,
        params: &ObjectStoreParams,
    ) -> Result<BackendConfig> {
        let mut config = BackendConfig::new(
            Arc::new(CredentialCheckingStore {
                backend: self.backend.clone(),
                accessor: params.get_accessor(),
                expired: self.expired.clone(),
            }),
            base_path.scheme(),
        );
        config.store_prefix =
            Some(self.calculate_object_store_prefix(&base_path, params.storage_options())?);
        if let Some(block_size) = params.block_size {
            config = config.with_block_size(block_size);
        }
        config.list_is_lexically_ordered = true;
        config.io_parallelism = 64;
        config.is_local = false;
        config.is_remote = true;
        Ok(config)
    }
}

#[derive(Debug)]
struct CredentialCheckingStore {
    backend: Arc<dyn StorageBackend>,
    accessor: Option<Arc<StorageOptionsAccessor>>,
    expired: Arc<AtomicBool>,
}

impl CredentialCheckingStore {
    async fn require_fresh_credentials(&self) -> OSResult<()> {
        if !self.expired.load(Ordering::SeqCst) {
            return Ok(());
        }
        let failure = |message: String| OSError::Generic {
            store: "credential-test",
            source: Box::new(std::io::Error::other(message)),
        };
        let Some(accessor) = self.accessor.as_ref() else {
            return Err(failure("primary backend has no accessor".to_string()));
        };
        let options = accessor
            .get_storage_options()
            .await
            .map_err(|source| OSError::Generic {
                store: "credential-test",
                source: Box::new(source),
            })?;
        match options.get(TEST_CREDENTIAL_KEY).map(String::as_str) {
            Some(REFRESHED_CREDENTIAL) => Ok(()),
            stale => Err(failure(format!(
                "primary backend still authenticates with {stale:?}"
            ))),
        }
    }
}

impl std::fmt::Display for CredentialCheckingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CredentialCheckingStore({})", self.backend)
    }
}

#[lance_derive::async_trait]
impl StorageBackend for CredentialCheckingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.require_fresh_credentials().await?;
        self.backend.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.require_fresh_credentials().await?;
        self.backend.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        self.require_fresh_credentials().await?;
        self.backend.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.require_fresh_credentials().await?;
        self.backend.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.backend.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.backend.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.backend.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.backend.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.backend.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> OSResult<()> {
        self.require_fresh_credentials().await?;
        self.backend.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> OSResult<()> {
        self.require_fresh_credentials().await?;
        self.backend.rename_opts(from, to, opts).await
    }
}

/// The accessor installed by `reconfigure` must reach the primary backend that
/// was already built, not only the handle's params. The Python `shallow_clone`
/// path builds the target store from static namespace credentials and only then
/// installs the refreshable namespace accessor; updating params alone leaves the
/// opened backend authenticating with the expired credentials.
#[tokio::test]
async fn test_reconfigure_installs_accessor_in_opened_primary_store() {
    #[derive(Debug)]
    struct OverrideBackend(Arc<dyn StorageBackend>);
    impl BackendWrapper for OverrideBackend {
        fn wrap(&self, _: &str, _: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            self.0.clone()
        }
    }

    let source_backend = memory_backend();
    let target_backend = memory_backend();
    let expired = Arc::new(AtomicBool::new(false));
    let fetches = Arc::new(AtomicUsize::new(0));

    let source_uri = "memory:///accessor-refresh-source";
    let target_uri = "credential-test:///accessor-refresh-target";
    let source_params = ObjectStoreParams {
        backend_wrappers: vec![Arc::new(OverrideBackend(source_backend))],
        ..Default::default()
    };
    let data = || {
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(8), BatchCount::from(1))
    };
    let mut source = Dataset::write(
        data(),
        source_uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            store_params: Some(source_params),
            commit_handler: Some(Arc::new(ConditionalPutCommitHandler)),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let expected = source.scan().try_into_batch().await.unwrap();

    source.session.store_registry().insert(
        "credential-test",
        Arc::new(CredentialCheckingProvider {
            backend: target_backend,
            expired: expired.clone(),
        }),
    );

    // The public binding forwards the namespace's initial temporary credentials
    // as a static accessor, so the clone's store is built from them.
    let initial_options = HashMap::from([
        (
            TEST_CREDENTIAL_KEY.to_string(),
            EXPIRED_CREDENTIAL.to_string(),
        ),
        ("expires_at_millis".to_string(), "0".to_string()),
    ]);
    let cloned = source
        .shallow_clone(
            target_uri,
            source.version().version,
            Some(ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(initial_options.clone()),
                )),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    // Credentials expire while the handle still holds the backend built above.
    expired.store(true, Ordering::SeqCst);

    let mut configured = cloned
        .reconfigure(DatasetRuntimeConfig {
            storage_options_accessor: Some(Arc::new(
                StorageOptionsAccessor::with_initial_and_provider(
                    initial_options,
                    Arc::new(RotatingStorageOptionsProvider {
                        fetches: fetches.clone(),
                    }),
                ),
            )),
            // The rebuild must keep the explicit block-size precedence too.
            block_size: Some(1024),
            ..Default::default()
        })
        .await
        .unwrap();

    assert_eq!(
        configured.storage_options_accessor().unwrap().accessor_id(),
        "shallow-clone-rotating-credentials"
    );
    assert_eq!(configured.table_state.object_store.block_size(), 1024);

    // A real metadata read through the primary backend must refresh credentials.
    let versions = configured.versions().await.unwrap();
    assert_eq!(
        versions
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        fetches.load(Ordering::SeqCst),
        1,
        "primary metadata reads must consult the refreshed accessor exactly once"
    );

    // The primary backend itself was replaced, not only the handle's params.
    assert!(
        !Arc::ptr_eq(
            &cloned.table_state.object_store,
            &configured.table_state.object_store
        ),
        "reconfigure must replace the primary backend when the accessor changes"
    );

    // Shared source files keep their own bindings after the primary rebuild.
    assert_eq!(configured.scan().try_into_batch().await.unwrap(), expected);

    // Commits and refs use the rebuilt backend too.
    configured.delete("id < 2").await.unwrap();
    configured
        .tags()
        .create("after-reconfigure", configured.version().version)
        .await
        .unwrap();
    assert_eq!(
        configured
            .tags()
            .get("after-reconfigure")
            .await
            .unwrap()
            .version,
        configured.version().version
    );
    assert_eq!(configured.count_rows(None).await.unwrap(), 6);
}

// Helper: count files under a dataset directory (data/_indices/_deletions)
async fn count_files(store: &ObjectStore, root: &Path, prefix: &str) -> usize {
    use futures::StreamExt;
    let dir = root.clone().join(prefix);
    let mut stream = store.read_dir_all(&dir, None);
    let mut count: usize = 0;
    while stream.next().await.transpose().unwrap().is_some() {
        count += 1;
    }
    count
}

#[rstest]
#[tokio::test]
async fn test_shallow_clone_with_hybrid_paths(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_dir = TempStdDir::default();
    let base_dir = test_dir.join("base");
    let test_uri = base_dir.to_str().unwrap();
    let clone_dir = test_dir.join("clone");
    let cloned_uri = clone_dir.to_str().unwrap();

    // Generate consistent test data batches
    let generate_data = |prefix: &str, start_id: i32, row_count: u64| {
        gen_batch()
            .col("id", array::step_custom::<Int32Type>(start_id, 1))
            .col("value", array::fill_utf8(format!("{prefix}_data")))
            .into_reader_rows(RowCount::from(row_count), BatchCount::from(1))
    };

    // Reusable dataset writer with configurable mode
    async fn write_dataset(
        uri: &str,
        data_reader: impl RecordBatchReader + Send + 'static,
        mode: WriteMode,
        version: LanceFileVersion,
    ) -> Dataset {
        let params = WriteParams {
            max_rows_per_file: 100,
            max_rows_per_group: 20,
            data_storage_version: Some(version),
            mode,
            ..Default::default()
        };
        Dataset::write(data_reader, uri, Some(params))
            .await
            .unwrap()
    }

    // Unified dataset scanning and row counting
    async fn collect_rows(dataset: &Dataset) -> (usize, Vec<RecordBatch>) {
        let batches = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        (batches.iter().map(|b| b.num_rows()).sum(), batches)
    }

    // Create initial dataset
    let mut dataset = write_dataset(
        test_uri,
        generate_data("initial", 0, 50),
        WriteMode::Create,
        data_storage_version,
    )
    .await;

    // Store original state for comparison
    let original_version = dataset.version().version;
    let original_fragment_count = dataset.fragments().len();

    // Create tag and shallow clone
    dataset
        .tags()
        .create("test_tag", original_version)
        .await
        .unwrap();
    let cloned_dataset = dataset
        .shallow_clone(cloned_uri, "test_tag", None)
        .await
        .unwrap();

    // Verify cloned dataset state
    let (cloned_rows, _) = collect_rows(&cloned_dataset).await;
    assert_eq!(cloned_rows, 50);
    assert_eq!(cloned_dataset.version().version, original_version);

    // Append data to cloned dataset
    let updated_cloned = write_dataset(
        cloned_uri,
        generate_data("cloned_new", 50, 30),
        WriteMode::Append,
        data_storage_version,
    )
    .await;

    // Verify updated cloned dataset
    let (updated_cloned_rows, updated_batches) = collect_rows(&updated_cloned).await;
    assert_eq!(updated_cloned_rows, 80);
    assert_eq!(updated_cloned.version().version, original_version + 1);

    // Append data to original dataset
    let updated_original = write_dataset(
        test_uri,
        generate_data("original_new", 50, 25),
        WriteMode::Append,
        data_storage_version,
    )
    .await;

    // Verify updated original dataset
    let (original_rows, _) = collect_rows(&updated_original).await;
    assert_eq!(original_rows, 75);
    assert_eq!(updated_original.version().version, original_version + 1);

    // Final validations
    // Verify cloned dataset isolation
    let final_cloned = Dataset::open(cloned_uri).await.unwrap();
    let (final_cloned_rows, _) = collect_rows(&final_cloned).await;

    // Data integrity check
    let combined_batch = concat_batches(&updated_batches[0].schema(), &updated_batches).unwrap();
    assert_eq!(combined_batch.column_by_name("id").unwrap().len(), 80);
    assert_eq!(combined_batch.column_by_name("value").unwrap().len(), 80);

    // Fragment count validation
    assert_eq!(
        updated_original.fragments().len(),
        original_fragment_count + 1
    );
    assert_eq!(final_cloned.fragments().len(), original_fragment_count + 1);

    // Final assertions
    assert_eq!(final_cloned_rows, 80);
    assert_eq!(final_cloned.version().version, original_version + 1);
}

#[rstest]
#[tokio::test]
async fn test_shallow_clone_multiple_times(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let append_row_count = 36;

    // Async dataset writer function
    async fn write_dataset(
        dest: impl Into<WriteDestination<'_>>,
        row_count: u64,
        mode: WriteMode,
        version: LanceFileVersion,
    ) -> Dataset {
        let data = gen_batch()
            .col("index", array::step::<Int32Type>())
            .col("category", array::fill_utf8("base".to_string()))
            .col("score", array::step_custom::<Float32Type>(1.0, 0.5));
        Dataset::write(
            data.into_reader_rows(RowCount::from(row_count), BatchCount::from(1)),
            dest,
            Some(WriteParams {
                max_rows_per_file: 60,
                max_rows_per_group: 12,
                mode,
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    let mut current_dataset = write_dataset(
        &test_uri,
        append_row_count,
        WriteMode::Create,
        data_storage_version,
    )
    .await;

    let test_round = 3;
    // Generate clone paths
    let clone_paths = (1..=test_round)
        .map(|i| format!("{}/clone{}", test_uri, i))
        .collect::<Vec<_>>();
    let mut cloned_datasets = Vec::with_capacity(test_round);

    // Unified cloning procedure, write a fragment to each cloned dataset.
    for path in clone_paths.iter() {
        current_dataset
            .tags()
            .create("v1", current_dataset.latest_version_id().await.unwrap())
            .await
            .unwrap();

        current_dataset = current_dataset
            .shallow_clone(path, "v1", None)
            .await
            .unwrap();
        current_dataset = write_dataset(
            Arc::new(current_dataset),
            append_row_count,
            WriteMode::Append,
            data_storage_version,
        )
        .await;
        cloned_datasets.push(current_dataset.clone());
    }

    // Validation function
    async fn validate_dataset(
        dataset: &Dataset,
        expected_rows: usize,
        expected_fragments_count: usize,
        expected_base_paths_count: usize,
    ) {
        let batches = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, expected_rows);
        assert_eq!(dataset.fragments().len(), expected_fragments_count);
        assert_eq!(
            dataset.manifest().base_paths.len(),
            expected_base_paths_count
        );
    }

    // Verify cloned datasets row count, fragment count, base_path count
    for (i, ds) in cloned_datasets.iter().enumerate() {
        validate_dataset(ds, 36 * (i + 2), i + 2, i + 1).await;
    }

    // Verify original dataset row count, fragment count, base_path count
    let original = Dataset::open(&test_uri).await.unwrap();
    validate_dataset(&original, 36, 1, 0).await;
}

/// A chained shallow clone (A -> B -> C) must not restamp an index entry that
/// already references an earlier base. `Manifest::shallow_clone` carries the
/// source's `base_paths` over under the same ids, so an index whose files live
/// in A keeps `base_id = 0` through every hop; unconditionally restamping it
/// to the newly assigned id would point C at B's `_indices/`, where the files
/// do not exist, and break indexed queries of every index type.
#[tokio::test]
async fn test_chained_shallow_clone_keeps_index_base() {
    let test_dir = TempStrDir::default();
    let a_uri = format!("{}/a", test_dir.as_str());
    let b_uri = format!("{}/b", test_dir.as_str());
    let c_uri = format!("{}/c", test_dir.as_str());

    // A: two fragments with a committed scalar index; the index files live
    // only in A's `_indices/`.
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let mut dataset_a = Dataset::write(
        data,
        a_uri.as_str(),
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset_a
        .create_index(
            &["i"],
            IndexType::Scalar,
            Some("i_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let index_base = |dataset: &Dataset, indices: &[lance_table::format::IndexMetadata]| {
        let index = indices.iter().find(|idx| idx.name == "i_idx").unwrap();
        (index.base_id, dataset.manifest().base_paths.clone())
    };

    // First hop: A's own entry gets the newly assigned base (the control).
    let a_version = dataset_a.version().version;
    let mut dataset_b = dataset_a
        .shallow_clone(b_uri.as_str(), a_version, None)
        .await
        .unwrap();
    let b_indices = dataset_b.load_indices().await.unwrap();
    let (b_base_id, b_base_paths) = index_base(&dataset_b, &b_indices);
    assert_eq!(b_base_id, Some(0));
    assert_eq!(b_base_paths.len(), 1);
    assert_eq!(b_base_paths[&0].path, a_uri);
    assert_eq!(
        dataset_b
            .count_rows(Some("i = 3".to_string()))
            .await
            .unwrap(),
        1
    );

    // Second hop: the already-stamped entry keeps referencing A through the
    // carried base path instead of being restamped onto B.
    let b_version = dataset_b.version().version;
    let dataset_c = dataset_b
        .shallow_clone(c_uri.as_str(), b_version, None)
        .await
        .unwrap();
    let c_indices = dataset_c.load_indices().await.unwrap();
    let (c_base_id, c_base_paths) = index_base(&dataset_c, &c_indices);
    assert_eq!(c_base_id, Some(0));
    assert_eq!(c_base_paths.len(), 2);
    assert_eq!(c_base_paths[&0].path, a_uri);
    assert_eq!(c_base_paths[&1].path, b_uri);

    // The indexed query resolves the index files from A.
    assert_eq!(
        dataset_c
            .count_rows(Some("i = 3".to_string()))
            .await
            .unwrap(),
        1
    );
    assert_eq!(dataset_c.count_rows(None).await.unwrap(), 8);
}

#[rstest]
#[tokio::test]
async fn test_self_dataset_append(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];

    let mut write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut ds = Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(20..40))],
        )
        .unwrap(),
    ];
    write_params.mode = WriteMode::Append;
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());

    ds.append(batches, Some(write_params.clone()))
        .await
        .unwrap();

    let expected_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..40))],
    )
    .unwrap();

    let actual_ds = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(actual_ds.version().version, 2);
    // validate fragment ids
    assert_eq!(actual_ds.fragments().len(), 2);
    assert_eq!(
        actual_ds
            .fragments()
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        (0..2).collect::<Vec<_>>()
    );

    let actual_schema = ArrowSchema::from(actual_ds.schema());
    assert_eq!(&actual_schema, schema.as_ref());

    let actual_batches = actual_ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    // sort
    let actual_batch = concat_batches(&schema, &actual_batches).unwrap();
    let idx_arr = actual_batch.column_by_name("i").unwrap();
    let sorted_indices = sort_to_indices(idx_arr, None, None).unwrap();
    let struct_arr: StructArray = actual_batch.into();
    let sorted_arr = arrow_select::take::take(&struct_arr, &sorted_indices, None).unwrap();

    let expected_struct_arr: StructArray = expected_batch.into();
    assert_eq!(&expected_struct_arr, as_struct_array(sorted_arr.as_ref()));

    actual_ds.validate().await.unwrap();
}

#[rstest]
#[tokio::test]
async fn test_self_dataset_append_schema_different(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];

    let other_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int64,
        false,
    )]));
    let other_batches = vec![
        RecordBatch::try_new(
            other_schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];

    let mut write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let mut ds = Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    write_params.mode = WriteMode::Append;
    let other_batches =
        RecordBatchIterator::new(other_batches.into_iter().map(Ok), other_schema.clone());

    let result = ds.append(other_batches, Some(write_params.clone())).await;
    // Error because schema is different
    assert!(matches!(result, Err(Error::SchemaMismatch { .. })))
}

#[rstest]
#[tokio::test]
async fn append_dictionary(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // We store the dictionary as part of the schema, so we check that the
    // dictionary is consistent between appends.

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "x",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        false,
    )]));
    let dictionary = Arc::new(StringArray::from(vec!["a", "b"]));
    let indices = Int8Array::from(vec![0, 1, 0]);
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                Int8DictionaryArray::try_new(indices, dictionary.clone()).unwrap(),
            )],
        )
        .unwrap(),
    ];

    let test_uri = TempStrDir::default();
    let mut write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    // create a new one with same dictionary
    let indices = Int8Array::from(vec![1, 0, 1]);
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                Int8DictionaryArray::try_new(indices, dictionary).unwrap(),
            )],
        )
        .unwrap(),
    ];

    // Write to dataset (successful)
    write_params.mode = WriteMode::Append;
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    // Create a new one with *different* dictionary
    let dictionary = Arc::new(StringArray::from(vec!["d", "c"]));
    let indices = Int8Array::from(vec![1, 0, 1]);
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                Int8DictionaryArray::try_new(indices, dictionary).unwrap(),
            )],
        )
        .unwrap(),
    ];

    // Try write to dataset (fails with legacy format)
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let result = Dataset::write(batches, &test_uri, Some(write_params)).await;
    if data_storage_version == LanceFileVersion::Legacy {
        assert!(result.is_err());
    } else {
        assert!(result.is_ok());
    }
}

#[rstest]
#[case::appended_null_value(
    (0..=i8::MAX)
        .map(|value| Some(format!("value-{value}")))
        .collect(),
    (0..=i8::MAX).map(Some).chain([None]).collect()
)]
#[case::existing_unaddressable_null_value(
    (0..130)
        .map(|value| (value != 129).then(|| format!("value-{value}")))
        .collect(),
    vec![Some(0_i8), None]
)]
#[tokio::test]
async fn write_rejects_dictionary_null_index_outside_declared_key_range(
    #[case] values: Vec<Option<String>>,
    #[case] indices: Vec<Option<i8>>,
) {
    let dictionary = Arc::new(StringArray::from(values));
    let indices = Int8Array::from(indices);
    let dictionary = Int8DictionaryArray::try_new(indices, dictionary).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        dictionary.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap();

    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_0),
            ..Default::default()
        }),
    )
    .await
    .expect_err("the widened indices cannot be represented by Int8");

    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("dictionary indices use 32 bits but the declared Int8 key type uses 8 bits")
    );
}

#[rstest]
#[case::appended_null("v10.0.0/wide_dictionary/appended_null.lance", 128, 2, 2)]
#[case::merged_chunks("v13.0.0/wide_dictionary/merged_chunks.lance", 100, 2, 2)]
#[case::compacted("v13.0.0/wide_dictionary/compacted.lance", 100, 1, 1)]
#[tokio::test]
async fn read_historical_widened_dictionary(
    #[case] fixture: &str,
    #[case] values_per_chunk: usize,
    #[case] repetitions: usize,
    #[case] fragments: usize,
    #[values(64, 1024)] batch_size: usize,
) {
    let directory = copy_test_data_to_tmp(fixture).unwrap();
    let dataset = Dataset::open(&directory.path_str()).await.unwrap();
    assert_eq!(dataset.count_fragments(), fragments);
    let chunks = if values_per_chunk == 128 { 1 } else { 2 };
    let expected = (0..repetitions)
        .flat_map(|_| {
            (0..chunks).flat_map(|chunk| {
                (chunk * values_per_chunk..(chunk + 1) * values_per_chunk)
                    .map(|i| Some(format!("v{i}")))
                    .chain([None])
            })
        })
        .collect::<Vec<_>>();
    let mut stream = dataset
        .scan()
        .batch_size(batch_size)
        .try_into_stream()
        .await
        .unwrap();
    let mut actual = Vec::with_capacity(expected.len());
    while let Some(batch) = stream.try_next().await.unwrap() {
        assert!(batch.num_rows() <= batch_size.min(128));
        assert_eq!(
            batch["d"].data_type(),
            &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8))
        );
        let values = arrow::compute::cast(&batch["d"], &DataType::Utf8).unwrap();
        actual.extend(
            as_string_array(&values)
                .iter()
                .map(|value| value.map(str::to_owned)),
        );
    }
    assert_eq!(actual, expected);

    // Sparse reads must remap the stored keys even when only high positions in
    // the page dictionary are selected, and must preserve the in-band null.
    let indices = [expected.len() as u64 - 2, expected.len() as u64 - 1, 0];
    let batch = dataset
        .take(&indices, Arc::new(dataset.schema().clone()))
        .await
        .unwrap();
    let values = arrow::compute::cast(&batch["d"], &DataType::Utf8).unwrap();
    let expected = indices.map(|i| expected[i as usize].as_deref());
    assert_eq!(
        as_string_array(&values),
        &StringArray::from(Vec::from(expected))
    );
}

/// Each batch carries the same 127-value Int8 dictionary, about 12.7 MB of values,
/// so the writer flushes it as its own page (a column is flushed once it buffers
/// `cache_bytes_per_column`, 8 MiB by default).  A scan batch over both pages then
/// concatenates two decoded dictionaries.
#[rstest]
#[tokio::test]
async fn scan_dictionary_batches_spanning_pages(
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1)] version: LanceFileVersion,
) {
    let values = Arc::new(StringArray::from(
        (0..127)
            .map(|i| format!("{i:03}{}", "x".repeat(100_000)))
            .collect::<Vec<_>>(),
    ));
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    let batches = (0..2)
        .map(|batch| {
            let keys = Int8Array::from(
                (0..127)
                    .map(|i| (i % 10 != 3).then_some((i + batch) % 127))
                    .collect::<Vec<_>>(),
            );
            let dictionary = Int8DictionaryArray::try_new(keys, values.clone()).unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap()
        })
        .collect::<Vec<_>>();
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches.clone().into_iter().map(Ok), schema.clone()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut scanner = dataset.scan();
    scanner.batch_size(254);
    let actual = scanner.try_into_batch().await.unwrap();

    let expected = concat_batches(&schema, &batches).unwrap();
    let as_utf8 = |batch: &RecordBatch| arrow_cast::cast(&batch["d"], &DataType::Utf8).unwrap();
    assert_eq!(actual["d"].data_type(), expected["d"].data_type());
    assert!(
        as_utf8(&actual).as_ref() == as_utf8(&expected).as_ref(),
        "scanned dictionary values differ from the written ones"
    );
}

/// Int8 dictionary batches of 100 values starting at 0, 28 and 128: the first two hold
/// exactly the 128 values Int8 keys address, so the writer starts a new file for the third.
#[rstest]
#[tokio::test]
async fn write_splits_files_before_dictionary_outgrows_key_type(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
    #[values(false, true)] is_compaction: bool,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    let batches = [0, 28, 128]
        .into_iter()
        .map(|start| {
            let values =
                StringArray::from_iter_values((start..start + 100).map(|i| format!("v{i}")));
            let keys = Int8Array::from_iter_values((0..100).cycle().take(1000));
            let dictionary = Int8DictionaryArray::try_new(keys, Arc::new(values)).unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap()
        })
        .collect::<Vec<_>>();
    let params = || {
        Some(WriteParams {
            data_storage_version: Some(version),
            enable_stable_row_ids,
            ..Default::default()
        })
    };
    let reader = |batches: Vec<RecordBatch>| {
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone())
    };

    let dataset = if is_compaction {
        let mut dataset = Dataset::write(reader(vec![batches[0].clone()]), "memory://", params())
            .await
            .unwrap();
        for batch in &batches[1..] {
            dataset
                .append(reader(vec![batch.clone()]), None)
                .await
                .unwrap();
        }
        let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        assert_eq!((metrics.fragments_removed, metrics.fragments_added), (3, 2));
        dataset
    } else {
        Dataset::write(reader(batches.clone()), "memory://", params())
            .await
            .unwrap()
    };

    let rows_per_fragment = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.metadata().physical_rows)
        .collect::<Vec<_>>();
    assert_eq!(rows_per_fragment, [Some(2000), Some(1000)]);
    // The files' dictionaries cannot share one Int8 array, so compare the values as strings.
    let as_utf8 = |batch: &RecordBatch| arrow_cast::cast(&batch["d"], &DataType::Utf8).unwrap();
    let actual = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(
        actual
            .iter()
            .all(|batch| batch["d"].data_type() == schema.field(0).data_type())
    );
    let concat_utf8 = |batches: &[RecordBatch]| {
        let arrays = batches.iter().map(as_utf8).collect::<Vec<_>>();
        let arrays = arrays
            .iter()
            .map(|array| array.as_ref())
            .collect::<Vec<_>>();
        arrow_select::concat::concat(&arrays).unwrap()
    };
    assert_eq!(
        concat_utf8(&actual).as_ref(),
        concat_utf8(&batches).as_ref()
    );
    dataset.validate().await.unwrap();
}

/// The same split for a dictionary under a Map, which the encoder merges per page
/// like any other dictionary. Map columns need file version 2.2.
#[rstest]
#[tokio::test]
async fn write_splits_files_before_map_dictionary_outgrows_key_type(
    #[values(false, true)] is_compaction: bool,
) {
    let batches = [0, 28, 128]
        .into_iter()
        .map(|start| {
            let mut builder = MapBuilder::new(
                None,
                StringBuilder::new(),
                StringDictionaryBuilder::<Int8Type>::new(),
            );
            for i in (start..start + 100).cycle().take(1000) {
                builder.keys().append_value("k");
                builder.values().append_value(format!("v{i}"));
                builder.append(true).unwrap();
            }
            RecordBatch::try_from_iter([("m", Arc::new(builder.finish()) as ArrayRef)]).unwrap()
        })
        .collect::<Vec<_>>();
    let schema = batches[0].schema();
    let params = || {
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        })
    };
    let reader = |batches: Vec<RecordBatch>| {
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone())
    };

    let dataset = if is_compaction {
        let mut dataset = Dataset::write(reader(vec![batches[0].clone()]), "memory://", params())
            .await
            .unwrap();
        for batch in &batches[1..] {
            dataset
                .append(reader(vec![batch.clone()]), None)
                .await
                .unwrap();
        }
        let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        assert_eq!((metrics.fragments_removed, metrics.fragments_added), (3, 2));
        dataset
    } else {
        Dataset::write(reader(batches.clone()), "memory://", params())
            .await
            .unwrap()
    };
    let rows_per_fragment = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.metadata().physical_rows)
        .collect::<Vec<_>>();
    assert_eq!(rows_per_fragment, [Some(2000), Some(1000)]);

    // The files' dictionaries cannot share one Int8 array, so compare the values as strings.
    let map_values = |batch: &RecordBatch| {
        arrow_cast::cast(batch["m"].as_map().values(), &DataType::Utf8).unwrap()
    };
    let actual = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let dictionary_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    assert!(
        actual
            .iter()
            .all(|batch| batch["m"].as_map().values().data_type() == &dictionary_type)
    );
    let actual = actual.iter().map(map_values).collect::<Vec<_>>();
    let expected = batches.iter().map(map_values).collect::<Vec<_>>();
    let concat = |arrays: &[ArrayRef]| {
        let arrays = arrays
            .iter()
            .map(|array| array.as_ref())
            .collect::<Vec<_>>();
        arrow_select::concat::concat(&arrays).unwrap()
    };
    assert_eq!(concat(&actual).as_ref(), concat(&expected).as_ref());
    dataset.validate().await.unwrap();
}

/// Int8 dictionary fragments of 100 values each with no values in common: no two fit
/// one file, so compaction rewrites them into as many fragments as it read. Later runs
/// must not rewrite them again until a commit changes the dataset.
#[rstest]
#[tokio::test]
async fn compaction_skips_fragments_dictionary_keeps_apart(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    let batch = |start: usize| {
        let values = StringArray::from_iter_values((start..start + 100).map(|i| format!("v{i}")));
        let keys = Int8Array::from_iter_values((0..100).cycle().take(1000));
        let dictionary = Int8DictionaryArray::try_new(keys, Arc::new(values)).unwrap();
        RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap()
    };
    let reader = |batch: RecordBatch| RecordBatchIterator::new([Ok(batch)], schema.clone());
    let params = WriteParams {
        data_storage_version: Some(version),
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader(batch(0)), "memory://", Some(params))
        .await
        .unwrap();
    for start in [100, 200] {
        dataset.append(reader(batch(start)), None).await.unwrap();
    }
    let compact = async |dataset: &mut Dataset| {
        let metrics = compact_files(dataset, CompactionOptions::default(), None)
            .await
            .unwrap();
        (metrics.fragments_removed, metrics.fragments_added)
    };
    let data_files = |dataset: &Dataset| {
        dataset
            .get_fragments()
            .iter()
            .flat_map(|fragment| {
                fragment
                    .metadata()
                    .files
                    .iter()
                    .map(|file| file.path.clone())
            })
            .collect::<Vec<_>>()
    };

    assert_eq!(compact(&mut dataset).await, (3, 3));
    let rewritten = data_files(&dataset);
    let version_after_rewrite = dataset.version().version;
    assert_eq!(compact(&mut dataset).await, (0, 0));
    assert_eq!(compact(&mut dataset).await, (0, 0));
    assert_eq!(data_files(&dataset), rewritten);
    assert_eq!(dataset.version().version, version_after_rewrite);

    // A delete is a newer commit: the fragments are planned again, and the rewrite
    // drops the deleted rows from their files.
    dataset.delete("d = 'v0'").await.unwrap();
    assert_eq!(compact(&mut dataset).await, (3, 3));
    assert!(
        dataset
            .get_fragments()
            .iter()
            .all(|fragment| fragment.metadata().deletion_file.is_none())
    );
    assert_eq!(compact(&mut dataset).await, (0, 0));

    // New rows that share the last fragment's values can join it.
    dataset.append(reader(batch(200)), None).await.unwrap();
    assert_eq!(compact(&mut dataset).await, (4, 3));
    let rows_per_fragment = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.metadata().physical_rows)
        .collect::<Vec<_>>();
    assert_eq!(rows_per_fragment, [Some(990), Some(1000), Some(2000)]);

    // The files' dictionaries cannot share one Int8 array, so compare the values as strings.
    let actual = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .map_ok(|batch| arrow_cast::cast(&batch["d"], &DataType::Utf8).unwrap())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = arrow_select::concat::concat(
        &actual
            .iter()
            .map(|array| array.as_ref())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let expected = StringArray::from_iter_values(
        [0, 100, 200, 200]
            .into_iter()
            .flat_map(|start| (0..1000).map(move |i| format!("v{}", start + i % 100)))
            .filter(|value| value != "v0")
            .collect::<Vec<_>>(),
    );
    assert_eq!(as_string_array(&actual), &expected);
    dataset.validate().await.unwrap();
}

/// Two fragments over the same 100 Int8 dictionary values, with 20 of them deleted,
/// rewritten into two fragments only because of a small row target. A later run with a
/// larger target must still merge them: their dictionaries fit one file.
#[rstest]
#[tokio::test]
async fn compaction_merges_rewritten_fragments_whose_dictionaries_fit(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    let reader = |rows: usize| {
        let values = StringArray::from_iter_values((0..100).map(|i| format!("v{i}")));
        let keys = Int8Array::from_iter_values((0..100).cycle().take(rows));
        let dictionary = Int8DictionaryArray::try_new(keys, Arc::new(values)).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap();
        RecordBatchIterator::new([Ok(batch)], schema.clone())
    };
    let params = WriteParams {
        data_storage_version: Some(version),
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader(3000), "memory://", Some(params))
        .await
        .unwrap();
    dataset.append(reader(500), None).await.unwrap();
    let deleted = (0..20).map(|i| format!("'v{i}'")).collect::<Vec<_>>();
    dataset
        .delete(&format!("d IN ({})", deleted.join(", ")))
        .await
        .unwrap();
    let mut compact = async |options: CompactionOptions| {
        let metrics = compact_files(&mut dataset, options, None).await.unwrap();
        (metrics.fragments_removed, metrics.fragments_added)
    };

    let small_target = CompactionOptions {
        target_rows_per_fragment: 1000,
        ..Default::default()
    };
    assert_eq!(compact(small_target).await, (2, 2));
    assert_eq!(compact(CompactionOptions::default()).await, (2, 1));
    assert_eq!(compact(CompactionOptions::default()).await, (0, 0));
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2800);
    dataset.validate().await.unwrap();
}

/// Only the boundary between two rewritten fragments whose dictionaries cannot share a
/// file is held back: each of them can still merge with its other neighbor.
#[rstest]
#[tokio::test]
async fn compaction_merges_across_boundaries_dictionary_does_not_split(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    let reader = |start: usize, rows: usize| {
        let values = StringArray::from_iter_values((start..start + 100).map(|i| format!("v{i}")));
        let keys = Int8Array::from_iter_values((0..100).cycle().take(rows));
        let dictionary = Int8DictionaryArray::try_new(keys, Arc::new(values)).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap();
        RecordBatchIterator::new([Ok(batch)], schema.clone())
    };
    let params = WriteParams {
        data_storage_version: Some(version),
        ..Default::default()
    };
    // Fragments A, B, C, A over three disjoint sets of 100 values; C is already full.
    let mut dataset = Dataset::write(reader(0, 1000), "memory://", Some(params))
        .await
        .unwrap();
    for (start, rows) in [(100, 1000), (200, 2000), (0, 1000)] {
        dataset.append(reader(start, rows), None).await.unwrap();
    }
    let mut compact = async || {
        let options = CompactionOptions {
            target_rows_per_fragment: 2000,
            ..Default::default()
        };
        let metrics = compact_files(&mut dataset, options, None).await.unwrap();
        (metrics.fragments_removed, metrics.fragments_added)
    };

    // The rewrite leaves the fragments in the order C, A, A, B.
    assert_eq!(compact().await, (2, 2));
    // The two A fragments merge; only the boundary between A and B is held back.
    assert_eq!(compact().await, (2, 1));
    assert_eq!(compact().await, (0, 0));
    let mut fragment_rows = Vec::new();
    for fragment in dataset.get_fragments() {
        fragment_rows.push(fragment.count_rows(None).await.unwrap());
    }
    assert_eq!(fragment_rows, [2000, 1000, 2000]);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 5000);
    dataset.validate().await.unwrap();
}

/// A file finished early for its dictionary leaves the input's row-limit cuts out of line
/// with the files. The next file must still stop at `max_rows_per_file` rows.
#[rstest]
#[tokio::test]
async fn write_keeps_max_rows_per_file_after_dictionary_close(
    #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
) {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
        true,
    )]));
    // 150-row batches over 100 values each; the second and third share theirs, so the
    // first file closes at 150 rows and the second holds no more than 128 values.
    let batches = ["a", "b", "b"]
        .into_iter()
        .map(|prefix| {
            let values = StringArray::from_iter_values((0..100).map(|i| format!("{prefix}{i}")));
            let keys = Int8Array::from_iter_values((0..100).cycle().take(150));
            let dictionary = Int8DictionaryArray::try_new(keys, Arc::new(values)).unwrap();
            RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap()
        })
        .collect::<Vec<_>>();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let params = WriteParams {
        data_storage_version: Some(version),
        max_rows_per_file: 200,
        ..Default::default()
    };
    let dataset = Dataset::write(reader, "memory://", Some(params))
        .await
        .unwrap();

    let rows_per_fragment = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.metadata().physical_rows)
        .collect::<Vec<_>>();
    assert_eq!(rows_per_fragment, [Some(150), Some(200), Some(100)]);
    dataset.validate().await.unwrap();
}

/// `dict:{value}:{index}:false` cannot express a value type whose own logical
/// string carries ':', so `Schema::try_from` used to panic on the way in rather
/// than rejecting the write.
#[tokio::test]
async fn write_rejects_dictionary_value_type_that_has_no_logical_type() {
    let values = Decimal128Array::from(vec![Some(100), Some(200), Some(300)])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let indices = UInt8Array::from(vec![0, 1, 2, 1]);
    let dictionary = UInt8DictionaryArray::try_new(indices, Arc::new(values)).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "d",
        dictionary.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(dictionary)]).unwrap();

    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .expect_err("a decimal-valued dictionary has no parseable logical type");

    assert!(matches!(error, Error::Schema { .. }));
    assert!(error.to_string().contains("does not parse back"));
}

/// Unscaled values covering nulls, both signs and the largest magnitude each
/// precision allows.
fn decimal32_and_decimal64_batch(rows: Range<i64>) -> RecordBatch {
    let value = |i: i64, max: i64| match i % 5 {
        0 => None,
        1 => Some(max),
        2 => Some(-max),
        _ => Some(i * 37 - 500),
    };
    let d32 = Decimal32Array::from_iter(
        rows.clone()
            .map(|i| value(i, 999_999_999).map(|v| v as i32)),
    )
    .with_precision_and_scale(9, 2)
    .unwrap();
    let d64 = Decimal64Array::from_iter(rows.map(|i| value(i, 999_999_999_999_999_999)))
        .with_precision_and_scale(18, 3)
        .unwrap();
    RecordBatch::try_from_iter([
        ("d32", Arc::new(d32) as ArrayRef),
        ("d64", Arc::new(d64) as ArrayRef),
    ])
    .unwrap()
}

#[tokio::test]
async fn decimal32_and_decimal64_round_trip_on_2_3() {
    let test_uri = TempStrDir::default();
    let batch = decimal32_and_decimal64_batch(0..1000);
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_3),
        max_rows_per_file: 300,
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &test_uri,
        Some(params),
    )
    .await
    .unwrap();

    // Reopening parses the stored `decimal:32` and `decimal:64` logical types.
    let dataset = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 4);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), batch);

    let indices = [0, 1, 2, 299, 300, 999];
    let taken = dataset
        .take(&indices, Arc::new(dataset.schema().clone()))
        .await
        .unwrap();
    let expected = arrow_select::take::take_record_batch(
        &batch,
        &UInt32Array::from_iter_values(indices.iter().map(|&i| i as u32)),
    )
    .unwrap();
    assert_eq!(taken, expected);

    // Every non-null `d64` exceeds the integer, which is outside its precision.
    let mut scan = dataset.scan();
    scan.filter("d32 < 0 AND d64 > -999999999999999999")
        .unwrap();
    let filtered = scan.try_into_batch().await.unwrap();
    let expected_rows = (0..1000_i64)
        .filter(|i| match i % 5 {
            0 | 1 => false,
            2 => true,
            _ => i * 37 - 500 < 0,
        })
        .count();
    assert_eq!(filtered.num_rows(), expected_rows);
}

/// Committing 2.3 files over a legacy dataset publishes the files' version, so
/// the commit-time check must accept their Decimal32 and Decimal64 columns.
#[tokio::test]
async fn overwrite_legacy_dataset_with_decimal32_and_decimal64_files() {
    let test_uri = TempStrDir::default();
    let ids =
        RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef)])
            .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(ids.clone())], ids.schema()),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V1
    );

    let batch = decimal32_and_decimal64_batch(1..5);
    let params = WriteParams {
        mode: WriteMode::Overwrite,
        data_storage_version: Some(LanceFileVersion::V2_3),
        ..Default::default()
    };
    let dataset = Arc::new(dataset);
    let transaction = InsertBuilder::new(dataset.clone())
        .with_params(&params)
        .execute_uncommitted(vec![batch.clone()])
        .await
        .unwrap();
    CommitBuilder::new(dataset)
        .execute(transaction)
        .await
        .unwrap();

    let dataset = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V2_3
    );
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), batch);
}

/// The schema spec makes every commit whose schema holds a Decimal32 or Decimal64
/// field set both bits, so a commit that opts out of recomputing flags still
/// publishes them.
#[tokio::test]
async fn commit_without_auto_set_flags_keeps_decimal32_and_decimal64_bits() {
    let test_uri = TempStrDir::default();
    let batch = decimal32_and_decimal64_batch(0..10);
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.reader_feature_flags &= !feature_flags::FLAG_DECIMAL32_AND_DECIMAL64;
    manifest.writer_feature_flags &= !feature_flags::FLAG_DECIMAL32_AND_DECIMAL64;
    manifest.version += 1;
    write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        true,
    )
    .await
    .unwrap();

    let published = read_manifest(
        dataset.table_state.object_store.as_ref(),
        &dataset
            .table_state
            .commit_handler
            .resolve_latest_location(
                &dataset.table_state.base,
                dataset.table_state.object_store.as_ref(),
            )
            .await
            .unwrap()
            .path,
        None,
    )
    .await
    .unwrap();
    assert_eq!(published.version, manifest.version);
    for flags in [
        published.reader_feature_flags,
        published.writer_feature_flags,
    ] {
        assert_ne!(flags & feature_flags::FLAG_DECIMAL32_AND_DECIMAL64, 0);
    }
    Dataset::open(&test_uri).await.unwrap();
}

/// `with_data_type` does not check the precision, and Arrow allows a negative
/// scale, so the write must reject both rather than store a type later filters
/// cannot plan.
#[rstest]
#[case::precision_beyond_width(DataType::Decimal32(10, 2), "precision 10 is greater than max 9")]
#[case::negative_scale(DataType::Decimal32(5, -2), "scale -2 is negative")]
#[tokio::test]
async fn write_rejects_invalid_decimal32_type(#[case] data_type: DataType, #[case] expected: &str) {
    let values = Decimal32Array::from(vec![Some(1), None]).with_data_type(data_type);
    let batch = RecordBatch::try_from_iter([("d", Arc::new(values) as ArrayRef)]).unwrap();
    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::Schema { .. }), "{error}");
    assert!(error.to_string().contains(expected), "{error}");
}

/// Released readers of these versions reject the `decimal:32` and `decimal:64`
/// logical types, so the write must fail before it records them.
#[rstest]
#[tokio::test]
async fn write_rejects_decimal32_and_decimal64_before_2_3(
    #[values(
        LanceFileVersion::Legacy,
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2
    )]
    version: LanceFileVersion,
    #[values("d32", "d64")] column: &str,
) {
    // No nulls: the legacy format rejects null decimals on its own.
    let batch = decimal32_and_decimal64_batch(1..5);
    let batch = batch
        .project(&[batch.schema().index_of(column).unwrap()])
        .unwrap();
    let params = WriteParams {
        data_storage_version: Some(version),
        ..Default::default()
    };
    let error = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(params),
    )
    .await
    .unwrap_err();

    assert!(
        matches!(error, Error::InvalidInput { .. }),
        "{version:?}: {error}"
    );
    let message = error.to_string();
    let data_type = batch.schema().field(0).data_type().to_string();
    assert!(
        message.contains(&format!("'{column}'"))
            && message.contains(&data_type)
            && message.contains("require data storage version 2.3"),
        "{version:?}: {message}"
    );
}

#[rstest]
#[tokio::test]
async fn overwrite_dataset(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..20))],
        )
        .unwrap(),
    ];

    let mut write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let dataset = Dataset::write(batches, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(0));

    let new_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        DataType::Utf8,
        false,
    )]));
    let new_batches = vec![
        RecordBatch::try_new(
            new_schema.clone(),
            vec![Arc::new(StringArray::from_iter_values(
                (20..40).map(|v| v.to_string()),
            ))],
        )
        .unwrap(),
    ];
    write_params.mode = Overwrite;
    let new_batch_reader =
        RecordBatchIterator::new(new_batches.into_iter().map(Ok), new_schema.clone());
    let dataset = Dataset::write(new_batch_reader, &test_uri, Some(write_params.clone()))
        .await
        .unwrap();

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1);
    // Fragment ids continue from the dataset's high water mark after an
    // overwrite; they are never reused.
    assert_eq!(fragments[0].id(), 1);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(1));

    let actual_ds = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(actual_ds.version().version, 2);
    let actual_schema = ArrowSchema::from(actual_ds.schema());
    assert_eq!(&actual_schema, new_schema.as_ref());

    let actual_batches = actual_ds
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual_batch = concat_batches(&new_schema, &actual_batches).unwrap();

    assert_eq!(new_schema.clone(), actual_batch.schema());
    let arr = actual_batch.column_by_name("s").unwrap();
    assert_eq!(
        &StringArray::from_iter_values((20..40).map(|v| v.to_string())),
        as_string_array(arr)
    );
    assert_eq!(actual_ds.version().version, 2);

    // But we can still check out the first version
    let first_ver = DatasetBuilder::from_uri(&test_uri)
        .with_version(1)
        .load()
        .await
        .unwrap();
    assert_eq!(first_ver.version().version, 1);
    assert_eq!(&ArrowSchema::from(first_ver.schema()), schema.as_ref());
}

#[rstest]
#[tokio::test]
async fn test_fast_count_rows(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));

    let batches: Vec<RecordBatch> = (0..20)
        .map(|i| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(i * 20..(i + 1) * 20))],
            )
            .unwrap()
        })
        .collect();

    let write_params = WriteParams {
        max_rows_per_file: 40,
        max_rows_per_group: 10,
        data_storage_version: Some(data_storage_version),
        ..Default::default()
    };
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();

    let dataset = Dataset::open(&test_uri).await.unwrap();
    dataset.validate().await.unwrap();
    assert_eq!(10, dataset.fragments().len());
    assert_eq!(400, dataset.count_rows(None).await.unwrap());
    assert_eq!(
        200,
        dataset
            .count_rows(Some("i < 200".to_string()))
            .await
            .unwrap()
    );
}

#[rstest]
#[case::zero(0)]
#[case::sparse(2)]
#[case::full(6)]
#[case::oversized(8)]
#[tokio::test]
async fn test_sample_with_fragment_ids(
    #[case] n: usize,
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(12), BatchCount::from(1));
    let mut dataset = Dataset::write(
        data,
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 2,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    dataset.delete("i IN (1, 9)").await.unwrap();

    let projection = dataset.schema().project(&["i"]).unwrap();
    let sampled = dataset
        .sample(n, &projection, Some(&[2, 0, 0]))
        .await
        .unwrap();
    let sampled_values = sampled
        .column_by_name("i")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();

    let allowed = vec![0, 2, 3, 8, 10, 11];
    assert_eq!(sampled.schema().as_ref(), &ArrowSchema::from(&projection));
    assert_eq!(sampled_values.len(), n.min(allowed.len()));
    assert!(sampled_values.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(sampled_values.iter().all(|value| allowed.contains(value)));
    if n >= allowed.len() {
        assert_eq!(sampled_values, allowed);
    }
}

#[rstest]
#[case::zero(0)]
#[case::nonzero(1)]
#[tokio::test]
async fn test_sample_with_empty_fragment_ids_rejected(
    #[case] n: usize,
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(
        data,
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 2,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let projection = dataset.schema().project(&["i"]).unwrap();
    let err = dataset.sample(n, &projection, Some(&[])).await.unwrap_err();

    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("does not accept an empty fragment_ids list")
    );
}

#[rstest]
#[case::zero(0)]
#[case::nonzero(1)]
#[tokio::test]
async fn test_sample_with_unknown_fragment_ids_rejected(
    #[case] n: usize,
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    let test_uri = TempStrDir::default();
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(8), BatchCount::from(1));
    let dataset = Dataset::write(
        data,
        &test_uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 2,
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let projection = dataset.schema().project(&["i"]).unwrap();
    let err = dataset
        .sample(n, &projection, Some(&[0, 999]))
        .await
        .unwrap_err();

    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("not part of the current dataset version")
    );
    assert!(err.to_string().contains("999"));
}

#[rstest]
#[case::empty(0, 10)]
#[case::zero(10, 0)]
#[case::singleton(1, 1)]
#[case::sparse(1000, 10)]
#[case::full(10, 10)]
#[case::oversized(10, 20)]
#[case::maximum_request(10, usize::MAX)]
fn test_sample_row_offsets(#[case] population: usize, #[case] requested: usize) {
    let offsets = sample_row_offsets(&mut StdRng::seed_from_u64(42), population, requested);
    assert_eq!(offsets.len(), requested.min(population));
    assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(offsets.iter().all(|&offset| offset < population as u64));
    if requested >= population {
        assert_eq!(offsets, (0..population as u64).collect::<Vec<_>>());
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn test_sample_row_offsets_large_population() {
    let population = 1_usize << 40;
    let offsets = sample_row_offsets(&mut StdRng::seed_from_u64(42), population, 16);
    assert_eq!(offsets.len(), 16);
    assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(offsets.iter().all(|&offset| offset < population as u64));
    assert!(offsets.iter().any(|&offset| offset > u32::MAX as u64));
}

#[rstest]
#[case::zero(0)]
#[case::sparse(2)]
#[case::full(10)]
#[case::oversized(20)]
#[tokio::test]
async fn test_sample_live_rows(
    #[case] requested: usize,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] selected: bool,
) {
    let batch = arrow_array::record_batch!(
        ("i", Int32, (0..12).collect::<Vec<_>>()),
        (
            "nullable",
            Int32,
            (0..12)
                .map(|i| (i % 2 == 0).then_some(i))
                .collect::<Vec<_>>()
        ),
        ("unused", Int32, vec![0; 12])
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: stable_row_ids,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);
    dataset.delete("i IN (1, 9)").await.unwrap();
    let projection = dataset.schema().project(&["nullable", "i"]).unwrap();
    let ids = [2, 0, 0];
    let fragments = selected.then_some(ids.as_slice());
    let allowed = if selected {
        vec![0, 2, 3, 8, 10, 11]
    } else {
        vec![0, 2, 3, 4, 5, 6, 7, 8, 10, 11]
    };
    let sampled = dataset
        .sample(requested, &projection, fragments)
        .await
        .unwrap();
    assert_eq!(sampled.schema().as_ref(), &ArrowSchema::from(&projection));
    let values = sampled["i"].as_any().downcast_ref::<Int32Array>().unwrap();
    let nullable = sampled["nullable"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(values.len(), requested.min(allowed.len()));
    assert!(values.values().windows(2).all(|pair| pair[0] < pair[1]));
    for (index, value) in values.values().iter().enumerate() {
        assert!(allowed.contains(value));
        assert_eq!(nullable.is_null(index), value % 2 != 0);
        if nullable.is_valid(index) {
            assert_eq!(nullable.value(index), *value);
        }
    }
    if requested >= allowed.len() {
        assert_eq!(values.values().as_ref(), allowed.as_slice());
    }
}

#[rstest]
#[case::initially_empty(false)]
#[case::all_deleted(true)]
#[tokio::test]
async fn test_sample_empty_dataset(#[case] delete_all: bool) {
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(
            RowCount::from(if delete_all { 12 } else { 0 }),
            BatchCount::from(1),
        );
    let mut dataset = Dataset::write(
        data,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if delete_all {
        dataset.delete("true").await.unwrap();
    }
    let projection = dataset.schema().project(&["i"]).unwrap();
    let sampled = dataset.sample(10, &projection, None).await.unwrap();
    assert_eq!(sampled.num_rows(), 0);
    assert_eq!(sampled.schema().as_ref(), &ArrowSchema::from(&projection));
}

#[rstest]
#[tokio::test]
async fn test_bfloat16_roundtrip(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) -> Result<()> {
    let inner_field = Arc::new(
        ArrowField::new("item", DataType::FixedSizeBinary(2), true).with_metadata(HashMap::from([
            (
                ARROW_EXT_NAME_KEY.to_string(),
                BFLOAT16_EXT_NAME.to_string(),
            ),
            (ARROW_EXT_META_KEY.to_string(), "".to_string()),
        ])),
    );
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "fsl",
        DataType::FixedSizeList(inner_field.clone(), 2),
        false,
    )]));

    let values = bfloat16::BFloat16Array::from_iter_values(
        (0..6).map(|i| i as f32).map(half::bf16::from_f32),
    );
    let vectors = FixedSizeListArray::new(inner_field, 2, Arc::new(values.into_inner()), None);

    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();

    let test_uri = TempStrDir::default();

    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone()),
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await?;

    let data = dataset.scan().try_into_batch().await?;
    assert_eq!(batch, data);

    Ok(())
}

#[tokio::test]
async fn test_overwrite_mixed_version() {
    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "a",
        DataType::Int32,
        false,
    )]));
    let arr = Arc::new(Int32Array::from(vec![1, 2, 3]));

    let data = RecordBatch::try_new(schema.clone(), vec![arr]).unwrap();
    let reader = RecordBatchIterator::new(vec![data.clone()].into_iter().map(Ok), schema.clone());

    let dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V1
    );

    let reader = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        ConcreteFileVersion::V1
    );
}

#[tokio::test]
async fn test_open_nonexisting_dataset() {
    let temp_dir = TempStdDir::default();
    let dataset_dir = temp_dir.join("non_existing");
    let dataset_uri = dataset_dir.to_str().unwrap();

    let res = Dataset::open(dataset_uri).await;
    assert!(res.is_err());

    assert!(!dataset_dir.exists());
}

#[tokio::test]
async fn test_manifest_partially_fits() {
    // This regresses a bug that occurred when the manifest file was over 4KiB but the manifest
    // itself was less than 4KiB (due to a dictionary).  4KiB is important here because that's the
    // block size we use when reading the "last block"

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "x",
        DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
        false,
    )]));
    let dictionary = Arc::new(StringArray::from_iter_values(
        (0..1000).map(|i| i.to_string()),
    ));
    let indices = Int16Array::from_iter_values(0..1000);
    let batches = vec![
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                Int16DictionaryArray::try_new(indices, dictionary.clone()).unwrap(),
            )],
        )
        .unwrap(),
    ];

    let test_uri = TempStrDir::default();
    let batches = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    Dataset::write(batches, &test_uri, None).await.unwrap();

    let dataset = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(1000, dataset.count_rows(None).await.unwrap());
}

#[tokio::test]
async fn test_dataset_uri_roundtrips() {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "a",
        DataType::Int32,
        false,
    )]));

    let test_uri = TempStrDir::default();
    let vectors = Arc::new(Int32Array::from_iter_values(vec![]));

    let data = RecordBatch::try_new(schema.clone(), vec![vectors]);
    let reader = RecordBatchIterator::new(vec![data.unwrap()].into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let uri = dataset.uri();
    assert_eq!(uri, test_uri.as_str());

    let ds2 = Dataset::open(uri).await.unwrap();
    assert_eq!(
        ds2.latest_version_id().await.unwrap(),
        dataset.latest_version_id().await.unwrap()
    );
}

/// A commit handler whose resolve_latest_location always returns an IO error.
/// Used to verify that non-NotFound errors from resolve_latest_location are
/// propagated as-is rather than being wrapped as DatasetNotFound.
#[derive(Debug)]
struct ErroringCommitHandler;

#[lance_derive::async_trait]
impl lance_table::io::commit::CommitHandler for ErroringCommitHandler {
    async fn resolve_latest_location(
        &self,
        _base_path: &Path,
        _object_store: &ObjectStore,
    ) -> Result<lance_table::io::commit::ManifestLocation> {
        Err(Error::io("simulated I/O error".to_string()))
    }

    async fn commit(
        &self,
        _manifest: &mut lance_table::format::Manifest,
        _indices: Option<Vec<lance_table::format::IndexMetadata>>,
        _base_path: &Path,
        _object_store: &ObjectStore,
        _manifest_writer: lance_table::io::commit::ManifestWriter,
        _naming_scheme: lance_table::io::commit::ManifestNamingScheme,
        _transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<
        lance_table::io::commit::ManifestLocation,
        lance_table::io::commit::CommitError,
    > {
        unimplemented!()
    }
}

#[tokio::test]
async fn test_open_dataset_non_not_found_error_is_not_masked() {
    // When resolve_latest_location returns an IO error, it should propagate
    // as an IO error, not be wrapped as DatasetNotFound.
    let result = DatasetBuilder::from_uri("memory://test")
        .with_commit_handler(Arc::new(ErroringCommitHandler))
        .load()
        .await;

    let err = result.unwrap_err();
    assert!(
        matches!(err, Error::IO { .. }),
        "Expected IO error but got: {:?}",
        err,
    );
}

#[tokio::test]
async fn test_get_fragment_by_id() {
    // 4 fragments of 10 rows each, ids 0..=3.
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(4));
    let mut dataset = Dataset::write(
        data,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 4);

    for id in 0..4 {
        let fragment = dataset.get_fragment(id).unwrap();
        assert_eq!(fragment.id(), id);
    }
    assert!(dataset.get_fragment(4).is_none());
    assert!(dataset.get_fragment(usize::MAX).is_none());

    // Deleting all rows of fragment 1 leaves a hole in the id space.
    dataset.delete("i >= 10 AND i < 20").await.unwrap();
    assert_eq!(dataset.fragments().len(), 3);
    assert!(dataset.get_fragment(1).is_none());
    for id in [0, 2, 3] {
        let fragment = dataset.get_fragment(id).unwrap();
        assert_eq!(fragment.id(), id);
    }
}

/// Replace the manifest fragments, rebuilding the derived state exactly as
/// opening a dataset does, so the lookups see a manifest Lance would read off
/// disk rather than one it just built.
fn install_fragments(dataset: &mut Dataset, fragments: Vec<Fragment>) {
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.fragments = Arc::new(fragments);
    dataset.manifest = Arc::new(manifest);
    dataset.table_state.fragment_bitmap = Arc::new(
        dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect(),
    );
}

/// Manifests written before fragments were forced into id order (Lance 0.10 and
/// earlier) and manifests with duplicate fragment ids (Lance 0.16 and earlier)
/// are still readable -- neither is rejected on open. A lookup that trusted the
/// sorted-by-id invariant would hand back a different fragment's data.
#[rstest]
#[case::unsorted(vec![3, 1, 2, 0])]
#[case::duplicate_ids(vec![0, 0, 2, 3])]
#[tokio::test]
async fn test_get_fragment_on_legacy_manifest(#[case] ids: Vec<u64>) {
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(4));
    let mut dataset = Dataset::write(
        data,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let by_id: HashMap<u64, Fragment> = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| (fragment.id, fragment.clone()))
        .collect();
    let fragments: Vec<Fragment> = ids.iter().map(|id| by_id[id].clone()).collect();
    install_fragments(&mut dataset, fragments);

    for id in ids.iter().map(|id| *id as usize) {
        let fragment = dataset.get_fragment(id).unwrap();
        assert_eq!(
            fragment.id(),
            id,
            "get_fragment({id}) returned the wrong fragment"
        );
        assert_eq!(
            fragment.count_rows(None).await.unwrap(),
            10,
            "get_fragment({id}) returned unreadable metadata"
        );
    }
    assert!(dataset.get_fragment(4).is_none());
}

#[rstest]
#[case::unsorted(vec![3, 1, 2, 0])]
#[case::duplicate_ids(vec![0, 0, 2, 3])]
#[tokio::test]
async fn test_get_frags_from_ordered_ids_returns_requested_id_on_legacy_manifest(
    #[case] ids: Vec<u64>,
) {
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(4));
    let mut dataset = Dataset::write(
        data,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let by_id: HashMap<u64, Fragment> = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| (fragment.id, fragment.clone()))
        .collect();
    let fragments: Vec<Fragment> = ids.iter().map(|id| by_id[id].clone()).collect();
    install_fragments(&mut dataset, fragments);

    let rank_misses = ids.iter().any(|id| {
        let index = dataset.table_state.fragment_bitmap.rank(*id as u32) as usize - 1;
        dataset
            .manifest
            .fragments
            .get(index)
            .map(|fragment| fragment.id)
            != Some(*id)
    });
    assert!(
        rank_misses,
        "fixture ids {ids:?} must put a requested id at a different position than bitmap rank"
    );

    let requested: Vec<u32> = ids.iter().map(|id| *id as u32).collect();
    let resolved = dataset.get_frags_from_ordered_ids(&requested);
    assert_eq!(resolved.len(), requested.len());
    for (id, fragment) in requested.iter().zip(resolved) {
        let fragment = fragment.expect("fragment id is present in the manifest");
        assert_eq!(fragment.id(), *id as usize);
    }
    assert!(dataset.get_frags_from_ordered_ids(&[4])[0].is_none());
}

async fn write_tiny_dataset(uri: &str) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::Int32,
        false,
    )]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1]))]).unwrap();
    Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
        .await
        .unwrap()
}

#[rstest]
#[case::empty(|_: &[u8]| Vec::new(), "only 0 bytes")]
#[case::cut_to_half(|m: &[u8]| m[..m.len() / 2].to_vec(), "magic number")]
#[case::cut_off_footer(|m: &[u8]| m[..m.len() - 16].to_vec(), "magic number")]
#[case::cut_off_last_byte(|m: &[u8]| m[..m.len() - 1].to_vec(), "magic number")]
#[case::all_zeros(|m: &[u8]| vec![0; m.len()], "magic number")]
#[case::all_ones(|m: &[u8]| vec![0xff; m.len()], "magic number")]
#[case::zeros_after_half(
    |m: &[u8]| [&m[..m.len() / 2], vec![0; m.len() - m.len() / 2].as_slice()].concat(),
    "magic number"
)]
#[case::zeros_before_footer(
    |m: &[u8]| [vec![0; m.len() - 16].as_slice(), &m[m.len() - 16..]].concat(),
    "version 0"
)]
#[tokio::test]
async fn test_open_damaged_latest_manifest_reports_path(
    #[case] damage: fn(&[u8]) -> Vec<u8>,
    #[case] expected_message: &str,
    #[values(1, 8192)] column_name_len: usize,
) {
    let test_dir = TempStdDir::default();
    let uri = test_dir.to_str().unwrap();
    let batch =
        arrow_array::record_batch!(("i".repeat(column_name_len), Int32, [1, 2, 3])).unwrap();
    let rows = || RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let params = WriteParams {
        max_rows_per_file: 2,
        ..Default::default()
    };
    let mut dataset = Dataset::write(rows(), uri, Some(params)).await.unwrap();
    dataset.append(rows(), None).await.unwrap();
    assert_eq!(dataset.version().version, 2);
    assert_eq!(dataset.get_fragments().len(), 3);

    let manifest_path = dataset.table_state.manifest_location.path.clone();
    let local_path = lance_io::local::to_local_path(&manifest_path);
    let manifest = std::fs::read(&local_path).unwrap();
    // Past one block the manifest takes another request than the block with the footer.
    let block_size = dataset.table_state.object_store.block_size();
    assert_eq!(manifest.len() > block_size, column_name_len > block_size);
    std::fs::write(&local_path, damage(&manifest)).unwrap();

    let error = Dataset::open(uri).await.unwrap_err();
    assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
    assert!(
        error.to_string().contains(manifest_path.as_ref()),
        "{error}"
    );
    assert!(error.to_string().contains(expected_message), "{error}");
}

#[tokio::test]
async fn test_read_empty_data_file_reports_path() {
    let test_dir = TempStdDir::default();
    let uri = test_dir.to_str().unwrap();
    write_tiny_dataset(uri).await;

    let data_path = std::fs::read_dir(test_dir.join("data"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    std::fs::write(&data_path, b"").unwrap();

    let dataset = Dataset::open(uri).await.unwrap();
    let error = dataset.scan().try_into_batch().await.unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error:?}");
    let object_path = Path::from_absolute_path(&data_path).unwrap();
    assert!(error.to_string().contains(object_path.as_ref()), "{error}");
    assert!(error.to_string().contains("size 0 bytes"), "{error}");
}

/// `drop` deletes whatever path it is handed, so the guard must accept a real dataset
/// even when the user keeps unmanaged files beside it.
#[rstest]
#[case::committed_dataset(&[], true)]
// `cleanup_preserves_unmanaged_dirs_and_files` establishes that a dataset may sit
// alongside unmanaged files, so those must not block a drop either.
#[case::dataset_with_unmanaged_files(&["images/clip.mp4", "misc/notes.txt"], true)]
#[tokio::test]
async fn test_validate_dataset_root_for_drop_accepts_committed_dataset(
    #[case] extra_entries: &[&str],
    #[case] expected_ok: bool,
) {
    let test_dir = TempStdDir::default();
    let dataset_dir = test_dir.as_ref().join("t.lance");
    write_tiny_dataset(dataset_dir.to_str().unwrap()).await;
    for entry in extra_entries {
        let path = dataset_dir.join(entry);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"unmanaged").unwrap();
    }

    let (object_store, base) = ObjectStore::from_uri(dataset_dir.to_str().unwrap())
        .await
        .unwrap();
    let result = validate_dataset_root_for_drop(&object_store, &base).await;

    assert_eq!(
        result.is_ok(),
        expected_ok,
        "unexpected outcome: {result:?}"
    );
}

/// A manifest under a detached version name is still a manifest, so a root holding only
/// one is a dataset root.
#[tokio::test]
async fn test_validate_dataset_root_for_drop_accepts_detached_manifest() {
    let source_dir = TempStdDir::default();
    let source = source_dir.as_ref().join("t.lance");
    let dataset = write_tiny_dataset(source.to_str().unwrap()).await;
    let manifest_name = dataset
        .manifest_location()
        .path
        .filename()
        .unwrap()
        .to_string();
    let manifest_bytes = std::fs::read(source.join("_versions").join(manifest_name)).unwrap();

    let test_dir = TempStdDir::default();
    let detached_dir = test_dir.as_ref().join("_versions");
    std::fs::create_dir_all(&detached_dir).unwrap();
    std::fs::write(
        detached_dir.join("d9223372036854775808.manifest"),
        &manifest_bytes,
    )
    .unwrap();

    let (object_store, base) = ObjectStore::from_uri(test_dir.to_str().unwrap())
        .await
        .unwrap();
    validate_dataset_root_for_drop(&object_store, &base)
        .await
        .unwrap();
}

/// A namespace may reserve a table name without ever writing a manifest, and dropping
/// that reservation has to keep working.
#[rstest]
#[case::declared(".lance-reserved")]
#[case::deregistered(".lance-deregistered")]
#[tokio::test]
async fn test_validate_dataset_root_for_drop_accepts_namespace_marker(#[case] marker: &str) {
    let test_dir = TempStdDir::default();
    std::fs::write(test_dir.as_ref().join(marker), b"table t").unwrap();

    let (object_store, base) = ObjectStore::from_uri(test_dir.to_str().unwrap())
        .await
        .unwrap();
    validate_dataset_root_for_drop(&object_store, &base)
        .await
        .unwrap();
}

/// Anything short of a readable manifest must fail closed, because the delete this
/// guards is recursive and unrecoverable. A file merely sitting under `_versions/`, or
/// merely named like a manifest, is not evidence: either is trivial to end up with in a
/// storage root that holds irreplaceable data.
#[rstest]
#[case::unrelated_file_under_versions(&["_versions/README", "reports/q1.csv"])]
#[case::unreadable_manifest(&["_versions/1.manifest", "reports/q1.csv"])]
#[case::unreadable_v2_manifest(&["_versions/00000000000000000001.manifest", "reports/q1.csv"])]
#[case::unreadable_detached_manifest(&["_versions/d9223372036854775808.manifest"])]
#[case::staged_manifest(&["_versions/1.manifest-2e1f0c3a", "data/0.lance"])]
#[case::data_files_only(&["data/0.lance"])]
#[case::layout_dirs_only(&["data/0.lance", "tree/branch/data/0.lance"])]
#[case::home_directory(&["data/0.lance", "notes.txt"])]
#[case::unrelated_directory(&["reports/q1.csv"])]
#[tokio::test]
async fn test_validate_dataset_root_for_drop_rejects_paths_without_a_readable_manifest(
    #[case] entries: &[&str],
) {
    let test_dir = TempStdDir::default();
    for entry in entries {
        let path = test_dir.as_ref().join(entry);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not a manifest").unwrap();
    }

    let (object_store, base) = ObjectStore::from_uri(test_dir.to_str().unwrap())
        .await
        .unwrap();
    let err = validate_dataset_root_for_drop(&object_store, &base)
        .await
        .expect_err("must not authorize a recursive delete without a readable manifest");

    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(
        err.to_string().contains("no readable Lance manifest"),
        "{err}"
    );
}

/// A zero-length manifest reads as corrupt rather than as I/O failure, so it must be
/// reported as "not a dataset root" like any other unreadable manifest.
#[tokio::test]
async fn test_validate_dataset_root_for_drop_rejects_empty_manifest() {
    let test_dir = TempStdDir::default();
    let versions = test_dir.as_ref().join("_versions");
    std::fs::create_dir_all(&versions).unwrap();
    std::fs::write(versions.join("1.manifest"), b"").unwrap();

    let (object_store, base) = ObjectStore::from_uri(test_dir.to_str().unwrap())
        .await
        .unwrap();
    let err = validate_dataset_root_for_drop(&object_store, &base)
        .await
        .expect_err("an empty manifest is not evidence of a dataset");

    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
}

/// The parent of a dataset is not a dataset, however Lance-looking its children are.
#[tokio::test]
async fn test_validate_dataset_root_for_drop_rejects_warehouse_root() {
    let test_dir = TempStdDir::default();
    let warehouse = test_dir.as_ref().join("warehouse");
    write_tiny_dataset(warehouse.join("t.lance").to_str().unwrap()).await;

    let (object_store, base) = ObjectStore::from_uri(warehouse.to_str().unwrap())
        .await
        .unwrap();
    let err = validate_dataset_root_for_drop(&object_store, &base)
        .await
        .expect_err("a warehouse root must not be droppable");

    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
}

/// A path that does not exist must stay a not-found error from the delete itself
/// rather than becoming a validation error, so callers keep the error kind they
/// already handle.
#[tokio::test]
async fn test_validate_dataset_root_for_drop_allows_missing_path() {
    let test_dir = TempStdDir::default();
    let missing = test_dir.as_ref().join("does_not_exist");

    let (object_store, base) = ObjectStore::from_uri(missing.to_str().unwrap())
        .await
        .unwrap();

    validate_dataset_root_for_drop(&object_store, &base)
        .await
        .unwrap();
}

/// Restore and clone rebuild a manifest from a stored one, never passing
/// through the Arrow-schema conversion that validates a primary key. Both write
/// through `write_manifest_file`, so the invariant is enforced there — a schema
/// that reached a manifest before the write paths were validated cannot be
/// carried forward into a new version.
#[tokio::test]
async fn write_manifest_file_rejects_a_nullable_primary_key() {
    use lance_core::utils::tempfile::TempStrDir;

    let test_dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &test_dir,
        None,
    )
    .await
    .unwrap();

    // Stand in for a manifest stored before the write paths were validated.
    let mut manifest = dataset.manifest.as_ref().clone();
    let id_field = manifest
        .schema
        .fields
        .iter_mut()
        .find(|field| field.name == "id")
        .expect("schema has an id column");
    id_field.unenforced_primary_key_position = Some(1);
    id_field.nullable = true;
    manifest.version += 1;

    let err = write_manifest_file(
        dataset.table_state.object_store.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        None,
        &ManifestBuildConfig::default().with_auto_set_feature_flags(false),
        dataset.table_state.manifest_location.naming_scheme,
        None,
        // Previously classified from a None inline copy, which validated.
        true,
    )
    .await
    .expect_err("a nullable primary key must not reach a manifest");
    assert!(
        format!("{err:?}").contains("must not be nullable"),
        "unexpected error: {err:?}"
    );
}

/// Stand in for a table written by a released version, where the metadata path
/// could install a primary key on a column that permits nulls. The forging goes
/// through `write_manifest_file` classified as schema-preserving, which is
/// precisely the hole those versions had, so the resulting manifest is the one
/// an upgrade actually finds on disk.
///
/// The two rows are `[1, NULL]`, so the null the key must not hold is really
/// present and the repairing delete has something to remove.
async fn write_dataset_with_a_legacy_nullable_primary_key(uri: &str) -> Dataset {
    forge_legacy_nullable_primary_key(uri, false).await
}

/// The originally reported sequence initialised MemWAL *before* the key was
/// installed, so `initialize_mem_wal`'s own check never saw it. That ordering
/// matters: a MemWAL transaction carries mem-table state, so it is far more
/// likely to outgrow the inline limit than a bare config update.
async fn forge_legacy_nullable_primary_key(uri: &str, with_mem_wal: bool) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        true,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![Some(1), None]))],
    )
    .unwrap();
    let mut dataset = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
        .await
        .unwrap();

    if with_mem_wal {
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .expect("MemWAL initialises while the key is still valid");
    }

    // Carried forward explicitly: passing None here would drop the MemWAL index
    // the fixture just installed.
    let indices = dataset.load_indices().await.unwrap().as_ref().clone();

    let mut manifest = dataset.manifest.as_ref().clone();
    let id_field = manifest
        .schema
        .fields
        .iter_mut()
        .find(|field| field.name == "id")
        .expect("schema has an id column");
    id_field.unenforced_primary_key_position = Some(1);
    manifest.version += 1;

    // Committed below `write_manifest_file` on purpose. Going through it would
    // make building the fixture depend on the very validation these tests
    // exercise, so a regression would show up as a fixture that cannot be
    // built rather than as the behaviour under test changing.
    manifest.set_timestamp(crate::utils::temporal::timestamp_to_nanos(None));
    manifest.update_max_fragment_id();
    dataset
        .table_state
        .commit_handler
        .commit(
            &mut manifest,
            (!indices.is_empty()).then_some(indices),
            &dataset.table_state.base,
            dataset.table_state.object_store.as_ref(),
            lance_table::io::commit::write_manifest_file_to_path,
            dataset.table_state.manifest_location.naming_scheme,
            None,
        )
        .await
        .expect("forging a legacy manifest must not itself be blocked");

    Dataset::open(uri).await.unwrap()
}

/// An unrelated config update leaves the key exactly as it found it, so it is
/// exempt -- and must stay exempt no matter how large its payload is. The
/// disposition comes from the operation; only the inline copy depends on size.
#[tokio::test]
async fn an_exempt_operation_stays_exempt_when_its_transaction_spills() {
    use crate::io::commit::MAX_INLINE_TRANSACTION_BYTES;
    use lance_core::utils::tempfile::TempStrDir;

    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset_with_a_legacy_nullable_primary_key(&test_dir).await;

    dataset
        .update_config([("unrelated".to_string(), "small".to_string())])
        .await
        .expect("a small unrelated config update must be exempt");
    let after_small = dataset.version().version;

    dataset
        .update_config([(
            "large-unrelated".to_string(),
            "x".repeat(2 * MAX_INLINE_TRANSACTION_BYTES),
        )])
        .await
        .expect("the same update must stay exempt once its bytes stop inlining");

    assert!(
        dataset.version().version > after_small,
        "the spilling update must have committed a new version"
    );
}

/// The repair path: drop the offending rows, compact them out of the data files,
/// tighten the column, and read the surviving data back through `add_columns`.
/// All of it has to stay reachable on a table that already carries the bad key,
/// or the only remaining fix is a full overwrite.
#[tokio::test]
async fn a_legacy_nullable_primary_key_can_be_repaired_in_place() {
    use crate::dataset::NewColumnTransform;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use lance_core::utils::tempfile::TempStrDir;

    let test_dir = TempStrDir::default();
    let mut dataset = write_dataset_with_a_legacy_nullable_primary_key(&test_dir).await;
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);

    dataset
        .delete("id IS NULL")
        .await
        .expect("removing the offending rows must not be blocked");
    assert_eq!(dataset.count_rows(None).await.unwrap(), 1);

    // The deleted row still stores its NULL, which readers of physical rows
    // reject once the column is non-nullable.
    let not_null = [ColumnAlteration::new("id".into()).set_nullable(false)];
    let err = dataset.alter_columns(&not_null).await.unwrap_err();
    assert!(
        err.to_string()
            .contains("deleted rows still store NULL values"),
        "{err}"
    );
    compact_files(
        &mut dataset,
        CompactionOptions {
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .expect("compacting the deleted rows away must not be blocked");

    dataset
        .alter_columns(&not_null)
        .await
        .expect("tightening the column completes the repair");
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("doubled".into(), "id * 2".into())]),
            None,
            None,
        )
        .await
        .expect("the repaired column reads back");

    let id_field = dataset
        .schema()
        .fields
        .iter()
        .find(|field| field.name == "id")
        .expect("schema has an id column");
    assert!(
        !id_field.nullable,
        "the key column must end up non-nullable"
    );

    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(
        batch["id"].as_ref(),
        &Int32Array::from(vec![1]) as &dyn Array
    );
    assert_eq!(
        batch["doubled"].as_ref(),
        &Int32Array::from(vec![2]) as &dyn Array
    );
    dataset.validate().await.unwrap();
}

/// The MemWAL variant of the repair path. This is the state the original report
/// was about, and the one a size-coupled gate blocks: its transactions carry
/// An overlay attaches files to existing fragments; it carries no schema, so a
/// dataset that already holds a nullable primary key must still be able to
/// commit one. `DataOverlay` was missing from the exempt classifier, which
/// closed that path for exactly the legacy datasets this validation is meant to
/// leave repairable.
#[tokio::test]
async fn an_overlay_commits_on_a_legacy_nullable_primary_key() {
    use lance_core::utils::tempfile::TempStrDir;
    use lance_table::transaction::Operation;

    let test_dir = TempStrDir::default();
    let dataset = write_dataset_with_a_legacy_nullable_primary_key(&test_dir).await;
    let read_version = dataset.manifest.version;

    let dataset = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataOverlay { groups: vec![] },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .expect("an overlay leaves the schema alone, so the legacy key must not block it");

    assert_eq!(dataset.manifest.version, read_version + 1);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}

/// mem-table state, so they stop inlining long before a config update does.
#[tokio::test]
async fn a_legacy_nullable_primary_key_can_be_repaired_under_mem_wal() {
    use lance_core::utils::tempfile::TempStrDir;

    let test_dir = TempStrDir::default();
    let mut dataset = forge_legacy_nullable_primary_key(&test_dir, true).await;
    assert!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(|index| index.name == lance_index::mem_wal::MEM_WAL_INDEX_NAME),
        "the fixture must really have MemWAL initialised"
    );

    dataset
        .update_config([("unrelated".to_string(), "small".to_string())])
        .await
        .expect("an unrelated config update must be exempt");

    dataset
        .delete("id IS NULL")
        .await
        .expect("removing the offending rows must not be blocked under MemWAL");
    assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
}

fn dictionary_type(key_type: DataType, value_type: DataType) -> DataType {
    DataType::Dictionary(Box::new(key_type), Box::new(value_type))
}

/// `values` with nulls, in `data_type`, a string or binary representation.
fn representation_array(data_type: &DataType, values: &[Option<&str>]) -> ArrayRef {
    let is_binary = matches!(
        data_type,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    ) || matches!(
        data_type,
        DataType::Dictionary(_, value_type)
            if matches!(value_type.as_ref(), DataType::Binary | DataType::LargeBinary | DataType::BinaryView)
    );
    let strings: ArrayRef = Arc::new(StringArray::from(values.to_vec()));
    let source = if is_binary {
        arrow::compute::cast(&strings, &DataType::Binary).unwrap()
    } else {
        strings
    };
    arrow::compute::cast(&source, data_type).unwrap()
}

/// The values of a string or binary array, whatever its representation.
fn representation_values(array: &dyn Array) -> ArrayRef {
    let flat = match array.data_type() {
        DataType::Dictionary(_, value_type) => value_type.as_ref().clone(),
        other => other.clone(),
    };
    let canonical = match flat {
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => DataType::LargeBinary,
        _ => DataType::LargeUtf8,
    };
    arrow::compute::cast(array, &canonical).unwrap()
}

async fn table_with_representation(table_type: &DataType) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("value", table_type.clone(), true)
            .with_metadata(HashMap::from([("note".to_string(), "kept".to_string())])),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            representation_array(table_type, &[Some("first"), None]),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap()
}

async fn append_representation(
    dataset: Dataset,
    value: ArrowField,
    values: ArrayRef,
) -> Result<Dataset> {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        value,
    ]));
    let ids = Arc::new(Int32Array::from_iter_values(2..2 + values.len() as i32));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, values]).unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
}

/// An append converts string and binary columns to the representation of the
/// table's column; the table, its existing files and what reads return stay
/// as they were.
#[rstest::rstest]
#[case::large_utf8_into_utf8(DataType::Utf8, DataType::LargeUtf8)]
#[case::utf8_view_into_utf8(DataType::Utf8, DataType::Utf8View)]
#[case::dictionary_into_utf8(DataType::Utf8, dictionary_type(DataType::Int8, DataType::LargeUtf8))]
#[case::utf8_into_large_utf8(DataType::LargeUtf8, DataType::Utf8)]
#[case::view_dictionary_into_large_utf8(
    DataType::LargeUtf8,
    dictionary_type(DataType::UInt16, DataType::Utf8View)
)]
#[case::utf8_into_dictionary(dictionary_type(DataType::Int32, DataType::Utf8), DataType::Utf8View)]
#[case::dictionary_keys_into_dictionary(
    dictionary_type(DataType::Int32, DataType::Utf8),
    dictionary_type(DataType::Int8, DataType::LargeUtf8)
)]
#[case::large_binary_into_binary(DataType::Binary, DataType::LargeBinary)]
#[case::binary_view_into_large_binary(DataType::LargeBinary, DataType::BinaryView)]
#[case::binary_into_dictionary(
    dictionary_type(DataType::Int16, DataType::Binary),
    DataType::LargeBinary
)]
#[tokio::test]
async fn test_append_converts_string_and_binary_representations(
    #[case] table_type: DataType,
    #[case] input_type: DataType,
) {
    let dataset = table_with_representation(&table_type).await;
    let schema_before = dataset.schema().clone();
    let files_before = dataset.get_fragments()[0].metadata().files.clone();

    let values = [
        Some("alpha"),
        None,
        Some("a value longer than twelve bytes"),
        Some("alpha"),
    ];
    let input = representation_array(&input_type, &values);
    let dataset = append_representation(
        dataset,
        ArrowField::new("value", input_type, true),
        input.clone(),
    )
    .await
    .unwrap();

    assert_eq!(dataset.schema(), &schema_before);
    assert_eq!(dataset.get_fragments().len(), 2);
    assert_eq!(dataset.get_fragments()[0].metadata().files, files_before);
    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(result["value"].data_type(), &table_type);
    assert_eq!(
        result.schema().field_with_name("value").unwrap().metadata(),
        &HashMap::from([("note".to_string(), "kept".to_string())])
    );
    assert_eq!(
        representation_values(result["value"].slice(2, 4).as_ref()).as_ref(),
        representation_values(input.as_ref()).as_ref()
    );
    assert_eq!(result["value"].slice(2, 4).null_count(), 1);
}

/// Struct members and list items convert like top-level columns.
#[tokio::test]
async fn test_append_converts_nested_string_and_binary_representations() {
    let table_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "value",
            DataType::Struct(
                vec![
                    ArrowField::new("name", DataType::Utf8, true),
                    ArrowField::new(
                        "payloads",
                        DataType::List(Arc::new(ArrowField::new("item", DataType::Binary, true))),
                        true,
                    ),
                ]
                .into(),
            ),
            true,
        ),
    ]));
    let empty = RecordBatch::new_empty(table_schema.clone());
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(empty)], table_schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();

    let names = representation_array(&DataType::LargeUtf8, &[Some("a"), None, Some("c")]);
    let payload_type = DataType::BinaryView;
    let payloads = Arc::new(arrow_array::ListArray::new(
        Arc::new(ArrowField::new("item", payload_type.clone(), true)),
        arrow_buffer::OffsetBuffer::from_lengths([2, 0, 1]),
        representation_array(
            &payload_type,
            &[Some("x"), None, Some("a payload past the inline size")],
        ),
        Some(arrow_buffer::NullBuffer::from(vec![true, false, true])),
    )) as ArrayRef;
    let value_fields: arrow_schema::Fields = vec![
        ArrowField::new("name", DataType::LargeUtf8, true),
        ArrowField::new("payloads", payloads.data_type().clone(), true),
    ]
    .into();
    let value = Arc::new(StructArray::new(
        value_fields.clone(),
        vec![names, payloads],
        Some(arrow_buffer::NullBuffer::from(vec![true, false, true])),
    )) as ArrayRef;
    let dataset = append_representation(
        dataset,
        ArrowField::new("value", DataType::Struct(value_fields), true),
        value,
    )
    .await
    .unwrap();

    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        result
            .schema()
            .field_with_name("value")
            .unwrap()
            .data_type(),
        table_schema.field(1).data_type()
    );
    let value = result["value"].as_struct();
    assert_eq!(
        value.nulls().unwrap().iter().collect::<Vec<_>>(),
        [true, false, true]
    );
    assert_eq!(
        value
            .column(0)
            .as_string::<i32>()
            .iter()
            .collect::<Vec<_>>(),
        [Some("a"), None, Some("c")]
    );
    let payloads = value.column(1).as_list::<i32>();
    assert_eq!(payloads.value_offsets(), &[0, 2, 2, 3]);
    assert_eq!(
        payloads.nulls().unwrap().iter().collect::<Vec<_>>(),
        [true, false, true]
    );
    assert_eq!(
        payloads
            .values()
            .as_binary::<i32>()
            .iter()
            .collect::<Vec<_>>(),
        [
            Some(&b"x"[..]),
            None,
            Some(&b"a payload past the inline size"[..])
        ]
    );
}

/// Conversions across families or to another extension type fail naming the
/// field, and commit nothing.
#[rstest::rstest]
#[case::string_into_binary(DataType::Binary, ArrowField::new("value", DataType::LargeUtf8, true))]
#[case::binary_into_string(DataType::Utf8, ArrowField::new("value", DataType::LargeBinary, true))]
#[case::other_extension(
    DataType::Utf8,
    ArrowField::new("value", DataType::LargeUtf8, true).with_metadata(HashMap::from([(
        ARROW_EXT_NAME_KEY.to_string(),
        "example.label".to_string(),
    )]))
)]
#[tokio::test]
async fn test_append_rejects_unsupported_representation_conversions(
    #[case] table_type: DataType,
    #[case] input_field: ArrowField,
) {
    let dataset = table_with_representation(&table_type).await;
    let values = representation_array(input_field.data_type(), &[Some("a"), None]);
    let error = append_representation(dataset.clone(), input_field, values)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::SchemaMismatch { .. }), "{error:?}");
    assert!(error.to_string().contains("`value`"), "{error}");
    assert_eq!(dataset.latest_version_id().await.unwrap(), 1);
}

/// A batch with more distinct values than the table's dictionary keys address
/// fails naming the field instead of losing values.
#[tokio::test]
async fn test_append_rejects_dictionary_key_overflow() {
    let dataset = table_with_representation(&dictionary_type(DataType::Int8, DataType::Utf8)).await;
    let values = Arc::new(StringArray::from_iter_values(
        (0..200).map(|i| format!("value {i}")),
    )) as ArrayRef;
    let error = append_representation(
        dataset.clone(),
        ArrowField::new("value", DataType::Utf8, true),
        values,
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("field `value`"), "{error}");
    assert_eq!(dataset.latest_version_id().await.unwrap(), 1);
}

/// Narrowing dictionary keys re-encodes the values the rows reference, so a
/// slice of a large dictionary fits a small key type when its values do.
#[rstest::rstest]
#[case::string(DataType::Utf8)]
#[case::binary(DataType::Binary)]
#[tokio::test]
async fn test_append_reencodes_dictionary_for_narrower_keys(#[case] value_type: DataType) {
    let table_type = dictionary_type(DataType::Int8, value_type.clone());
    let dataset = table_with_representation(&table_type).await;
    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..256).map(|i| format!("value {i}")),
    ));
    let dictionary = arrow_array::DictionaryArray::<arrow_array::types::Int16Type>::try_new(
        arrow_array::Int16Array::from(vec![Some(0), Some(200), None]),
        arrow::compute::cast(&strings, &value_type).unwrap(),
    )
    .unwrap();
    let values = Arc::new(dictionary.slice(1, 2)) as ArrayRef;
    let dataset = append_representation(
        dataset,
        ArrowField::new("value", values.data_type().clone(), true),
        values,
    )
    .await
    .unwrap();

    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(result["value"].data_type(), &table_type);
    assert_eq!(
        representation_values(result["value"].as_ref()).as_ref(),
        representation_values(
            representation_array(&table_type, &[Some("first"), None, Some("value 200"), None])
                .as_ref()
        )
        .as_ref()
    );
}

/// Narrowing dictionary keys counts distinct values, not referenced entries:
/// entries holding equal values share one key, and an entry holding null
/// becomes a null key.
#[rstest::rstest]
#[case::string(DataType::Utf8, DataType::Utf8)]
#[case::string_view(DataType::Utf8View, DataType::Utf8)]
#[case::binary(DataType::Binary, DataType::Binary)]
#[case::large_binary(DataType::LargeBinary, DataType::Binary)]
#[tokio::test]
async fn test_append_reencodes_dictionary_by_value_for_narrower_keys(
    #[case] input_type: DataType,
    #[case] value_type: DataType,
) {
    let table_type = dictionary_type(DataType::Int8, value_type);
    // 129 entries holding the same value, all referenced; then 128 distinct
    // values and an entry holding null, all referenced. Each ends with a null
    // key.
    let same = vec![Some("same".to_string()); 129];
    let distinct = (0..128)
        .map(|i| Some(format!("value {i}")))
        .chain([None])
        .collect::<Vec<_>>();
    for entries in [same, distinct] {
        let dataset = table_with_representation(&table_type).await;
        let strings: ArrayRef = Arc::new(StringArray::from(entries.clone()));
        let dictionary = arrow_array::DictionaryArray::<arrow_array::types::Int16Type>::try_new(
            arrow_array::Int16Array::from_iter((0..entries.len() as i16).map(Some).chain([None])),
            arrow::compute::cast(&strings, &input_type).unwrap(),
        )
        .unwrap();
        let values = Arc::new(dictionary) as ArrayRef;
        let dataset = append_representation(
            dataset,
            ArrowField::new("value", values.data_type().clone(), true),
            values,
        )
        .await
        .unwrap();

        // Read the appended fragment alone: a scan of the whole table merges
        // both fragments' dictionaries into one, which 128 entries plus the
        // first fragment's would overflow on their own.
        let fragment = dataset.get_fragment(1).unwrap();
        let result = fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(result["value"].data_type(), &table_type);
        let expected = entries
            .iter()
            .map(|entry| entry.as_deref())
            .chain([None])
            .collect::<Vec<_>>();
        assert_eq!(
            representation_values(result["value"].as_ref()).as_ref(),
            representation_values(representation_array(&table_type, &expected).as_ref()).as_ref()
        );
    }
}

/// A dictionary with more entries than the target key type addresses keeps
/// only the entries its rows reference, even when those keys fit: the writer
/// numbers every non-null entry, and unused ones would be stored as well.
#[rstest::rstest]
#[case::int8_v2_0(DataType::Int8, 128, LanceFileVersion::V2_0)]
#[case::int8_v2_2(DataType::Int8, 128, LanceFileVersion::V2_2)]
#[case::uint8_v2_0(DataType::UInt8, 256, LanceFileVersion::V2_0)]
#[case::uint8_v2_2(DataType::UInt8, 256, LanceFileVersion::V2_2)]
#[tokio::test]
async fn test_append_compacts_oversized_dictionary_with_fitting_keys(
    #[case] key_type: DataType,
    #[case] key_space: usize,
    #[case] version: LanceFileVersion,
) {
    let table_type = dictionary_type(key_type, DataType::Utf8);
    let others = |count: usize| (1..=count).map(|i| Some(format!("value {i}")));
    // One entry more than the key space either way: an unused null last, or
    // all non-null.
    let with_null = std::iter::once(Some("keep".to_string()))
        .chain(others(key_space - 1))
        .chain([None])
        .collect::<Vec<_>>();
    let non_null = std::iter::once(Some("keep".to_string()))
        .chain(others(key_space))
        .collect::<Vec<_>>();
    for entries in [with_null, non_null] {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("value", table_type.clone(), true),
        ]));
        let seed = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                representation_array(&table_type, &[Some("first"), None]),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(seed)], schema),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let dictionary = arrow_array::DictionaryArray::<arrow_array::types::Int16Type>::try_new(
            arrow_array::Int16Array::from(vec![Some(0), None]),
            Arc::new(StringArray::from(entries)),
        )
        .unwrap();
        let values = Arc::new(dictionary) as ArrayRef;
        let dataset = append_representation(
            dataset,
            ArrowField::new("value", values.data_type().clone(), true),
            values,
        )
        .await
        .unwrap();

        let fragment = dataset.get_fragments().pop().unwrap();
        let result = fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(result["value"].data_type(), &table_type);
        // V2.0 reads null rows back through a null dictionary entry, so count
        // the non-null entries.
        let stored = result["value"].as_any_dictionary().values();
        assert_eq!(stored.len() - stored.null_count(), 1);
        assert_eq!(
            representation_values(result["value"].as_ref()).as_ref(),
            representation_values(
                representation_array(&table_type, &[Some("keep"), None]).as_ref()
            )
            .as_ref()
        );
    }
}

/// Values that need more bytes than 32-bit offsets address fail naming the
/// field before anything is allocated for them.
#[tokio::test]
async fn test_append_rejects_offset_overflow() {
    let dataset = table_with_representation(&DataType::Binary).await;
    // 2049 views of the same 1 MiB value reference more than 2 GiB of values
    // while holding only 1 MiB.
    let value = vec![b'x'; 1024 * 1024];
    // A view of a value over 12 bytes: its length, its first 4 bytes, then
    // buffer 0 at offset 0.
    let prefix = u32::from_le_bytes(value[..4].try_into().unwrap());
    let view = value.len() as u128 | (u128::from(prefix) << 32);
    let values = Arc::new(
        arrow_array::BinaryViewArray::try_new(
            arrow_buffer::ScalarBuffer::from(vec![view; 2049]),
            vec![arrow_buffer::Buffer::from_vec(value)],
            None,
        )
        .unwrap(),
    ) as ArrayRef;
    let error = append_representation(
        dataset.clone(),
        ArrowField::new("value", DataType::BinaryView, true),
        values,
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("field `value`"), "{message}");
    assert!(message.contains("32-bit offsets"), "{message}");
    assert_eq!(dataset.latest_version_id().await.unwrap(), 1);
}

fn map_of(key_type: DataType, value_type: DataType) -> DataType {
    let entries = ArrowField::new(
        "entries",
        DataType::Struct(
            vec![
                ArrowField::new("keys", key_type, false),
                ArrowField::new("values", value_type, true),
            ]
            .into(),
        ),
        false,
    );
    DataType::Map(Arc::new(entries), false)
}

/// Map keys and values convert like top-level columns; null maps stay null.
#[tokio::test]
async fn test_append_converts_map_string_representations() {
    let table_type = map_of(DataType::Utf8, DataType::Utf8);
    let table_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("value", table_type.clone(), true),
    ]));
    let dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(RecordBatch::new_empty(table_schema.clone()))],
            table_schema.clone(),
        ),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let input_type = map_of(DataType::LargeUtf8, DataType::Utf8View);
    let DataType::Map(entries_field, _) = &input_type else {
        unreachable!()
    };
    let DataType::Struct(entry_fields) = entries_field.data_type() else {
        unreachable!()
    };
    let entries = StructArray::new(
        entry_fields.clone(),
        vec![
            representation_array(&DataType::LargeUtf8, &[Some("k1"), Some("k2"), Some("k3")]),
            representation_array(
                &DataType::Utf8View,
                &[Some("v1"), None, Some("a value past the inline size")],
            ),
        ],
        None,
    );
    let maps = Arc::new(
        arrow_array::MapArray::try_new(
            entries_field.clone(),
            arrow_buffer::OffsetBuffer::from_lengths([2, 0, 1]),
            entries,
            Some(arrow_buffer::NullBuffer::from(vec![true, false, true])),
            false,
        )
        .unwrap(),
    ) as ArrayRef;
    let dataset = append_representation(dataset, ArrowField::new("value", input_type, true), maps)
        .await
        .unwrap();

    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(result["value"].data_type(), &table_type);
    let maps = result["value"].as_map();
    assert_eq!(
        maps.nulls().unwrap().iter().collect::<Vec<_>>(),
        [true, false, true]
    );
    assert_eq!(maps.value_offsets(), &[0, 2, 2, 3]);
    assert_eq!(
        maps.keys().as_string::<i32>().iter().collect::<Vec<_>>(),
        [Some("k1"), Some("k2"), Some("k3")]
    );
    assert_eq!(
        maps.values().as_string::<i32>().iter().collect::<Vec<_>>(),
        [Some("v1"), None, Some("a value past the inline size")]
    );
}

/// A struct with the named fields, each set to the row's id.
fn id_struct(ids: &[i32], fields: &[&str]) -> StructArray {
    let fields = fields
        .iter()
        .map(|name| ArrowField::new(*name, DataType::Int32, true))
        .collect::<Vec<_>>();
    let columns = fields
        .iter()
        .map(|_| Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef)
        .collect();
    StructArray::new(fields.into(), columns, None)
}

/// Rows of `id` and a column `c` that Lance writes and reads as a whole: a
/// map `{"k": value}` whose value struct holds the named fields, or a packed
/// struct of them.
fn whole_column_batch(map: bool, ids: &[i32], fields: &[&str]) -> RecordBatch {
    let values = id_struct(ids, fields);
    let column = if map {
        let entry_fields = vec![
            ArrowField::new("keys", DataType::Utf8, false),
            ArrowField::new("values", values.data_type().clone(), true),
        ];
        let entries = StructArray::new(
            entry_fields.clone().into(),
            vec![
                Arc::new(StringArray::from(vec!["k"; ids.len()])),
                Arc::new(values),
            ],
            None,
        );
        let entries_field = Arc::new(ArrowField::new(
            "entries",
            DataType::Struct(entry_fields.into()),
            false,
        ));
        let maps = arrow_array::MapArray::try_new(
            entries_field,
            arrow_buffer::OffsetBuffer::from_lengths(vec![1; ids.len()]),
            entries,
            None,
            false,
        )
        .unwrap();
        Arc::new(maps) as ArrayRef
    } else {
        Arc::new(values) as ArrayRef
    };
    let mut field = ArrowField::new("c", column.data_type().clone(), true);
    if !map {
        field = field.with_metadata(HashMap::from([(
            "lance-encoding:packed".to_string(),
            "true".to_string(),
        )]));
    }
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        field,
    ]));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(ids.to_vec())), column],
    )
    .unwrap()
}

/// Maps and packed structs are stored and read as a whole. A write that
/// omitted a nullable field inside one used to commit a file that no scan of
/// the column could read; it is now rejected before anything is committed.
#[rstest::rstest]
#[case::map(true)]
#[case::packed_struct(false)]
#[tokio::test]
async fn test_write_rejects_whole_column_missing_field(#[case] map: bool) {
    use crate::dataset::MergeInsertBuilder;
    use crate::dataset::write::merge_insert::{WhenMatched, WhenNotMatched};

    let complete = whole_column_batch(map, &[0, 1], &["a", "b"]);
    let schema = complete.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(complete.clone())], schema.clone()),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let partial = whole_column_batch(map, &[2], &["a"]);
    let append = Dataset::write(
        RecordBatchIterator::new(vec![Ok(partial.clone())], partial.schema()),
        Arc::new(dataset.clone()),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await;
    assert!(append.is_err(), "append of a partial column was accepted");

    for when_matched in [WhenMatched::UpdateAll, WhenMatched::DoNothing] {
        let merge = MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".to_string()])
            .unwrap()
            .when_matched(when_matched)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(RecordBatchIterator::new(
                vec![Ok(whole_column_batch(map, &[1, 2], &["a"]))],
                partial.schema(),
            ))
            .await;
        assert!(
            merge.is_err(),
            "merge_insert of a partial column was accepted"
        );
    }

    let mut dataset = dataset;
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.latest_version_id().await.unwrap(), 1);
    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(result.columns(), complete.columns());

    // A complete column still appends, and the table reads back in full.
    let more = whole_column_batch(map, &[2], &["a", "b"]);
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(more.clone())], schema.clone()),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        result.columns(),
        concat_batches(&schema, &[complete, more])
            .unwrap()
            .columns()
    );
}

/// A struct is read field by field, so an append may still omit a nullable
/// struct field; those rows read it back as null.
#[tokio::test]
async fn test_append_struct_missing_field_reads_null() {
    let full_fields = vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ];
    let full = StructArray::new(
        full_fields.clone().into(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![1])),
        ],
        None,
    );
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        full.data_type().clone(),
        true,
    )]));
    let dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(full)],
            )
            .unwrap())],
            schema.clone(),
        ),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let partial = StructArray::new(
        vec![full_fields[0].clone()].into(),
        vec![Arc::new(Int32Array::from(vec![2]))],
        None,
    );
    let partial_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "s",
        partial.data_type().clone(),
        true,
    )]));
    let dataset = Dataset::write(
        RecordBatchIterator::new(
            vec![Ok(RecordBatch::try_new(
                partial_schema.clone(),
                vec![Arc::new(partial)],
            )
            .unwrap())],
            partial_schema,
        ),
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let result = dataset.scan().try_into_batch().await.unwrap();
    let s = result["s"].as_struct();
    assert_eq!(
        s.column_by_name("a").unwrap().as_primitive::<Int32Type>(),
        &Int32Array::from(vec![1, 2])
    );
    assert_eq!(
        s.column_by_name("b").unwrap().as_primitive::<Int32Type>(),
        &Int32Array::from(vec![Some(1), None])
    );
}

/// An all-null dictionary has no values; it appends as nulls in every
/// representation.
#[rstest::rstest]
#[case::into_utf8(DataType::Utf8)]
#[case::into_large_utf8(DataType::LargeUtf8)]
#[case::into_dictionary(dictionary_type(DataType::Int32, DataType::Utf8))]
#[case::into_binary(DataType::Binary)]
#[tokio::test]
async fn test_append_converts_all_null_dictionary(#[case] table_type: DataType) {
    let dataset = table_with_representation(&table_type).await;
    let value_type = match &table_type {
        DataType::Binary => DataType::LargeBinary,
        _ => DataType::LargeUtf8,
    };
    let values = Arc::new(
        arrow_array::DictionaryArray::<arrow_array::types::Int8Type>::try_new(
            Int8Array::from(vec![None, None]),
            arrow_array::new_empty_array(&value_type),
        )
        .unwrap(),
    ) as ArrayRef;
    let dataset = append_representation(
        dataset,
        ArrowField::new("value", values.data_type().clone(), true),
        values,
    )
    .await
    .unwrap();

    let result = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(result["value"].data_type(), &table_type);
    assert_eq!(result.num_rows(), 4);
    assert_eq!(result["value"].slice(2, 2).null_count(), 2);
}

/// Reading a `FixedSizeList<Struct, 3>` whose fixed-width child page exceeds 64 MiB
/// forces a simple FullZip shard boundary at 32 MiB (`32_768 % 3 == 2`, mid-parent-row).
/// All parent rows and struct fields must survive intact.
#[tokio::test]
async fn test_fullzip_simple_fsl_struct_dim3_mid_row_sharding() {
    let tmpdir = TempStdDir::default();
    let uri = tmpdir.to_str().unwrap();

    const DIM: i32 = 3;
    const ITEM_BYTES: i32 = 1024;
    const PARENT_ROWS: usize = 22_000; // 66,000 child items * 1024 B = 64.45 MiB (> 64 MiB)
    let child_rows = PARENT_ROWS * DIM as usize;

    let mut raw = vec![0_u8; child_rows * ITEM_BYTES as usize];
    for child_idx in 0..child_rows {
        let base = child_idx * ITEM_BYTES as usize;
        let tag = (child_idx as u32).to_le_bytes();
        raw[base..base + 4].copy_from_slice(&tag);
        raw[base + ITEM_BYTES as usize - 4..base + ITEM_BYTES as usize].copy_from_slice(&tag);
    }

    let bytes_field = Arc::new(ArrowField::new(
        "v",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::UInt8, false)),
            ITEM_BYTES,
        ),
        false,
    ));
    let fsl_bytes = FixedSizeListArray::try_new(
        Arc::new(ArrowField::new("item", DataType::UInt8, false)),
        ITEM_BYTES,
        Arc::new(UInt8Array::from(raw)),
        None,
    )
    .unwrap();
    let struct_array = StructArray::try_new(
        vec![bytes_field.clone()].into(),
        vec![Arc::new(fsl_bytes)],
        None,
    )
    .unwrap();
    let struct_field = Arc::new(ArrowField::new(
        "item",
        struct_array.data_type().clone(),
        false,
    ));
    let triples =
        FixedSizeListArray::try_new(struct_field.clone(), DIM, Arc::new(struct_array), None)
            .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "triples",
        triples.data_type().clone(),
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(triples)]).unwrap();

    let ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let batches: Vec<RecordBatch> = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        ds.scan()
            .project(&["triples"])
            .unwrap()
            .batch_size(1024)
            .batch_readahead(1)
            .io_buffer_size(4 * 1024 * 1024)
            .try_into_stream()
            .await
            .unwrap()
            .try_collect(),
    )
    .await
    .expect("FixedSizeList<Struct, 3> sharded scan timed out")
    .unwrap();

    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, PARENT_ROWS);

    let mut parent_idx = 0usize;
    for batch in &batches {
        let triples = batch["triples"].as_fixed_size_list();
        let structs = triples.values().as_struct();
        let vectors = structs.column(0).as_fixed_size_list();
        let flat = vectors
            .values()
            .as_primitive::<arrow_array::types::UInt8Type>()
            .values();
        for row in 0..batch.num_rows() {
            for slot in 0..DIM as usize {
                let expected = (parent_idx * DIM as usize + slot) as u32;
                let offset = (row * DIM as usize + slot) * ITEM_BYTES as usize;
                let head = u32::from_le_bytes(flat[offset..offset + 4].try_into().unwrap());
                let tail = u32::from_le_bytes(
                    flat[offset + ITEM_BYTES as usize - 4..offset + ITEM_BYTES as usize]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(
                    head, expected,
                    "mismatch at parent={parent_idx} slot={slot}"
                );
                assert_eq!(
                    tail, expected,
                    "tail mismatch at parent={parent_idx} slot={slot}"
                );
            }
            parent_idx += 1;
        }
    }
    assert_eq!(parent_idx, PARENT_ROWS);
}

/// Multi-file (`add_columns`) and shared-pool (`[A]` then `[A, B]`) scan mixing a
/// simple FullZip page starting at row `r > 0` with a cached-repetition-index FullZip
/// page starting at row `0` under a 4 MiB `io_buffer_size` window must complete without
/// deadlock and return exact values for both columns.
#[tokio::test]
async fn test_fullzip_simple_and_cached_rep_two_column_add_columns_no_deadlock() {
    let tmpdir = TempStdDir::default();
    let uri = tmpdir.to_str().unwrap();

    const ITEM_BYTES: usize = 1024;
    const PAGE0_ROWS: usize = 9_000; // > 8 MiB cache_bytes_per_column so Page 0 flushes separately
    const PAGE1_ROWS: usize = 66_000; // 64.45 MiB (> 64 MiB) starting at row r = 9_000 > 0
    const TOTAL_ROWS: usize = PAGE0_ROWS + PAGE1_ROWS;

    let make_fsl_batch = |start_row: usize, count: usize| -> RecordBatch {
        let mut raw = vec![0_u8; count * ITEM_BYTES];
        for i in 0..count {
            let tag = ((start_row + i) as u32).to_le_bytes();
            let base = i * ITEM_BYTES;
            raw[base..base + 4].copy_from_slice(&tag);
        }
        let item_field = Arc::new(ArrowField::new("item", DataType::UInt8, false));
        let arr = FixedSizeListArray::try_new(
            item_field,
            ITEM_BYTES as i32,
            Arc::new(UInt8Array::from(raw)),
            None,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "a",
            arr.data_type().clone(),
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(arr)]).unwrap()
    };

    let b0 = make_fsl_batch(0, PAGE0_ROWS);
    let b1 = make_fsl_batch(PAGE0_ROWS, PAGE1_ROWS);
    let schema_a = b0.schema();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(b0), Ok(b1)], schema_a),
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            max_rows_per_file: TOTAL_ROWS + 1024,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Add variable-width column `b` in a separate data file with a single >64 MiB
    // repetition-indexed page starting at row 0.
    let mut offsets = Vec::with_capacity(TOTAL_ROWS + 1);
    offsets.push(0_i64);
    let mut payload = vec![0_u8; TOTAL_ROWS * ITEM_BYTES];
    for row in 0..TOTAL_ROWS {
        let tag = ((row as u32).wrapping_mul(3).wrapping_add(7)).to_le_bytes();
        let base = row * ITEM_BYTES;
        payload[base..base + 4].copy_from_slice(&tag);
        offsets.push(((row + 1) * ITEM_BYTES) as i64);
    }
    let col_b = arrow_array::LargeBinaryArray::new(
        arrow_buffer::OffsetBuffer::new(offsets.into()),
        arrow_buffer::Buffer::from_vec(payload),
        None,
    );
    let schema_b = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "b",
        DataType::LargeBinary,
        false,
    )]));
    use crate::dataset::NewColumnTransform;
    let batch_b = RecordBatch::try_new(schema_b.clone(), vec![Arc::new(col_b)]).unwrap();
    ds.add_columns(
        NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
            vec![Ok(batch_b)],
            schema_b,
        ))),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments()[0].metadata().files.len(), 2);

    // First scan `[a]` alone, then `[a, b]` together under a 4 MiB io_buffer_size
    // (covers both shared PageSchedulerPool reuse and multi-file MergeStream liveness).
    let a_only: Vec<RecordBatch> = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        ds.scan()
            .project(&["a"])
            .unwrap()
            .batch_size(4096)
            .batch_readahead(1)
            .io_buffer_size(4 * 1024 * 1024)
            .try_into_stream()
            .await
            .unwrap()
            .try_collect(),
    )
    .await
    .expect("single-column simple FullZip scan timed out")
    .unwrap();
    assert_eq!(
        a_only.iter().map(|b| b.num_rows()).sum::<usize>(),
        TOTAL_ROWS
    );

    let both: Vec<RecordBatch> = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        ds.scan()
            .project(&["a", "b"])
            .unwrap()
            .batch_size(4096)
            .batch_readahead(1)
            .io_buffer_size(4 * 1024 * 1024)
            .try_into_stream()
            .await
            .unwrap()
            .try_collect(),
    )
    .await
    .expect("multi-file [a, b] scan under 4 MiB io_buffer_size timed out")
    .unwrap();

    let mut row_idx = 0usize;
    for batch in &both {
        let a_col = batch["a"].as_fixed_size_list();
        let a_flat = a_col
            .values()
            .as_primitive::<arrow_array::types::UInt8Type>()
            .values();
        let b_col = batch["b"].as_binary::<i64>();
        for i in 0..batch.num_rows() {
            let a_off = i * ITEM_BYTES;
            let a_tag = u32::from_le_bytes(a_flat[a_off..a_off + 4].try_into().unwrap());
            assert_eq!(a_tag, row_idx as u32, "column a mismatch at row {row_idx}");

            let b_val = b_col.value(i);
            assert_eq!(b_val.len(), ITEM_BYTES);
            let b_tag = u32::from_le_bytes(b_val[0..4].try_into().unwrap());
            assert_eq!(
                b_tag,
                (row_idx as u32).wrapping_mul(3).wrapping_add(7),
                "column b mismatch at row {row_idx}"
            );
            row_idx += 1;
        }
    }
    assert_eq!(row_idx, TOTAL_ROWS);
}

/// Deterministic negative + positive control for the multi-file (`add_columns`)
/// waiting cycle where sibling file B holds an unconsumed priority-0 response
/// filling the 4 MiB `ScanScheduler` window while file A (page start row `r > 0`)
/// has already consumed shard 0 and triggers lazy shard 1.
#[tokio::test]
async fn test_fullzip_lazy_shard_bypass_breaks_multi_file_priority_waiting_cycle() {
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Path as ObjectPath;
    use lance_io::utils::CachedFileSize;

    let tmpdir = TempStdDir::default();
    let store = Arc::new(ObjectStore::local());
    let base = ObjectPath::from_filesystem_path(std::path::Path::new(&*tmpdir)).unwrap();
    let path_a = base.clone().join("col_a.lance");
    let path_b = base.join("col_b.lance");

    const WINDOW: u64 = 4 * 1024 * 1024;
    let data_a: Vec<u8> = (0..(WINDOW as usize * 2))
        .map(|i| ((i * 7 + 1) & 0xff) as u8)
        .collect();
    let data_b: Vec<u8> = (0..(WINDOW as usize * 2))
        .map(|i| ((i * 13 + 3) & 0xff) as u8)
        .collect();
    store.put(&path_a, &data_a).await.unwrap();
    store.put(&path_b, &data_b).await.unwrap();

    let scan_scheduler = ScanScheduler::new(store, SchedulerConfig::new(WINDOW));
    let file_a = scan_scheduler
        .open_file_with_priority(&path_a, 0, &CachedFileSize::new(data_a.len() as u64))
        .await
        .unwrap();
    let file_b = scan_scheduler
        .open_file_with_priority(&path_b, 0, &CachedFileSize::new(data_b.len() as u64))
        .await
        .unwrap();

    // 1. File A consumes shard 0 at page start row r = 9_000 > 0.
    let a_shard0 = file_a
        .submit_request(vec![0..1024 * 1024], 9_000)
        .await
        .unwrap();
    assert_eq!(a_shard0[0].as_ref(), &data_a[0..1024 * 1024]);

    // 2. File B holds an unconsumed priority-0 response occupying the full 4 MiB window.
    let b_held = file_b.submit_request(vec![0..WINDOW], 0);
    // Allow the scheduler task to dispatch B's priority-0 read into the window.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // 3. Negative control: without bypass, file A's lazy shard 1 (priority 9_000 > 0)
    // blocks indefinitely on bytes_avail and times out.
    let blocked = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        file_a.submit_request(vec![1024 * 1024..2 * 1024 * 1024], 9_000),
    )
    .await;
    assert!(
        blocked.is_err(),
        "without bypass_backpressure, priority-r shard 1 must block behind B's priority-0 window"
    );

    // 4. Positive control: with `with_bypass_backpressure()` (used by lazy shards 1..N
    // via LanceEncodingsIo::with_bypass_backpressure), file A's shard 1 completes
    // immediately and returns exact bytes.
    let bypass_a = file_a.with_bypass_backpressure();
    let a_shard1 = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        bypass_a.submit_request(vec![1024 * 1024..2 * 1024 * 1024], 9_000),
    )
    .await
    .expect("bypass_backpressure shard 1 should not time out")
    .unwrap();
    assert_eq!(a_shard1[0].as_ref(), &data_a[1024 * 1024..2 * 1024 * 1024]);

    // 5. File B's held response also completes with exact bytes.
    let b_bytes = b_held.await.unwrap();
    assert_eq!(b_bytes[0].as_ref(), &data_b[0..WINDOW as usize]);
}
