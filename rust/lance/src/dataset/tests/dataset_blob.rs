// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::dataset::blob::test_util::{
    BlobTestFixture, TrackedExternalBlob, complete_blob_v2_array, complete_blob_v2_field,
    create_multi_base_blob_v2_fixture, managed_blob_schema, nested_blob_v2_batch,
    nested_blob_v2_batch_with_field, unmanaged_blob_schema,
};
use crate::dataset::blob::{BlobFile, BlobRangeRequest, BlobReadRange};
use crate::utils::test::AmbiguousCommitHandler;
use crate::{
    Dataset,
    blob::{
        BlobArrayBuilder, BlobDescriptor, BlobDescriptorArrayBuilder, BlobFieldOptions, BlobRange,
        PackedBlobWriter, blob_field, blob_field_with_options,
    },
    dataset::{
        CommitBuilder, ExternalBlobMode, WriteMode, WriteParams,
        builder::DatasetBuilder,
        fragment::{FileFragment, FragReadConfig},
        scanner::AggregateExpr,
        transaction::{DataReplacementGroup, Operation, Transaction},
    },
};
use arrow::{
    array::AsArray,
    datatypes::{Int32Type, Int64Type, UInt8Type, UInt32Type, UInt64Type},
};
use arrow_array::RecordBatch;
use arrow_array::{
    Array, ArrayRef, GenericListArray, Int32Array, LargeBinaryArray, OffsetSizeTrait,
    RecordBatchIterator, StringArray, StructArray, UInt8Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema};
use byteorder::{ByteOrder, LittleEndian};
use bytes::Bytes;
use chrono::Utc;
use futures::{StreamExt, TryStreamExt};
use lance_arrow::{
    ARROW_EXT_NAME_KEY, BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY,
    BLOB_INLINE_SIZE_THRESHOLD_META_KEY, BLOB_META_KEY, BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY,
    BLOB_V2_EXT_NAME, DataTypeExt,
};
use lance_core::{
    Error, ROW_ID, Result,
    utils::tempfile::{TempDir, TempStrDir},
};
use lance_core::{
    datatypes::{BLOB_V2_LOGICAL_FIELDS, BlobHandling, BlobKind},
    utils::blob::blob_path,
};
use lance_datagen::{BatchCount, RowCount, array};
use lance_encoding::constants::PACKED_STRUCT_META_KEY;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::{
    reader::{FileReader, FileReaderOptions, ProjectedFileReader},
    version::{ConcreteFileVersion, LanceFileVersion},
    versions,
    writer::FileWriterOptions,
};
use lance_io::{
    ReadBatchParams,
    scheduler::{ScanScheduler, SchedulerConfig},
    storage::BackendWrapper,
    storage::{Storage, StorageParams},
    stream::RecordBatchStream,
    utils::CachedFileSize,
};
use lance_table::feature_flags::{FLAG_MANAGED_BLOBS, MANAGED_BLOBS_META_KEY};
use lance_table::format::BasePath;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::transaction::action::{Action, AddOverlays, CompositeOperation, Ref, UserStep};
use rstest::rstest;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use uuid::Uuid;

#[cfg(feature = "huggingface")]
use lance_io::storage::{
    StorageOptionsAccessor, StorageProvider, StorageRegistry,
    providers::huggingface::HuggingfaceStoreProvider,
};
#[cfg(feature = "huggingface")]
use wiremock::matchers::{method, path_regex};
#[cfg(feature = "huggingface")]
use wiremock::{Mock, MockServer, Request as MockRequest, ResponseTemplate};

#[rstest]
#[case::inline("blob.kind = 0", vec![Some(1), None, Some(2)])]
#[case::null("blob.kind IS NULL", vec![Some(1), Some(0), Some(0), Some(2), Some(0)])]
#[tokio::test]
async fn test_released_blob_descriptor_nulls(
    #[case] predicate: &str,
    #[case] remaining: Vec<Option<u8>>,
) {
    let dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let mut dataset = Dataset::open(dir.path_str().as_str()).await.unwrap();
    // This released fixture has a null blob beside non-null blobs in one fragment.
    for child in ["kind", "position", "size", "blob_id", "blob_uri"] {
        let column = format!("blob.{child}");
        let batch = dataset
            .scan()
            .project(&[column.as_str()])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 6);
        assert_eq!(batch.column(0).null_count(), 1);
        assert!(batch.column(0).is_null(2));

        let batch = dataset
            .scan()
            .project(&[column.as_str()])
            .unwrap()
            .filter(&format!("{column} IS NULL"))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert!(batch.column(0).is_null(0));
    }
    dataset.delete(predicate).await.unwrap();
    let batch = dataset
        .scan()
        .project(&["blob.kind"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch
            .column(0)
            .as_primitive::<UInt8Type>()
            .iter()
            .collect::<Vec<_>>(),
        remaining,
    );
}

fn descriptor_sizes(descriptor: &StructArray) -> Vec<Option<u64>> {
    descriptor
        .column_by_name("size")
        .unwrap()
        .as_primitive::<UInt64Type>()
        .iter()
        .collect()
}

fn descriptor_positions(descriptor: &StructArray) -> Vec<Option<u64>> {
    descriptor
        .column_by_name("position")
        .unwrap()
        .as_primitive::<UInt64Type>()
        .iter()
        .collect()
}

fn descriptor_kinds(descriptor: &StructArray) -> Vec<Option<u8>> {
    descriptor
        .column_by_name("kind")
        .unwrap()
        .as_primitive::<UInt8Type>()
        .iter()
        .collect()
}

fn descriptor_blob_ids(descriptor: &StructArray) -> Vec<Option<u32>> {
    descriptor
        .column_by_name("blob_id")
        .unwrap()
        .as_primitive::<UInt32Type>()
        .iter()
        .collect()
}

fn assert_descriptor(
    descriptor: &StructArray,
    sizes: &[Option<u64>],
    positions: &[Option<u64>],
    null_row: usize,
) {
    assert_eq!(descriptor_sizes(descriptor), sizes);
    assert_eq!(descriptor_positions(descriptor), positions);
    assert_eq!(
        descriptor_kinds(descriptor),
        sizes.iter().map(|size| size.map(|_| 0)).collect::<Vec<_>>()
    );
    assert_eq!(
        descriptor_blob_ids(descriptor),
        sizes.iter().map(|size| size.map(|_| 0)).collect::<Vec<_>>()
    );
    assert_eq!(descriptor.null_count(), 1);
    assert!(descriptor.is_null(null_row));
}

/// Lance 14.0.2's raw file writer stores each Blob v2 descriptor group as
/// anonymous top-level footer fields, including for a nested Blob. The raw
/// reader must attach every group back to its own parent before projection.
#[tokio::test]
async fn test_raw_reader_reads_released_blob_v2_footer() {
    let dir = crate::utils::test::copy_test_data_to_tmp("v14.0.2/blob_v2_raw_reader").unwrap();
    let path =
        lance_io::storage::Path::from_filesystem_path(dir.std_path().join("blob_v2_raw.lance"))
            .unwrap();
    let scheduler = Arc::new(ScanScheduler::new(
        Arc::new(Storage::local()),
        SchedulerConfig::default_for_testing(),
    ));
    let file_scheduler = scheduler
        .open_file(&path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file_scheduler.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &lance_file::testing::test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(reader.version(), ConcreteFileVersion::V2_2);

    let schema = reader.schema();
    assert_eq!(
        schema
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        vec!["id", "blob_a", "blob_b", "info"]
    );
    assert_eq!(schema.field("id").unwrap().id, 0);
    let blob_a = schema.field("blob_a").unwrap();
    let blob_b = schema.field("blob_b").unwrap();
    let info = schema.field("info").unwrap();
    assert_eq!(
        (blob_a.id, blob_a.parent_id, blob_a.nullable),
        (1, -1, true)
    );
    assert_eq!(
        (blob_b.id, blob_b.parent_id, blob_b.nullable),
        (8, -1, true)
    );
    assert_eq!((info.id, info.parent_id, info.nullable), (15, -1, true));
    assert_eq!(info.children.len(), 1);
    let payload = &info.children[0];
    assert_eq!(payload.name, "payload");
    assert_eq!(
        (payload.id, payload.parent_id, payload.nullable),
        (16, 15, true)
    );

    for blob in [blob_a, blob_b, payload] {
        assert!(blob.is_blob_v2());
        assert_eq!(
            blob.metadata.get(BLOB_META_KEY).map(String::as_str),
            Some("true")
        );
        assert_eq!(
            blob.metadata
                .get("lance-encoding:packed")
                .map(String::as_str),
            Some("true")
        );
        assert_eq!(
            blob.children
                .iter()
                .map(|child| child.name.as_str())
                .collect::<Vec<_>>(),
            vec!["kind", "position", "size", "blob_id", "blob_uri"]
        );
        for child in &blob.children {
            assert_eq!((child.id, child.parent_id), (-1, -1));
            assert!(child.children.is_empty());
        }
    }

    let batches = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            1024,
            16,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let batch = arrow_select::concat::concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(batch.num_rows(), 3);
    assert_eq!(batch.num_columns(), 4);
    assert_eq!(
        batch["id"]
            .as_primitive::<Int32Type>()
            .iter()
            .collect::<Vec<_>>(),
        vec![Some(10), Some(20), Some(30)]
    );

    let blob_a = batch["blob_a"].as_struct();
    let blob_b = batch["blob_b"].as_struct();
    let info = batch["info"].as_struct();
    assert_eq!(info.null_count(), 0);
    let payload = info.column_by_name("payload").unwrap().as_struct();
    assert_descriptor(
        blob_a,
        &[Some(5), None, Some(0)],
        &[Some(0), None, Some(64)],
        1,
    );
    assert_descriptor(
        blob_b,
        &[Some(3), Some(5), None],
        &[Some(64), Some(128), None],
        2,
    );
    assert_descriptor(
        payload,
        &[Some(8), None, Some(8)],
        &[Some(192), None, Some(256)],
        1,
    );

    let projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_2,
        schema,
        &["blob_b", "info.payload"],
    )
    .unwrap();
    let projected = reader
        .read_stream_projected(
            ReadBatchParams::RangeFull,
            1024,
            16,
            projection,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let projected =
        arrow_select::concat::concat_batches(&projected[0].schema(), &projected).unwrap();
    assert_eq!(projected.num_columns(), 2);
    assert_eq!(projected["blob_b"].to_data(), batch["blob_b"].to_data());
    assert_eq!(
        projected["info"]
            .as_struct()
            .column_by_name("payload")
            .unwrap()
            .to_data(),
        batch["info"]
            .as_struct()
            .column_by_name("payload")
            .unwrap()
            .to_data()
    );

    let mut projection = versions::reader_projection_from_column_names(
        ConcreteFileVersion::V2_2,
        schema,
        &["id", "blob_a"],
    )
    .unwrap();
    // Released descriptor schemas can differ in child nullability. Request the
    // same layout with annotations that differ from the persisted kind field.
    let kind = &mut Arc::make_mut(&mut projection.schema).fields[1].children[0];
    assert!(!kind.nullable);
    kind.nullable = true;
    kind.metadata
        .insert("description".into(), "Blob kind".into());
    let reader = ProjectedFileReader::try_open(
        file_scheduler,
        Some(projection),
        Arc::<DecoderPlugins>::default(),
        &lance_file::testing::test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let projected = reader
        .read_tasks(
            ReadBatchParams::RangeFull,
            1024,
            None,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .map(|task| task.task)
        .buffered(1)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let projected =
        arrow_select::concat::concat_batches(&projected[0].schema(), &projected).unwrap();
    assert_eq!(projected.num_columns(), 2);
    assert_eq!(projected["id"].to_data(), batch["id"].to_data());
    let descriptor = projected["blob_a"].as_struct();
    let kind = &descriptor.fields()[0];
    assert!(kind.is_nullable());
    assert_eq!(
        kind.metadata().get("description").map(String::as_str),
        Some("Blob kind")
    );
    assert_descriptor(
        descriptor,
        &[Some(5), None, Some(0)],
        &[Some(0), None, Some(64)],
        1,
    );
}

#[rstest]
#[tokio::test]
async fn managed_append_preserves_primary_base_root_semantics(
    #[values(false, true)] is_dataset_root: bool,
) {
    let test_dir = TempStrDir::default();
    let payload = vec![7; 100 * 1024];
    let make_reader = || {
        let mut blobs = BlobArrayBuilder::new(1);
        blobs.push_bytes(&payload).unwrap();
        let schema = Arc::new(managed_blob_schema(vec![blob_field("blob", false)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };
    Dataset::write(
        make_reader(),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(vec![BasePath::new(
                7,
                test_dir.to_string(),
                None,
                is_dataset_root,
            )]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            make_reader(),
            &test_dir,
            Some(WriteParams {
                mode: WriteMode::Append,
                data_storage_version: Some(LanceFileVersion::V2_3),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    for blob in blobs {
        assert_eq!(blob.unwrap().read().await.unwrap().as_ref(), payload);
    }
    assert_eq!(dataset.manifest.base_paths.len(), 1);
    let flags = FLAG_MANAGED_BLOBS
        | lance_table::feature_flags::FLAG_BASE_PATHS
        | lance_table::feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    assert_eq!(dataset.manifest.reader_feature_flags & flags, flags);
    assert_eq!(dataset.manifest.writer_feature_flags & flags, flags);
    assert_eq!(
        dataset.manifest.base_paths[&7].is_dataset_root,
        is_dataset_root
    );
    assert!(
        dataset
            .get_fragments()
            .iter()
            .all(|fragment| fragment.metadata().files[0].base_id.is_none())
    );
}

#[rstest]
#[case::primary(None)]
#[case::registered(Some(7))]
#[tokio::test]
async fn take_blobs_reports_resolved_managed_base(#[case] file_base: Option<u32>) {
    let dir = TempStrDir::default();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    // Both descriptors name the same object, one via the data file's base and
    // the other via a registered base pointing at the same directory.
    for base_id in [None, Some(7)] {
        values
            .push(BlobDescriptor::Managed {
                base_id,
                uri: "_blobs/shared.blob".to_string(),
                offset: 0,
                size: 1,
            })
            .unwrap();
    }
    let (field, values) = values.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(vec![BasePath::new(7, dir.to_string(), None, true)]),
            target_bases: file_base.map(|id| vec![id]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let files = Arc::new(dataset).take_blobs(&[0, 1], "blob").await.unwrap();
    let inherited = files[0].as_ref().unwrap();
    let explicit = files[1].as_ref().unwrap();
    assert_eq!(inherited.data_path(), explicit.data_path());
    assert_eq!(inherited.base_id(), file_base);
    assert_eq!(explicit.base_id(), Some(7));

    let payload_dir = std::path::Path::new(dir.as_ref()).join("_blobs");
    std::fs::create_dir_all(&payload_dir).unwrap();
    std::fs::write(payload_dir.join("shared.blob"), b"shared").unwrap();
    let probe = Arc::new(HeadProbe::default());
    let dataset = DatasetBuilder::from_uri(&dir)
        .with_store_params(StorageParams {
            backend_wrappers: vec![probe.clone()],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.referenced_blob_object_bytes().await.unwrap(), 6);
    assert_eq!(probe.blob_heads.load(Ordering::SeqCst), 1);
    assert_eq!(probe.blob_reads.load(Ordering::SeqCst), 0);
}

#[rstest]
#[case::local(None)]
#[case::registered(Some(7))]
#[case::maximum(Some(u32::MAX))]
#[tokio::test]
async fn managed_prepared_write_validates_registered_base(
    #[case] base_id: Option<u32>,
    #[values(false, true)] registered: bool,
    #[values(false, true)] nested: bool,
    #[values(false, true)] enabled: bool,
) {
    let table = TempStrDir::default();
    let objects = TempStrDir::default();
    let root: &str = if base_id.is_some() {
        objects.as_ref()
    } else {
        table.as_ref()
    };
    std::fs::create_dir_all(std::path::Path::new(root).join("_blobs")).unwrap();
    std::fs::write(
        std::path::Path::new(root).join("_blobs/test.blob"),
        b"payload",
    )
    .unwrap();
    let mut values = BlobDescriptorArrayBuilder::new("blob");
    values
        .push(BlobDescriptor::Managed {
            base_id,
            uri: "_blobs/test.blob".to_string(),
            offset: 1,
            size: 3,
        })
        .unwrap();
    let (field, values) = values.finish().unwrap().into_parts();
    let (field, values): (Field, ArrayRef) = if nested {
        let fields: arrow_schema::Fields = vec![field].into();
        (
            Field::new("nested", DataType::Struct(fields.clone()), false),
            Arc::new(StructArray::new(fields, vec![values], None)),
        )
    } else {
        (field, values)
    };
    let schema = Arc::new(if enabled {
        Schema::new(vec![field])
    } else {
        unmanaged_blob_schema(vec![field])
    });
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let result = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &table,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: base_id
                .filter(|_| registered)
                .map(|id| vec![BasePath::new(id, objects.to_string(), None, false)]),
            ..Default::default()
        }),
    )
    .await;
    if !enabled || (base_id.is_some() && !registered) {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = if enabled {
            "unknown base_id"
        } else {
            "requires schema metadata lance.blob.managed=true"
        };
        assert!(error.to_string().contains(message), "{error}");
    } else {
        let dataset = Arc::new(result.unwrap());
        assert_eq!(
            dataset.manifest.base_paths.len(),
            usize::from(base_id.is_some())
        );
        let blobs = dataset
            .take_blobs_by_indices(&[0], if nested { "nested.blob" } else { "blob" })
            .await
            .unwrap();
        assert_eq!(
            blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"ayl"
        );
    }
}

#[rstest]
#[case::adopt_stable(true)]
#[case::reuse_managed(false)]
#[tokio::test]
async fn managed_compaction_preserves_sidecars_after_source_gc(
    #[case] released: bool,
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    mock_instant::thread_local::MockClock::set_system_time(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap(),
    );
    let test_dir = TempStrDir::default();
    let payload = vec![b'p'; 16];
    let dedicated = vec![b'd'; 32];
    let mut blobs = BlobArrayBuilder::new(6);
    blobs.push_bytes(&payload).unwrap();
    blobs.push_bytes(b"inline").unwrap();
    blobs.push_null().unwrap();
    blobs.push_bytes(b"").unwrap();
    blobs.push_bytes(&dedicated).unwrap();
    blobs.push_bytes(b"inline").unwrap();
    let mut field = blob_field("blob", true);
    let mut metadata = field.metadata().clone();
    metadata.extend(HashMap::from([
        (
            BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
            "8".to_string(),
        ),
        (
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
            "24".to_string(),
        ),
    ]));
    field = field.with_metadata(metadata);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let old_data = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let mut dataset = if released {
        let mut dataset = Dataset::open(old_data.path_str().as_str()).await.unwrap();
        assert!(!dataset.manifest.has_managed_blobs());
        dataset
            .update_config([("test", "metadata-only")])
            .await
            .unwrap();
        assert!(!dataset.manifest.has_managed_blobs());
        dataset
            .update_schema_metadata([(MANAGED_BLOBS_META_KEY, "true")])
            .await
            .unwrap();
        assert!(dataset.manifest.has_managed_blobs());
        dataset
    } else {
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                max_rows_per_file: 3,
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    };
    assert_eq!(dataset.manifest.fragments.len(), 2);
    let before = dataset
        .table_state
        .storage
        .list(Some(&dataset.table_state.base))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let sidecars = before
        .iter()
        .filter(|object| object.location.extension() == Some("blob"))
        .map(|object| (object.location.clone(), object.size))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert!(!sidecars.is_empty());
    mock_instant::thread_local::MockClock::set_system_time(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap(),
    );
    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions {
            data_storage_version: Some(version),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest.fragments.len(), 1);
    assert!(dataset.manifest.has_managed_blobs());
    let cleanup_stats = crate::dataset::cleanup::cleanup_old_versions(
        &dataset,
        crate::dataset::cleanup::CleanupPolicy {
            before_timestamp: Some(Utc::now() + chrono::TimeDelta::seconds(1)),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let after = dataset
        .table_state
        .storage
        .list(Some(&dataset.table_state.base))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let remaining_sidecars = after
        .iter()
        .filter(|object| object.location.extension() == Some("blob"))
        .map(|object| (object.location.clone(), object.size))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(sidecars, remaining_sidecars);
    for source in before
        .iter()
        .filter(|object| object.location.extension() == Some("lance"))
    {
        assert!(
            !after
                .iter()
                .any(|object| object.location == source.location),
            "source={source:?}, stats={cleanup_stats:?}, fragments={:?}",
            dataset.manifest.fragments
        );
    }
    // Move the complete table and remove the old location. Both adopted
    // sidecars and newly written Managed objects must follow the table.
    let moved_dir = TempStrDir::default();
    std::fs::remove_dir(moved_dir.as_ref()).unwrap();
    let old_path = if released {
        old_data.path_str()
    } else {
        test_dir.to_string()
    };
    drop(dataset);
    std::fs::rename(&old_path, moved_dir.as_ref()).unwrap();
    let dataset = Dataset::open(&moved_dir).await.unwrap();
    assert!(dataset.manifest.base_paths.is_empty());
    crate::dataset::cleanup::cleanup_old_versions(
        &dataset,
        crate::dataset::cleanup::CleanupPolicy {
            before_timestamp: Some(Utc::now() + chrono::TimeDelta::seconds(1)),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let mut scan = dataset.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let scanned = scan.try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), 6);
    assert_eq!(scanned["blob"].as_binary::<i64>().value(0), payload);
    let values = Arc::new(dataset)
        .take_blobs_by_indices(&[0, 1, 2, 3, 4, 5], "blob")
        .await
        .unwrap();
    for index in [0, 4] {
        assert_eq!(values[index].as_ref().unwrap().kind(), BlobKind::Managed);
        assert_eq!(
            values[index]
                .as_ref()
                .unwrap()
                .read()
                .await
                .unwrap()
                .as_ref(),
            if index == 0 { &payload } else { &dedicated }.as_slice()
        );
    }
    for index in [1, 5] {
        assert_eq!(values[index].as_ref().unwrap().kind(), BlobKind::Inline);
        assert_eq!(
            values[index]
                .as_ref()
                .unwrap()
                .read()
                .await
                .unwrap()
                .as_ref(),
            b"inline"
        );
    }
    assert!(values[2].is_none());
    assert!(values[3].as_ref().unwrap().read().await.unwrap().is_empty());
}

#[tokio::test]
async fn managed_flag_survives_restore_of_unflagged_snapshot() {
    let dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let mut old = dataset.checkout_version(1).await.unwrap();
    assert!(!old.manifest.has_managed_blobs());
    dataset
        .update_schema_metadata([(MANAGED_BLOBS_META_KEY, "true")])
        .await
        .unwrap();
    crate::dataset::optimize::compact_files(&mut dataset, Default::default(), None)
        .await
        .unwrap();
    assert!(dataset.manifest.has_managed_blobs());
    old.restore().await.unwrap();
    assert!(old.manifest.has_managed_blobs());
    assert_ne!(old.manifest.writer_feature_flags & FLAG_MANAGED_BLOBS, 0);
    let values = Arc::new(old)
        .take_blobs_by_indices(&[0, 4], "blob")
        .await
        .unwrap();
    assert_eq!(values[0].as_ref().unwrap().kind(), BlobKind::Packed);
    assert_eq!(values[1].as_ref().unwrap().kind(), BlobKind::Dedicated);
    assert_eq!(
        values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"pppppppppppppppp"
    );
}

#[rstest]
#[case::append(WriteMode::Append)]
#[case::overwrite(WriteMode::Overwrite)]
#[tokio::test]
async fn managed_flag_activates_only_on_opted_in_blob_write(
    #[case] mode: WriteMode,
    #[values(None, Some("false"), Some("true"))] setting: Option<&str>,
    #[values(6, 16, 32)] size: usize,
) {
    let dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let files = dataset.manifest.fragments[0].files.clone();
    dataset.delete("_rowid = 1").await.unwrap();
    assert!(!dataset.manifest.has_managed_blobs());
    assert_eq!(dataset.manifest.fragments[0].files, files);
    assert!(dataset.manifest.fragments[0].deletion_file.is_some());

    if let Some(value) = setting {
        dataset
            .update_schema_metadata([(MANAGED_BLOBS_META_KEY, value)])
            .await
            .unwrap();
    }
    assert_eq!(
        dataset.manifest.has_managed_blobs(),
        setting == Some("true")
    );
    let metadata = dataset.schema().field("blob").unwrap().metadata.clone();
    let schema = Arc::new(Schema::new_with_metadata(
        vec![blob_field("blob", true).with_metadata(metadata)],
        dataset.schema().metadata.clone(),
    ));
    let payload = vec![b'p'; size];
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(&payload).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir.path_str(),
        Some(WriteParams {
            mode,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let flag = FLAG_MANAGED_BLOBS;
    let expected_flags = if setting == Some("true") { flag } else { 0 };
    assert_eq!(dataset.manifest.reader_feature_flags & flag, expected_flags);
    assert_eq!(dataset.manifest.writer_feature_flags & flag, expected_flags);
    let mut scan = dataset.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(
        batch["blob"].as_binary::<i64>().value(batch.num_rows() - 1),
        payload.as_slice()
    );
}

#[rstest]
#[tokio::test]
async fn blob_compaction_does_not_enable_managed_by_default_on_existing_table(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    #[values(None, Some("false"))] setting: Option<&str>,
) {
    let dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    if let Some(value) = setting {
        dataset
            .update_schema_metadata([(MANAGED_BLOBS_META_KEY, value)])
            .await
            .unwrap();
    }
    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions {
            data_storage_version: Some(version),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest.fragments.len(), 1);
    let flag = FLAG_MANAGED_BLOBS;
    assert_eq!(dataset.manifest.reader_feature_flags & flag, 0);
    assert_eq!(dataset.manifest.writer_feature_flags & flag, 0);
    let blobs = Arc::new(dataset)
        .take_blobs_by_indices(&[0, 4], "blob")
        .await
        .unwrap();
    assert_eq!(blobs[0].as_ref().unwrap().kind(), BlobKind::Packed);
    assert_eq!(blobs[1].as_ref().unwrap().kind(), BlobKind::Dedicated);
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"pppppppppppppppp"
    );
}

#[rstest]
#[tokio::test]
async fn new_blob_v2_table_enables_managed_blobs_by_default(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    let blob_options = BlobFieldOptions::default()
        .with_inline_size_threshold(4)
        .with_dedicated_size_threshold(std::num::NonZeroUsize::new(16).unwrap());
    let empty_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob_field_with_options("blob", true, blob_options.clone()),
    ]));
    let empty_dir = TempStrDir::default();
    let empty_dataset = Dataset::write(
        RecordBatchIterator::new(std::iter::empty(), empty_schema.clone()),
        &empty_dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        empty_dataset
            .schema()
            .metadata
            .get(MANAGED_BLOBS_META_KEY)
            .map(String::as_str),
        Some("true")
    );
    assert!(empty_dataset.manifest.has_managed_blobs());

    // Subsequent append using a caller schema without lance.blob.managed inherits "true".
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(b"packed-payload-1").unwrap();
    blobs.push_bytes(b"dedicated-sized-payload-012345").unwrap();
    let batch = RecordBatch::try_new(
        empty_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let appended = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], empty_schema.clone()),
        &empty_dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(appended.manifest.has_managed_blobs());
    let taken = Arc::new(appended)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(taken[0].as_ref().unwrap().kind(), BlobKind::Managed);
    assert_eq!(taken[1].as_ref().unwrap().kind(), BlobKind::Managed);

    // Explicit opt-out on creation keeps file-relative sidecars and leaves FLAG_MANAGED_BLOBS unset.
    let opted_out_dir = TempStrDir::default();
    let opted_out_schema = Arc::new(unmanaged_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field_with_options("blob", true, blob_options.clone()),
    ]));
    let opted_out_batch =
        RecordBatch::try_new(opted_out_schema.clone(), batch.columns().to_vec()).unwrap();
    let opted_out = Dataset::write(
        RecordBatchIterator::new([Ok(opted_out_batch)], opted_out_schema),
        &opted_out_dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        opted_out
            .schema()
            .metadata
            .get(MANAGED_BLOBS_META_KEY)
            .map(String::as_str),
        Some("false")
    );
    assert!(!opted_out.manifest.has_managed_blobs());
    let taken = Arc::new(opted_out)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(taken[0].as_ref().unwrap().kind(), BlobKind::Packed);
    assert_eq!(taken[1].as_ref().unwrap().kind(), BlobKind::Dedicated);

    // FragmentCreateBuilder + CommitBuilder on a brand-new table writes Managed blobs and sets flag.
    let frag_new_dir = TempStrDir::default();
    let frag_params = WriteParams {
        data_storage_version: Some(version),
        ..Default::default()
    };
    let fragments = crate::dataset::fragment::write::FragmentCreateBuilder::new(&frag_new_dir)
        .write_params(&frag_params)
        .write_fragments(RecordBatchIterator::new(
            [Ok(batch.clone())],
            empty_schema.clone(),
        ))
        .await
        .unwrap();
    let lance_schema = lance_core::datatypes::Schema::try_from(empty_schema.as_ref()).unwrap();
    let committed = crate::dataset::CommitBuilder::new(frag_new_dir.as_str())
        .execute(crate::dataset::transaction::Transaction::new(
            0,
            crate::dataset::transaction::Operation::Overwrite {
                fragments,
                schema: lance_schema,
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap();
    assert!(committed.manifest.has_managed_blobs());
    assert_eq!(
        committed
            .schema()
            .metadata
            .get(MANAGED_BLOBS_META_KEY)
            .map(String::as_str),
        Some("true")
    );
    let taken = Arc::new(committed)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(taken[0].as_ref().unwrap().kind(), BlobKind::Managed);
    assert_eq!(taken[1].as_ref().unwrap().kind(), BlobKind::Managed);

    // FragmentCreateBuilder against an existing unflagged table stays conservative (Packed/Dedicated)
    // even when caller leaves WriteMode at default Create before committing Append.
    let legacy_dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let legacy_dataset = Dataset::open(&legacy_dir.path_str()).await.unwrap();
    let legacy_field = blob_field("blob", true).with_metadata(
        legacy_dataset
            .schema()
            .field("blob")
            .unwrap()
            .metadata
            .clone(),
    );
    let legacy_schema = Arc::new(Schema::new(vec![legacy_field]));
    let mut legacy_blobs = BlobArrayBuilder::new(1);
    legacy_blobs.push_bytes(b"packed-payload-1").unwrap();
    let legacy_batch =
        RecordBatch::try_new(legacy_schema.clone(), vec![legacy_blobs.finish().unwrap()]).unwrap();
    let legacy_fragments =
        crate::dataset::fragment::write::FragmentCreateBuilder::new(&legacy_dir.path_str())
            .write_params(&frag_params)
            .write_fragments(RecordBatchIterator::new([Ok(legacy_batch)], legacy_schema))
            .await
            .unwrap();
    let legacy_committed = crate::dataset::CommitBuilder::new(Arc::new(legacy_dataset.clone()))
        .execute(crate::dataset::transaction::Transaction::new(
            legacy_dataset.version_id(),
            crate::dataset::transaction::Operation::Append {
                fragments: legacy_fragments,
            },
            None,
        ))
        .await
        .unwrap();
    assert!(!legacy_committed.manifest.has_managed_blobs());
    let last_row = (legacy_committed.count_rows(None).await.unwrap() - 1) as u64;
    let taken = Arc::new(legacy_committed)
        .take_blobs_by_indices(&[last_row], "blob")
        .await
        .unwrap();
    assert_eq!(taken[0].as_ref().unwrap().kind(), BlobKind::Packed);
}

#[rstest]
#[tokio::test]
async fn fragment_create_builder_explicit_schema_append_follows_committed_managed_policy(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    #[values(false, true)] multi: bool,
) {
    let dir = crate::utils::test::copy_test_data_to_tmp("v11.0.0/blob_sidecars").unwrap();
    let uri = dir.path_str();
    let dataset = Dataset::open(&uri).await.unwrap();
    assert!(!dataset.manifest.has_managed_blobs());

    // Clone the unflagged table schema and set lance.blob.managed=true only on the
    // explicit fragment schema passed to FragmentCreateBuilder in Append mode.
    let mut explicit_schema = dataset.schema().clone();
    explicit_schema
        .metadata
        .insert(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string());

    let packed_payload = vec![b'x'; 16];
    let dedicated_payload = vec![b'y'; 32];
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(&packed_payload).unwrap();
    blobs.push_bytes(&dedicated_payload).unwrap();
    let batch_schema =
        Arc::new(Schema::new(vec![blob_field("blob", true).with_metadata(
            dataset.schema().field("blob").unwrap().metadata.clone(),
        )]));
    let batch = RecordBatch::try_new(batch_schema.clone(), vec![blobs.finish().unwrap()]).unwrap();

    let append_params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let builder = crate::dataset::fragment::write::FragmentCreateBuilder::new(&uri)
        .schema(&explicit_schema)
        .write_params(&append_params);
    let source = RecordBatchIterator::new([Ok(batch)], batch_schema);
    let fragments = if multi {
        builder.write_fragments(source).await.unwrap()
    } else {
        vec![builder.write(source, None).await.unwrap()]
    };

    let committed = crate::dataset::CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(crate::dataset::transaction::Transaction::new(
            dataset.version_id(),
            crate::dataset::transaction::Operation::Append { fragments },
            None,
        ))
        .await
        .unwrap();
    assert!(!committed.manifest.has_managed_blobs());

    // Cleanup with delete_unverified must keep all committed payloads intact.
    crate::dataset::cleanup::cleanup_old_versions(
        &committed,
        crate::dataset::cleanup::CleanupPolicy {
            before_timestamp: Some(Utc::now() + chrono::TimeDelta::seconds(1)),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let total_rows = committed.count_rows(None).await.unwrap();
    let appended_indices = [(total_rows - 2) as u64, (total_rows - 1) as u64];
    let taken = Arc::new(committed.clone())
        .take_blobs_by_indices(&appended_indices, "blob")
        .await
        .unwrap();
    assert_eq!(taken[0].as_ref().unwrap().kind(), BlobKind::Packed);
    assert_eq!(
        taken[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        packed_payload.as_slice()
    );
    assert_eq!(taken[1].as_ref().unwrap().kind(), BlobKind::Dedicated);
    assert_eq!(
        taken[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        dedicated_payload.as_slice()
    );

    let mut scan = committed.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let scanned = scan.try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), total_rows);
    assert_eq!(
        scanned["blob"].as_binary::<i64>().value(total_rows - 2),
        packed_payload.as_slice()
    );
    assert_eq!(
        scanned["blob"].as_binary::<i64>().value(total_rows - 1),
        dedicated_payload.as_slice()
    );
}

#[rstest]
#[tokio::test]
async fn write_columns_follows_destination_managed_policy_across_cleanup(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    #[values(false, true)] copy_source_metadata: bool,
) {
    let dir = TempStrDir::default();
    let source_dir = TempStrDir::default();
    let field = blob_field_with_options(
        "blob",
        true,
        BlobFieldOptions::default()
            .with_inline_size_threshold(8)
            .with_dedicated_size_threshold(std::num::NonZeroUsize::new(24).unwrap()),
    );
    let schema = Arc::new(Schema::new(vec![field.clone()]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(vec![b'x'; 32]).unwrap();
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let params = WriteParams {
        data_storage_version: Some(version),
        ..Default::default()
    };
    let source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema),
        &source_dir,
        Some(params.clone()),
    )
    .await
    .unwrap();
    assert!(source.manifest.has_managed_blobs());

    let target_schema = Arc::new(unmanaged_blob_schema(vec![field]));
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], target_schema),
        &dir,
        Some(params),
    )
    .await
    .unwrap();
    dataset
        .update_schema_metadata(std::iter::empty::<(&str, &str)>())
        .replace()
        .await
        .unwrap();
    assert!(!dataset.manifest.has_managed_blobs());

    let mut supplied = dataset.schema().clone();
    if copy_source_metadata {
        supplied.metadata.clone_from(&source.schema().metadata);
    }
    let replacement = dataset.get_fragments()[0]
        .write_columns(futures::stream::iter([Ok(batch)]), &supplied)
        .await
        .unwrap();
    let dataset = crate::dataset::CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(crate::dataset::transaction::Transaction::new(
            dataset.version_id(),
            crate::dataset::transaction::Operation::DataReplacement {
                replacements: vec![replacement],
                data_change: true,
            },
            None,
        ))
        .await
        .unwrap();
    assert!(!dataset.manifest.has_managed_blobs());

    for phase in 0..2 {
        let mut scan = dataset.scan();
        scan.blob_handling(BlobHandling::AllBinary);
        let values = scan.try_into_batch().await.unwrap();
        assert_eq!(values["blob"].as_binary::<i64>().value(0), vec![b'x'; 32]);
        if phase == 0 {
            crate::dataset::cleanup::cleanup_old_versions(
                &dataset,
                crate::dataset::cleanup::CleanupPolicy {
                    before_timestamp: Some(Utc::now() + chrono::TimeDelta::seconds(1)),
                    delete_unverified: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        }
    }
}

#[rstest]
#[case::drop_column(false)]
#[case::overwrite(true)]
#[tokio::test]
async fn managed_flag_survives_removing_blob_columns(#[case] overwrite: bool) {
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(b"inline").unwrap();
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blob", false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![1])), blobs.finish().unwrap()],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if overwrite {
        let batch = arrow_array::record_batch!(("id", Int32, [2])).unwrap();
        dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Arc::new(dataset.clone()),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    } else {
        dataset.drop_columns(&["blob"]).await.unwrap();
    }
    dataset
        .update_schema_metadata([(MANAGED_BLOBS_META_KEY, "false")])
        .await
        .unwrap();
    dataset
        .update_config([("test", "metadata-only")])
        .await
        .unwrap();
    let flag = FLAG_MANAGED_BLOBS;
    assert_eq!(dataset.manifest.reader_feature_flags & flag, flag);
    assert_eq!(dataset.manifest.writer_feature_flags & flag, flag);
    assert!(dataset.schema().field("blob").is_none());
    assert_eq!(dataset.scan().try_into_batch().await.unwrap().num_rows(), 1);
}

#[rstest]
#[case::inline(BlobKind::Inline, 8, 16)]
#[case::packed(BlobKind::Packed, 0, 16)]
#[case::dedicated(BlobKind::Dedicated, 0, 1)]
#[case::managed_cross_base(BlobKind::Managed, 0, 1)]
#[tokio::test]
async fn deep_clone_blanks_deleted_non_nullable_overlay_blobs(
    #[case] kind: BlobKind,
    #[case] inline: usize,
    #[case] dedicated: usize,
) {
    let source_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let base_dir = TempStrDir::default();
    let schema = managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blob", false).with_metadata(HashMap::from([
            (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
            (
                BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                inline.to_string(),
            ),
            (
                BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                dedicated.to_string(),
            ),
        ])),
    ]);
    let batch = |schema: Schema, ids: Vec<i32>, values: &[&str]| {
        let mut blobs = BlobArrayBuilder::new(values.len());
        for value in values {
            blobs.push_bytes(value.as_bytes()).unwrap();
        }
        let schema = Arc::new(schema);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(ids)), blobs.finish().unwrap()],
        )
        .unwrap();
        RecordBatchIterator::new([Ok(batch)], schema)
    };
    let mut source = Dataset::write(
        batch(schema.clone(), vec![0, 1, 2], &["base", "old", "keep"]),
        &source_dir,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(7, base_dir.to_string(), None, true)]),
            target_bases: Some(vec![7]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut schema = schema;
    if matches!(kind, BlobKind::Packed | BlobKind::Dedicated) {
        source
            .update_schema_metadata([(MANAGED_BLOBS_META_KEY, "false")])
            .await
            .unwrap();
        schema.metadata = source.schema().metadata.clone();
    }
    source
        .append(batch(schema, vec![3, 4], &["live", "deleted"]), None)
        .await
        .unwrap();
    assert_eq!(source.fragments()[0].files[0].base_id, Some(7));
    assert_eq!(source.fragments()[1].files[0].base_id, None);
    let mut scan = source.scan();
    scan.blob_handling(BlobHandling::BlobsDescriptions);
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(
        descriptor_kinds(rows["blob"].as_struct())[3],
        Some(kind as u8)
    );
    // Reuse the second file as a dense overlay on the first fragment.
    let overlay = DataOverlayFile {
        data_file: source.fragments()[1].files[0].clone(),
        coverage: OverlayCoverage::dense([0, 1].into_iter().collect()),
        committed_version: 0,
    };
    source.delete("id >= 3").await.unwrap();
    let action = Action::AddOverlays(AddOverlays::new_unchecked(
        Ref::Committed(source.fragments()[0].id),
        vec![overlay],
    ));
    let transaction = Transaction::new(
        source.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "overlay",
            vec![action],
        )])),
        None,
    );
    let mut source = CommitBuilder::new(Arc::new(source))
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await
        .unwrap();
    source.delete("id = 4").await.unwrap();
    assert!(source.fragments()[0].deletion_file.is_some());
    source
        .deep_clone(&target_dir, source.version_id(), None)
        .await
        .unwrap();
    std::fs::remove_dir_all(source_dir.as_ref()).unwrap();
    std::fs::remove_dir_all(base_dir.as_ref()).unwrap();
    let cloned = Dataset::open(target_dir.as_str()).await.unwrap();
    assert!(!cloned.schema().field("blob").unwrap().nullable);
    let mut scan = cloned.scan();
    scan.with_row_id()
        .include_deleted_rows()
        .blob_handling(BlobHandling::BlobsDescriptions);
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(rows["id"].as_primitive::<Int32Type>().values(), &[3, 4, 2]);
    assert!(rows[ROW_ID].is_null(1));
    let descriptors = rows["blob"].as_struct();
    assert!(descriptors.is_valid(1));
    assert_eq!(
        descriptor_kinds(descriptors)[1],
        Some(BlobKind::Inline as u8)
    );
    // An empty inline buffer follows any live inline bytes already written.
    if kind != BlobKind::Inline {
        assert_eq!(descriptor_positions(descriptors)[1], Some(0));
    }
    assert_eq!(descriptor_sizes(descriptors)[1], Some(0));
    let mut scan = cloned.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let rows = scan.try_into_batch().await.unwrap();
    let values = rows["blob"].as_binary::<i64>();
    assert_eq!(values.value(0), b"live");
    assert_eq!(values.value(1), b"keep");
}

#[rstest]
#[tokio::test]
async fn managed_clone_preserves_existing_retention_contract(
    #[values(false, true)] deep: bool,
    #[values(false, true)] registered: bool,
    #[values(None, Some("false"), Some("true"))] opt_in: Option<&str>,
) {
    let source_dir = TempStrDir::default();
    let clone_dir = TempStrDir::default();
    let external_dir = TempDir::default();
    let external_path = external_dir.std_path().join("external.bin");
    std::fs::write(&external_path, b"external").unwrap();
    let payload = vec![9; 16];
    let dedicated_payload = vec![7; 32];
    let mut blobs = BlobArrayBuilder::new(6);
    for row in 0..6 {
        match row {
            2 => blobs
                .push_uri(format!("file://{}", external_path.display()))
                .unwrap(),
            4 => blobs.push_bytes(b"inline").unwrap(),
            _ => blobs.push_bytes(&payload).unwrap(),
        }
    }
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blob", true).with_metadata(HashMap::from([
            (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
            (
                BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                "8".to_string(),
            ),
            (
                BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                "24".to_string(),
            ),
        ])),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap();
    let mut source = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &source_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            initial_bases: registered
                .then(|| vec![BasePath::new(7, source_dir.to_string(), None, true)]),
            target_bases: registered.then_some(vec![7]),
            max_rows_per_file: 3,
            allow_external_blob_outside_bases: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    source = crate::dataset::blob::test_util::with_legacy_blob_reads(&source).await;
    source.delete("id IN (1, 3, 5)").await.unwrap();
    source
        .update_schema_metadata([(MANAGED_BLOBS_META_KEY, opt_in)])
        .await
        .unwrap();
    if opt_in != Some("true") {
        let mut blobs = BlobArrayBuilder::new(2);
        blobs.push_bytes(&payload).unwrap();
        blobs.push_bytes(&dedicated_payload).unwrap();
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int32, false),
                blob_field("blob", true)
                    .with_metadata(source.schema().field("blob").unwrap().metadata.clone()),
            ],
            source.schema().metadata.clone(),
        ));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![6, 7])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        source = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            Arc::new(source.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                target_bases: registered.then_some(vec![7]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    let version = source.version_id();
    let mut cloned = if deep {
        source.deep_clone(&clone_dir, version, None).await.unwrap()
    } else {
        source.tags().create("clone_source", version).await.unwrap();
        source
            .shallow_clone(&clone_dir, "clone_source", None)
            .await
            .unwrap()
    };
    assert!(cloned.manifest.has_managed_blobs());
    assert_eq!(cloned.schema().metadata, source.schema().metadata);
    if deep && !registered {
        for fragment in source.get_fragments() {
            let target = cloned.get_fragment(fragment.id()).unwrap();
            if fragment.metadata().deletion_file.is_some() {
                assert_eq!(
                    target.metadata().deletion_file,
                    fragment.metadata().deletion_file
                );
                let mut scan = target.scan();
                scan.with_row_id()
                    .include_deleted_rows()
                    .blob_handling(BlobHandling::AllBinary);
                let rows = scan.try_into_batch().await.unwrap();
                assert_eq!(rows.num_rows(), 3);
                assert!(rows[ROW_ID].null_count() > 0);
                for row in 0..rows.num_rows() {
                    if rows[ROW_ID].is_null(row) {
                        assert!(rows["blob"].as_binary::<i64>().value(row).is_empty());
                    }
                }
                continue;
            }
            assert_eq!(target.metadata(), fragment.metadata());
            for file in &fragment.metadata().files {
                let relative = format!("data/{}", file.path);
                assert_eq!(
                    std::fs::read(std::path::Path::new(source_dir.as_ref()).join(&relative))
                        .unwrap(),
                    std::fs::read(std::path::Path::new(clone_dir.as_ref()).join(&relative))
                        .unwrap(),
                );
            }
        }
    }
    if !deep {
        crate::dataset::optimize::compact_files(&mut cloned, Default::default(), None)
            .await
            .unwrap();
    }
    source.checkout_latest().await.unwrap();
    assert_eq!(source.version_id(), version);
    if deep {
        std::fs::remove_dir_all(source_dir.as_ref()).unwrap();
    } else {
        source.delete("true").await.unwrap();
        let version = source.version_id();
        crate::dataset::cleanup::cleanup_old_versions(
            &source,
            crate::dataset::cleanup::CleanupPolicy {
                before_version: Some(version),
                error_if_tagged_old_versions: false,
                delete_unverified: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        source.checkout_latest().await.unwrap();
        assert_eq!(source.version_id(), version);
        assert_eq!(source.count_rows(None).await.unwrap(), 0);
    }
    let num_rows = if opt_in == Some("true") { 3 } else { 5 };
    assert_eq!(cloned.count_rows(None).await.unwrap(), num_rows);
    let blobs = Arc::new(cloned)
        .take_blobs_by_indices(&(0..num_rows as u64).collect::<Vec<_>>(), "blob")
        .await
        .unwrap();
    let mut expected = vec![
        (
            if deep || opt_in == Some("true") {
                BlobKind::Managed
            } else {
                BlobKind::Packed
            },
            payload.as_slice(),
        ),
        (BlobKind::External, b"external".as_slice()),
        (BlobKind::Inline, b"inline".as_slice()),
    ];
    if opt_in != Some("true") {
        expected.extend([
            (
                if deep && registered {
                    BlobKind::Managed
                } else {
                    BlobKind::Packed
                },
                payload.as_slice(),
            ),
            (
                if deep && registered {
                    BlobKind::Managed
                } else {
                    BlobKind::Dedicated
                },
                dedicated_payload.as_slice(),
            ),
        ]);
    }
    for (blob, (kind, bytes)) in blobs.into_iter().zip(expected) {
        let blob = blob.unwrap();
        assert_eq!(blob.kind(), kind);
        assert_eq!(blob.read().await.unwrap().as_ref(), bytes);
    }
}

#[rstest]
#[case::deleted_external(false)]
#[case::live_external(true)]
#[tokio::test]
async fn test_deep_clone_to_remote_materializes_local_managed_blob_base(
    #[case] has_live_external: bool,
) {
    let source_dir = TempStrDir::default();
    let target = format!("shared-memory://managed-clone-{}/table", Uuid::new_v4());
    let managed_base_id = 7;
    let external = TrackedExternalBlob::new(8, "external", b"external payload");
    let payload = b"managed payload";
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(payload).unwrap();
    blobs.push_uri(&external.uri).unwrap();
    let blob = blob_field("blob", false).with_metadata(HashMap::from([
        (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
        (
            BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
            "8".to_string(),
        ),
    ]));
    let schema = Arc::new(managed_blob_schema(vec![
        Field::new("id", DataType::Int32, false),
        blob,
    ]));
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
        &source_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            initial_bases: Some(vec![
                BasePath::new(managed_base_id, source_dir.to_string(), None, true),
                external.base.clone(),
            ]),
            target_bases: Some(vec![managed_base_id]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(source.manifest.has_managed_blobs());
    if !has_live_external {
        source.delete("id = 1").await.unwrap();
    }

    let version = source.version_id();
    let cloned = source.deep_clone(&target, version, None).await.unwrap();
    assert!(!cloned.manifest.base_paths.contains_key(&managed_base_id));
    if has_live_external {
        assert_eq!(
            cloned.manifest.base_paths.get(&external.base.id),
            Some(&external.base)
        );
        let err = DatasetBuilder::from_uri(&target)
            .with_base_store_params(&external.base.path, external.store_params())
            .load()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("cannot read local storage base"),
            "{err}"
        );
    } else {
        drop(cloned);
        drop(source);
        drop(source_dir);
        let clone = Arc::new(Dataset::open(&target).await.unwrap());
        assert!(clone.manifest.base_paths.is_empty());
        let values = clone.take_blobs_by_indices(&[0], "blob").await.unwrap();
        let blob = values[0].as_ref().unwrap();
        assert_eq!(blob.kind(), BlobKind::Managed);
        assert_eq!(blob.read().await.unwrap().as_ref(), payload);
    }
}

#[tokio::test]
async fn test_deep_clone_managed_and_external_blobs_with_independent_base() {
    let source_dir = TempStrDir::default();
    let id = Uuid::new_v4();
    let base_uri = format!("shared-memory://mixed-source-{id}/base");
    let target_uri = format!("shared-memory://mixed-target-{id}/table");
    let base_id = 7;
    // Only the independent binding has the objects for this registered base.
    #[derive(Debug)]
    struct OverrideBackend(Arc<dyn lance_io::storage::StorageBackend>);
    impl BackendWrapper for OverrideBackend {
        fn wrap(
            &self,
            _: &str,
            _: Arc<dyn lance_io::storage::StorageBackend>,
        ) -> Arc<dyn lance_io::storage::StorageBackend> {
            self.0.clone()
        }
    }
    let base_params = StorageParams {
        backend_wrappers: vec![Arc::new(OverrideBackend(
            lance_io::utils::testing::memory_backend(),
        ))],
        ..Default::default()
    };
    let (base_store, base_root) =
        Storage::from_uri_and_params(Arc::default(), &base_uri, &base_params)
            .await
            .unwrap();
    let external = b"external payload";
    base_store
        .put(&base_root.clone().join("payload.bin"), external)
        .await
        .unwrap();
    let managed = b"managed payload";
    let mut blobs = BlobArrayBuilder::new(2);
    blobs.push_bytes(managed).unwrap();
    blobs.push_uri(format!("{base_uri}/payload.bin")).unwrap();
    let schema = Arc::new(managed_blob_schema(vec![
        blob_field("blob", false).with_metadata(HashMap::from([
            (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
            (
                BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                "8".to_string(),
            ),
        ])),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let mut source = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &source_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            initial_bases: Some(vec![BasePath::new(base_id, base_uri.clone(), None, false)]),
            target_bases: Some(vec![base_id]),
            base_store_params: Some(HashMap::from([(base_uri.clone(), base_params.clone())])),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(source.manifest.has_managed_blobs());
    assert_eq!(source.manifest.fragments[0].files[0].base_id, Some(base_id));
    let version = source.version_id();
    let preview = source
        .explain_deep_clone(&target_uri, version, None)
        .await
        .unwrap();
    // The fixture contains one data file and one managed payload. The
    // external payload must not contribute to the transfer estimate.
    let data_file = &source.manifest.fragments[0].files[0];
    let file_size = base_store
        .size(&data_file.path_in(base_root.clone(), &base_store))
        .await
        .unwrap();
    assert_eq!(preview.copy_operations, 2);
    assert_eq!(preview.source_bytes, file_size + managed.len() as u64);
    assert!(preview.may_retain_external_blobs);
    let (preview_target, preview_root) = Storage::from_uri_and_params(
        source.session().store_registry(),
        &target_uri,
        &Default::default(),
    )
    .await
    .unwrap();
    assert!(
        preview_target
            .list(Some(&preview_root))
            .next()
            .await
            .is_none()
    );

    source.deep_clone(&target_uri, version, None).await.unwrap();

    let reopened = DatasetBuilder::from_uri(&target_uri)
        .with_base_store_params(&base_uri, base_params)
        .load()
        .await
        .unwrap();
    let values = Arc::new(reopened)
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    let managed_blob = values[0].as_ref().unwrap();
    assert_eq!(managed_blob.kind(), BlobKind::Managed);
    assert_eq!(managed_blob.base_id(), None);
    assert_eq!(managed_blob.read().await.unwrap().as_ref(), managed);
    let external_blob = values[1].as_ref().unwrap();
    assert_eq!(external_blob.kind(), BlobKind::External);
    assert_eq!(external_blob.base_id(), Some(base_id));
    assert_eq!(external_blob.read().await.unwrap().as_ref(), external);
}

#[rstest]
#[case::shallow("shared-memory://raw-clone-defaults/shallow", true)]
#[case::deep("shared-memory://raw-clone-defaults/deep", false)]
#[tokio::test]
async fn test_raw_clone_uses_source_provider_defaults(
    #[case] source_uri: &str,
    #[case] is_shallow: bool,
) -> Result<()> {
    let payload = b"test managed payload";
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(payload)?;
    let field = blob_field_with_options(
        "blob",
        false,
        BlobFieldOptions::default().with_inline_size_threshold(8),
    );
    let schema = Arc::new(managed_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish()?])?;
    let source = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        source_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await?;
    assert!(source.manifest.has_managed_blobs());

    let destination = "memory://";
    let session = source.session();
    let destination_handler = Arc::new(AmbiguousCommitHandler::default());
    // The destination handler can publish, but cannot resolve a source version.
    destination_handler
        .fail_resolve
        .store(true, Ordering::SeqCst);
    let mut builder = CommitBuilder::new(destination)
        .with_session(session.clone())
        .with_commit_handler(destination_handler);
    if is_shallow {
        builder = builder.with_base_store_params(Some(HashMap::from([(
            source_uri.to_owned(),
            StorageParams::default(),
        )])));
    } else {
        let (store, base) = Storage::from_uri_and_params(
            session.store_registry(),
            destination,
            &Default::default(),
        )
        .await?;
        for (relative, path, base_id) in source.plan_deep_clone(&store).await?.paths {
            let mut target_path = base.clone();
            target_path.extend(relative.parts());
            source
                .storage(base_id)
                .await?
                .copy_via_stream(&path, &store, &target_path)
                .await?;
        }
        builder = builder.with_storage(store).with_deep_clone_files_copied();
    }
    let version = source.version_id();
    let transaction = Transaction::new(
        version,
        Operation::Clone {
            is_shallow,
            ref_name: None,
            ref_version: version,
            ref_path: source_uri.to_owned(),
            branch_name: None,
        },
        None,
    );
    let clone = Arc::new(builder.execute(transaction).await?);
    let values = clone.take_blobs_by_indices(&[0], "blob").await?;
    let blob = values[0].as_ref().unwrap();
    assert_eq!(blob.kind(), BlobKind::Managed);
    assert_eq!(blob.read().await?.as_ref(), payload);
    Ok(())
}

async fn stable_row_id_blob_dataset_with_deleted_row() -> (TempStrDir, Arc<Dataset>, Vec<u64>) {
    let test_dir = TempStrDir::default();
    let mut blob_builder = BlobArrayBuilder::new(3);
    blob_builder.push_bytes(b"AAaa").unwrap();
    blob_builder.push_bytes(b"BBbb").unwrap();
    blob_builder.push_bytes(b"CCcc").unwrap();
    let schema = Arc::new(Schema::new(vec![
        blob_field("blob", true),
        Field::new("idx", DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            blob_builder.finish().unwrap(),
            Arc::new(UInt64Array::from(vec![0, 1, 2])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let with_row_ids = dataset
        .scan()
        .project(&["idx"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let indices = with_row_ids["idx"].as_primitive::<UInt64Type>();
    let ids = with_row_ids[ROW_ID].as_primitive::<UInt64Type>();
    let mut row_ids = vec![0; with_row_ids.num_rows()];
    for (index, row_id) in indices.values().iter().zip(ids.values()) {
        row_ids[*index as usize] = *row_id;
    }

    dataset.delete("idx = 1").await.unwrap();
    (test_dir, Arc::new(dataset), row_ids)
}

#[tokio::test]
pub async fn test_take_blobs() {
    let fixture = BlobTestFixture::new().await;

    let row_ids = fixture
        .dataset
        .scan()
        .project::<String>(&[])
        .unwrap()
        .filter("filterme >= 10")
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let row_ids = row_ids.column(0).as_primitive::<UInt64Type>().values();
    let row_ids = vec![row_ids[5], row_ids[17], row_ids[23]];

    let blobs = fixture.dataset.take_blobs(&row_ids, "blobs").await.unwrap();

    for (actual_idx, (expected_batch_idx, expected_row_idx)) in
        [(1, 5), (2, 7), (3, 3)].iter().enumerate()
    {
        let val = blobs[actual_idx].as_ref().unwrap().read().await.unwrap();
        let expected = fixture.data[*expected_batch_idx]
            .column(1)
            .as_binary::<i64>()
            .value(*expected_row_idx);

        assert_eq!(&val, expected);
    }
}

#[tokio::test]
async fn test_read_blobs_requires_selection() {
    let fixture = BlobTestFixture::new().await;

    let err = fixture.dataset.read_blobs("blobs").unwrap().execute().await;

    assert!(matches!(err, Err(Error::InvalidInput { .. })));
    assert!(
        err.unwrap_err()
            .to_string()
            .contains("requires a row selection")
    );
}

#[tokio::test]
async fn test_read_blobs_by_indices_execute() {
    let fixture = BlobTestFixture::new().await;
    let indices = vec![2, 12, 22];

    let blobs = fixture
        .dataset
        .read_blobs("blobs")
        .unwrap()
        .with_row_indices(indices)
        .execute()
        .await
        .unwrap();

    assert_eq!(blobs.len(), 3);
    for (actual_idx, (expected_batch_idx, expected_row_idx)) in
        [(0, 2), (1, 2), (2, 2)].iter().enumerate()
    {
        let expected = fixture.data[*expected_batch_idx]
            .column(1)
            .as_binary::<i64>()
            .value(*expected_row_idx);
        assert_eq!(blobs[actual_idx].data.as_deref(), Some(expected));
    }
}

#[tokio::test]
pub async fn test_take_blobs_by_indices() {
    let fixture = BlobTestFixture::new().await;

    let fragments = fixture.dataset.fragments();
    assert!(fragments.len() >= 2);
    let mut indices = Vec::with_capacity(fragments.len());
    let mut last = 2;

    for frag in fragments.iter() {
        indices.push(last as u64);
        last += frag.num_rows().unwrap_or(0);
    }
    indices.pop();

    // Row indices
    assert_eq!(indices, [2, 12, 22]);
    let blobs = fixture
        .dataset
        .take_blobs_by_indices(&indices, "blobs")
        .await
        .unwrap();

    // Row IDs
    let row_ids = fragments
        .iter()
        .map(|frag| (frag.id << 32) + 2)
        .collect::<Vec<_>>();
    let blobs2 = fixture.dataset.take_blobs(&row_ids, "blobs").await.unwrap();

    for (blob1, blob2) in blobs.iter().zip(blobs2.iter()) {
        let blob1 = blob1.as_ref().unwrap();
        let blob2 = blob2.as_ref().unwrap();
        assert_eq!(blob1.position(), blob2.position());
        assert_eq!(blob1.size(), blob2.size());
        assert_eq!(blob1.data_path(), blob2.data_path());
    }

    // Unsorted indices spanning fragments use the take remapping path, which
    // carries _rowaddr internally and must still preserve the requested order.
    let indices = [33_u64, 17, 5, 28, 12, 39];
    let blobs = fixture
        .dataset
        .take_blobs_by_indices(&indices, "blobs")
        .await
        .unwrap();
    for (blob, index) in blobs.iter().zip(indices) {
        let actual = blob.as_ref().unwrap().read().await.unwrap();
        let index = index as usize;
        let expected = fixture.data[index / 10]
            .column(1)
            .as_binary::<i64>()
            .value(index % 10);
        assert_eq!(actual.as_ref(), expected);
    }
}

#[rstest]
#[case::all_valid_first(false)]
#[case::nullable_first(true)]
#[tokio::test]
async fn test_write_blob_batches_with_mixed_nullability(#[case] nulls_first: bool) {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
            BLOB_META_KEY.to_string(),
            "true".to_string(),
        )])),
    ]));
    let batch = |values: Vec<Option<&[u8]>>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(LargeBinaryArray::from(values))],
        )
        .unwrap()
    };

    // Definition-level semantics come from each batch's validity bitmap. Both
    // transitions must start a new descriptor page so nulls remain distinct
    // from valid empty blobs.
    let all_valid = batch(vec![Some(b"a".as_slice()), Some(b"".as_slice())]);
    let with_null = batch(vec![Some(b"c".as_slice()), None]);
    let (batches, expected) = if nulls_first {
        (
            vec![with_null, all_valid],
            vec![Some(b"c".as_slice()), None, Some(b"a"), Some(b"")],
        )
    } else {
        (
            vec![all_valid, with_null],
            vec![Some(b"a".as_slice()), Some(b""), Some(b"c"), None],
        )
    };

    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let dataset = Arc::new(
        Dataset::write(
            reader,
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let blobs = dataset
        .take_blobs_by_indices(&[0, 1, 2, 3], "blob")
        .await
        .unwrap();
    assert_eq!(blobs.len(), expected.len());
    for (row_idx, (blob, expected)) in blobs.into_iter().zip(expected).enumerate() {
        let actual = match blob {
            Some(blob) => Some(blob.read().await.unwrap()),
            None => None,
        };
        assert_eq!(actual.as_deref(), expected, "row {row_idx}");
    }
}

#[tokio::test]
pub async fn test_take_blob_id_not_exist() {
    let fixture = BlobTestFixture::new().await;

    let err = fixture.dataset.take_blobs(&[1000], "blobs").await;

    assert!(matches!(err, Err(Error::InvalidInput { .. })));
}

#[tokio::test]
async fn test_take_blobs_by_ids_rejects_deleted_stable_row_id() {
    let (_test_dir, dataset, row_ids) = stable_row_id_blob_dataset_with_deleted_row().await;

    let err = dataset.take_blobs(&row_ids, "blob").await.unwrap_err();

    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("1 of 3 requested row IDs are deleted or unknown")
    );
}

#[tokio::test]
async fn test_read_blobs_by_ids_rejects_deleted_stable_row_id() {
    let (_test_dir, dataset, row_ids) = stable_row_id_blob_dataset_with_deleted_row().await;

    let err = dataset
        .read_blobs("blob")
        .unwrap()
        .with_row_ids(row_ids)
        .execute()
        .await
        .unwrap_err();

    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("1 of 3 requested row IDs are deleted or unknown")
    );
}

#[tokio::test]
async fn test_read_blob_ranges_by_ids_rejects_deleted_stable_row_id() {
    let (_test_dir, dataset, row_ids) = stable_row_id_blob_dataset_with_deleted_row().await;
    let requests = [
        BlobRangeRequest::new(row_ids[0], 0, 2),
        BlobRangeRequest::new(row_ids[1], 0, 2),
        BlobRangeRequest::new(row_ids[2], 2, 2),
    ];

    let err = dataset
        .read_blob_ranges("blob")
        .unwrap()
        .with_row_ids(requests)
        .execute()
        .await
        .unwrap_err();

    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("1 of 3 requested row IDs are deleted or unknown")
    );
}

#[tokio::test]
pub async fn test_take_blob_not_blob_col() {
    let fixture = BlobTestFixture::new().await;

    let err = fixture.dataset.take_blobs(&[0], "filterme").await;

    assert!(matches!(err, Err(Error::InvalidInput { .. })));
    assert!(err.unwrap_err().to_string().contains("not a blob column"));
}

#[tokio::test]
pub async fn test_scan_blobs() {
    let fixture = BlobTestFixture::new().await;

    // By default, scanning a blob column will load descriptions
    let batches = fixture
        .dataset
        .scan()
        .project(&["blobs"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();

    let schema = batches.schema();

    assert!(schema.fields[0].data_type().is_struct());

    let batches = batches.try_collect::<Vec<_>>().await.unwrap();

    assert_eq!(batches.len(), 4);
    for batch in batches.iter() {
        assert_eq!(batch.num_columns(), 1);
        assert!(batch.column(0).data_type().is_struct());
    }

    // Should also be able to scan with filter
    let batches = fixture
        .dataset
        .scan()
        .project(&["blobs"])
        .unwrap()
        .filter("filterme = 30")
        .unwrap()
        .try_into_stream()
        .await
        .unwrap();

    let schema = batches.schema();

    assert!(schema.fields[0].data_type().is_struct());

    let batches = batches.try_collect::<Vec<_>>().await.unwrap();

    assert_eq!(batches.len(), 1);
    for batch in batches.iter() {
        assert_eq!(batch.num_columns(), 1);
        assert!(batch.column(0).data_type().is_struct());
    }
}

/// Fragment takes read Blob v2 columns as the descriptors a scan returns.
#[rstest]
#[tokio::test]
async fn test_fragment_take_blob_v2_descriptors(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    #[values(false, true)] nested: bool,
) {
    // The dataset writer converts the legacy blob marker to Blob v2.
    let blob = Field::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
        BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let payloads: ArrayRef = Arc::new(LargeBinaryArray::from_opt_vec(vec![
        Some(b"first".as_slice()),
        Some(b"deleted".as_slice()),
        None,
        Some(b"".as_slice()),
        Some(b"last".as_slice()),
    ]));
    let (field, values) = if nested {
        let values = StructArray::from(vec![(Arc::new(blob), payloads)]);
        (
            Field::new("outer", values.data_type().clone(), true),
            Arc::new(values) as ArrayRef,
        )
    } else {
        (blob, payloads)
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        field,
    ]));
    let ids = Arc::new(Int32Array::from_iter_values(0..5));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, values]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 1").await.unwrap();

    let scanned = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(scanned.num_rows(), 4);
    let offsets = [3, 0, 1];
    let expected =
        arrow_select::take::take_record_batch(&scanned, &UInt32Array::from(offsets.to_vec()))
            .unwrap();

    let fragment = dataset.get_fragments().pop().unwrap();
    let taken = fragment.take(&offsets, dataset.schema()).await.unwrap();
    assert_eq!(taken.columns(), expected.columns());

    let session = fragment
        .open_session(dataset.schema(), false)
        .await
        .unwrap();
    let taken = session.take(&offsets).await.unwrap();
    assert_eq!(taken.columns(), expected.columns());
}

/// Test that take_blobs_by_indices works correctly with enable_stable_row_ids=true.
///
/// This is a regression test for a bug where take_blobs_by_indices would fail
/// with "index out of bounds" for fragment 1+ when stable row IDs are enabled.
/// The bug was caused by passing row addresses (from row_offsets_to_row_addresses)
/// to blob::take_blobs which expected row IDs. When stable row IDs are enabled,
/// row addresses (fragment_id << 32 | offset) are different from row IDs
/// (sequential integers), causing the row ID index lookup to fail for fragment 1+.
#[tokio::test]
pub async fn test_take_blobs_by_indices_with_stable_row_ids() {
    use crate::dataset::WriteParams;
    use arrow_array::RecordBatchIterator;

    let test_dir = TempStrDir::default();

    // Create test data with blob column
    let data = lance_datagen::gen_batch()
        .col("filterme", array::step::<UInt64Type>())
        .col("blobs", array::blob())
        .into_reader_rows(RowCount::from(6), BatchCount::from(1))
        .map(|batch| Ok(batch.unwrap()))
        .collect::<Result<Vec<_>>>()
        .unwrap();

    // Write with enable_stable_row_ids=true and force multiple fragments
    let write_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_1),
        enable_stable_row_ids: true,
        max_rows_per_file: 3, // Force 2 fragments with 3 rows each
        ..Default::default()
    };

    let reader = RecordBatchIterator::new(data.clone().into_iter().map(Ok), data[0].schema());
    let dataset = Arc::new(
        Dataset::write(reader, &test_dir, Some(write_params))
            .await
            .unwrap(),
    );

    // Verify we have multiple fragments
    let fragments = dataset.fragments();
    assert!(
        fragments.len() >= 2,
        "Expected at least 2 fragments, got {}",
        fragments.len()
    );

    // Test first fragment (indices 0, 1, 2) - this always worked
    let blobs = dataset
        .take_blobs_by_indices(&[0, 1, 2], "blobs")
        .await
        .unwrap();
    assert_eq!(blobs.len(), 3, "First fragment blobs should have 3 items");

    // Verify we can read the blob content
    for blob in &blobs {
        let content = blob.as_ref().unwrap().read().await.unwrap();
        assert!(!content.is_empty(), "Blob content should not be empty");
    }

    // Test second fragment (indices 3, 4, 5) - this was failing before the fix
    let blobs = dataset
        .take_blobs_by_indices(&[3, 4, 5], "blobs")
        .await
        .unwrap();
    assert_eq!(blobs.len(), 3, "Second fragment blobs should have 3 items");

    // Verify we can read the blob content from second fragment
    for blob in &blobs {
        let content = blob.as_ref().unwrap().read().await.unwrap();
        assert!(!content.is_empty(), "Blob content should not be empty");
    }

    // Test mixed indices from both fragments
    let blobs = dataset
        .take_blobs_by_indices(&[1, 4], "blobs")
        .await
        .unwrap();
    assert_eq!(blobs.len(), 2, "Mixed fragment blobs should have 2 items");
}

/// Regression test: scanning the same blob column twice on a single
/// `Dataset` (and therefore a single cache scope) with different
/// `BlobHandling` values must not panic in the structural decoder.
///
/// Background: the page-data cache key previously keyed cached page data
/// only by `column_index`. A blob column has two valid decoder shapes — the
/// descriptor view (`Struct<position, size>`) used when scanning with
/// `BlobHandling::BlobsDescriptions`, and the bytes view (`LargeBinary`)
/// used when scanning with `BlobHandling::AllBinary`. Both views go through
/// the same `StructuralPrimitiveFieldScheduler` but instantiate different
/// page-level schedulers, which cache different concrete `CachedPageData`
/// types under the same column index. When the second view hit the cache
/// populated by the first, it downcast the wrong state type and panicked.
#[tokio::test]
async fn test_blob_cache_key_distinguishes_views() {
    use crate::dataset::WriteParams;
    use arrow_array::RecordBatchIterator;
    use arrow_array::{LargeBinaryArray, UInt64Array};
    use arrow_schema::{Field, Schema};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::datatypes::BlobHandling;

    let test_dir = TempStrDir::default();
    let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("blobs", DataType::LargeBinary, true).with_metadata(blob_meta),
        Field::new("idx", DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"foo".as_slice()),
                Some(b"bar".as_slice()),
                Some(b"baz".as_slice()),
            ])),
            Arc::new(UInt64Array::from(vec![0u64, 1, 2])),
        ],
    )
    .unwrap();

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Open once and reuse the same Dataset (single Session, single cache)
    // across both scans. Reopening would defeat the test.
    let dataset = Arc::new(Dataset::open(test_dir.as_str()).await.unwrap());

    // Pass 1: descriptor view (Struct<position, size>). Default for scan().
    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::BlobsDescriptions);
    let descriptors = scanner
        .project(&["blobs"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(descriptors.column(0).data_type().is_struct());

    let read_payload = || {
        let dataset = dataset.clone();
        async move {
            let mut scanner = dataset.scan();
            scanner.blob_handling(BlobHandling::AllBinary);
            scanner
                .project(&["blobs"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
        }
    };

    // Pass 2: bytes view (LargeBinary). Used by compact_files.
    // Without the fix this used to panic in BlobPageScheduler::load
    // when it downcast the cached BlobDescriptionPageScheduler state.
    let bytes = read_payload().await;
    assert_eq!(bytes.column(0).data_type(), &DataType::LargeBinary);
    let blobs = bytes.column(0).as_binary::<i64>();
    assert_eq!(blobs.value(0), b"foo");
    assert_eq!(blobs.value(1), b"bar");
    assert_eq!(blobs.value(2), b"baz");

    // Pass 3: back to descriptor view to verify both directions are safe.
    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::BlobsDescriptions);
    let descriptors = scanner
        .project(&["blobs"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(descriptors.column(0).data_type().is_struct());

    // Pass 4: repeat the bytes view to exercise the payload cache hit.
    let bytes = read_payload().await;
    let blobs = bytes.column(0).as_binary::<i64>();
    assert_eq!(blobs.value(0), b"foo");
    assert_eq!(blobs.value(1), b"bar");
    assert_eq!(blobs.value(2), b"baz");
}

#[tokio::test]
async fn test_v2_0_legacy_blob_descriptor_projection_and_reads() {
    let test_dir = TempStrDir::default();
    let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("blob", DataType::LargeBinary, true).with_metadata(blob_meta),
    ]));
    let payloads = [
        b"abc".as_slice(),
        b"defgh".as_slice(),
        b"ijklmnop".as_slice(),
    ];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef,
            Arc::new(LargeBinaryArray::from_iter_values(payloads)) as ArrayRef,
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_0),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    for blob_handling in [
        None,
        Some(BlobHandling::BlobsDescriptions),
        Some(BlobHandling::AllDescriptions),
    ] {
        let mut scanner = dataset.scan();
        if let Some(blob_handling) = blob_handling {
            scanner.blob_handling(blob_handling);
        }
        let descriptors = scanner
            .project(&["blob"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let descriptor = descriptors.column(0).as_struct();
        assert_eq!(descriptor.fields().len(), 2);
        assert_eq!(descriptor.fields()[0].name(), "position");
        assert_eq!(descriptor.fields()[1].name(), "size");
        let sizes = descriptor
            .column_by_name("size")
            .unwrap()
            .as_primitive::<UInt64Type>();
        assert_eq!(sizes.values(), &[3, 5, 8]);
    }

    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let bytes = scanner
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let bytes = bytes.column(0).as_binary::<i64>();
    for (idx, expected) in payloads.iter().enumerate() {
        assert_eq!(bytes.value(idx), *expected);
    }

    let blob_files = dataset
        .take_blobs_by_indices(&[0, 1, 2], "blob")
        .await
        .unwrap();
    assert_eq!(blob_files.len(), payloads.len());
    for (blob_file, expected) in blob_files.iter().zip(payloads) {
        assert_eq!(
            blob_file.as_ref().unwrap().read().await.unwrap().as_ref(),
            expected
        );
    }

    let read_blobs = dataset
        .read_blobs("blob")
        .unwrap()
        .with_row_indices(vec![0, 1, 2])
        .execute()
        .await
        .unwrap();
    assert_eq!(read_blobs.len(), payloads.len());
    for (read_blob, expected) in read_blobs.iter().zip(payloads) {
        assert_eq!(read_blob.data.as_deref(), Some(expected));
    }
}

#[rstest]
#[tokio::test]
async fn test_legacy_blob_null_filters(
    #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1)] version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();
    let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("blob", DataType::LargeBinary, true).with_metadata(blob_meta),
    ]));
    let payloads = [None, Some(b"".as_slice()), Some(b"abc".as_slice()), None];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])) as ArrayRef,
            Arc::new(LargeBinaryArray::from(payloads.to_vec())) as ArrayRef,
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let ids = |batch: RecordBatch| batch["id"].as_primitive::<Int32Type>().values().to_vec();

    // A null blob is null in its description, as it is in the written data.
    let descriptions = dataset
        .scan()
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let nulls = (0..payloads.len())
        .map(|row| descriptions["blob"].is_null(row))
        .collect::<Vec<_>>();
    assert_eq!(nulls, vec![true, false, false, true]);

    assert_eq!(
        dataset
            .count_rows(Some("blob IS NULL".to_string()))
            .await
            .unwrap(),
        2
    );
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .filter("blob IS NOT NULL")
        .unwrap();
    assert_eq!(ids(scanner.try_into_batch().await.unwrap()), vec![1, 2]);

    // Reads of null and empty blobs are unchanged.
    let blob_files = Arc::new(dataset.clone())
        .take_blobs_by_indices(&[0, 1, 2, 3], "blob")
        .await
        .unwrap();
    let mut read = Vec::new();
    for blob_file in &blob_files {
        read.push(match blob_file {
            Some(blob_file) => Some(blob_file.read().await.unwrap().to_vec()),
            None => None,
        });
    }
    assert_eq!(
        read,
        payloads
            .iter()
            .map(|payload| payload.map(<[u8]>::to_vec))
            .collect::<Vec<_>>()
    );

    // Deleting the rows that hold a blob keeps the rows whose blob is null.
    dataset.delete("blob IS NOT NULL").await.unwrap();
    let remaining = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(ids(remaining), vec![0, 3]);
}

#[rstest]
#[case::v20("v8.0.0/blobs/v2.0.lance", 1)]
#[case::v21("v8.0.0/blobs/v2.1.lance", 1)]
#[case::multiple_fragments("v12.0.0/blobs/legacy_fragment.lance", 2)]
#[tokio::test]
async fn test_released_legacy_blob_reads_from_shallow_clone(
    #[case] fixture: &str,
    #[case] num_fragments: usize,
) {
    let source_dir = crate::utils::test::copy_test_data_to_tmp(fixture).unwrap();
    let source_uri = source_dir.path_str();
    let clone_dir = TempStrDir::default();
    let mut source = Dataset::open(&source_uri).await.unwrap();
    let source_base = source.uri().to_string();
    source
        .shallow_clone(&clone_dir, source.version_id(), None)
        .await
        .unwrap();
    drop(source);
    assert!(
        !std::path::Path::new(clone_dir.as_str())
            .join("data")
            .exists()
    );

    let payloads = [
        Some(b"legacy bytes".as_slice()),
        None,
        Some(b"".as_slice()),
        Some(b"fragment bytes".as_slice()),
        None,
        Some(b"".as_slice()),
    ];
    let expected = &payloads[..3 * num_fragments];
    // Select across fragments in reverse order, including a duplicate payload.
    let indices = (0..expected.len() as u64)
        .rev()
        .chain([0])
        .collect::<Vec<_>>();
    for uri in [source_uri.as_str(), clone_dir.as_str()] {
        // Distinct base settings let us check which store performs payload I/O.
        let dataset = Arc::new(
            DatasetBuilder::from_uri(uri)
                .with_base_store_params(
                    &source_base,
                    StorageParams {
                        block_size: Some(512),
                        ..Default::default()
                    },
                )
                .load()
                .await
                .unwrap(),
        );
        assert_eq!(dataset.get_fragments().len(), num_fragments);
        assert!(!dataset.schema().field("blob").unwrap().is_blob_v2());
        let scalars = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            scalars["id"].as_primitive::<UInt32Type>().values(),
            &(0..expected.len() as u32).collect::<Vec<_>>()
        );

        let files = dataset
            .take_blobs_by_indices(&indices, "blob")
            .await
            .unwrap();
        let base_id = dataset.get_fragments()[0].metadata().files[0].base_id;
        let store = dataset.storage(base_id).await.unwrap();
        if base_id.is_some() {
            assert_eq!(store.block_size(), 512);
        }
        let _ = store.io_stats_incremental();
        assert_eq!(files.len(), indices.len());
        for (file, &index) in files.iter().zip(&indices) {
            match (file, expected[index as usize]) {
                (Some(file), Some(payload)) => {
                    assert_eq!(file.base_id(), base_id);
                    assert_eq!(file.read().await.unwrap().as_ref(), payload);
                }
                (None, None) => {}
                _ => panic!("blob nullability changed at row {index}"),
            }
        }
        assert!(store.io_stats_incremental().read_iops > 0);

        let blobs = dataset
            .read_blobs("blob")
            .unwrap()
            .with_row_indices(indices.clone())
            .execute()
            .await
            .unwrap();
        assert_eq!(blobs.len(), indices.len());
        for (blob, &index) in blobs.iter().zip(&indices) {
            assert_eq!(blob.data.as_deref(), expected[index as usize]);
        }
        let ranges = dataset
            .read_blob_ranges("blob")
            .unwrap()
            .with_row_indices(vec![BlobRangeRequest::new(0, 1, 3)])
            .execute()
            .await
            .unwrap();
        assert_eq!(ranges[0].data.as_deref(), Some(&b"ega"[..]));
    }
}

#[rstest]
#[case::v20("v2.0.lance")]
#[case::v21("v2.1.lance")]
#[tokio::test]
async fn test_legacy_blob_append_without_metadata(#[case] fixture: &str) {
    let test_dir =
        crate::utils::test::copy_test_data_to_tmp(&format!("v8.0.0/blobs/{fixture}")).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("blob", DataType::LargeBinary, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![3])),
            Arc::new(LargeBinaryArray::from(vec![Some(b"appended".as_slice())])),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &test_dir.path_str(),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );
    let handles = dataset.take_blobs_by_indices(&[3], "blob").await.unwrap();
    assert_eq!(
        handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"appended"
    );
    assert!(!dataset.schema().field("blob").unwrap().is_blob_v2());
}

#[rstest]
#[case::v20_bytes("v2.0.lance", false)]
#[case::v20_struct("v2.0.lance", true)]
#[case::v21_bytes("v2.1.lance", false)]
#[case::v21_struct("v2.1.lance", true)]
#[tokio::test]
async fn test_mixed_blob_versions(#[case] fixture: &str, #[case] struct_input: bool) {
    let test_dir =
        crate::utils::test::copy_test_data_to_tmp(&format!("v8.0.0/blobs/{fixture}")).unwrap();
    let dir = test_dir.path_str();
    let dataset = Dataset::open(&dir).await.unwrap();
    let schema = Arc::new(Schema::from(dataset.schema()));
    let id_field = schema.field_with_name("id").unwrap().clone();
    let legacy_field = schema.field_with_name("blob").unwrap();
    let old_values = [Some(b"legacy bytes".as_slice()), None, Some(b"".as_slice())];
    let old_snapshot = dataset.version_id();
    let default_file_version = dataset.manifest.data_storage_format.clone();
    let legacy_descriptors = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        legacy_descriptors["blob"].as_struct().fields(),
        &*lance_core::datatypes::BLOB_DESC_FIELDS
    );
    let field_id = dataset.schema().field("blob").unwrap().id;
    let old_fragment = dataset.manifest.fragments[0].clone();
    let old_path = std::path::Path::new(dir.as_str())
        .join("data")
        .join(&old_fragment.files[0].path);
    let old_file_bytes = std::fs::read(&old_path).unwrap();

    let new_values = [
        Some(b"packed!!".as_slice()),
        Some(b"dedicated blob bytes".as_slice()),
        None,
        Some(b"".as_slice()),
    ];
    let batch = if struct_input {
        let mut builder = BlobArrayBuilder::new(new_values.len());
        for value in new_values {
            match value {
                Some(bytes) => builder.push_bytes(bytes).unwrap(),
                None => builder.push_null().unwrap(),
            }
        }
        let mut field = lance_core::datatypes::Field::try_from(legacy_field).unwrap();
        field.promote_blob_v2().unwrap();
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![id_field, Field::from(&field)])),
            vec![
                Arc::new(UInt32Array::from(vec![3, 4, 5, 6])),
                builder.finish().unwrap(),
            ],
        )
        .unwrap()
    } else {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![3, 4, 5, 6])),
                Arc::new(LargeBinaryArray::from(new_values.to_vec())),
            ],
        )
        .unwrap()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut dataset = Dataset::open(&dir).await.unwrap();
    assert_eq!(dataset.schema().field("blob").unwrap().id, field_id);
    assert_eq!(dataset.manifest.fragments[0], old_fragment);
    assert_eq!(std::fs::read(&old_path).unwrap(), old_file_bytes);
    assert_eq!(dataset.manifest.fragments.len(), 2);
    dataset.validate().await.unwrap();
    // The table default remains the original version. A subsequent byte append
    // must preserve the promoted schema while writing another legacy file.
    let legacy_again = Some(b"legacy again".as_slice());
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![7])),
            Arc::new(LargeBinaryArray::from(vec![legacy_again])),
        ],
    )
    .unwrap();
    dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.schema().field("blob").unwrap().is_blob_v2());
    assert_eq!(dataset.schema().field("blob").unwrap().id, field_id);
    assert_eq!(dataset.manifest.fragments.len(), 3);
    dataset.validate().await.unwrap();
    let expected = old_values
        .into_iter()
        .chain(new_values)
        .chain([legacy_again])
        .collect::<Vec<_>>();

    // Compaction must not silently upgrade the table's default file version.
    let mixed_snapshot = dataset.version_id();
    let error = crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 100,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("Blob v2 requires file version >= 2.2")
    );
    dataset = Dataset::open(&dir).await.unwrap();
    assert_eq!(dataset.version_id(), mixed_snapshot);
    assert_eq!(dataset.manifest.fragments.len(), 3);

    for compact in [false, true] {
        if compact {
            crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 100,
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(dataset.manifest.fragments.len(), 1);
            dataset = Dataset::open(&dir).await.unwrap();
        }
        assert_eq!(dataset.manifest.data_storage_format, default_file_version);
        let dataset = Arc::new(dataset.clone());
        let descriptors = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            descriptors["blob"].as_struct().fields(),
            &*lance_core::datatypes::BLOB_V2_DESC_FIELDS
        );
        for fragment in dataset.get_fragments() {
            let batch = fragment.scan().try_into_batch().await.unwrap();
            assert_eq!(batch.schema(), descriptors.schema());
        }
        let mut scanner = dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            batch["blob"].as_binary::<i64>().iter().collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            batch["id"]
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values(),
            &[0, 1, 2, 3, 4, 5, 6, 7]
        );
        let indices = [4, 0, 6, 1, 3, 2, 5, 7];
        let handles = dataset
            .take_blobs_by_indices(&indices, "blob")
            .await
            .unwrap();
        for (index, handle) in indices.into_iter().zip(handles) {
            match (expected[index as usize], handle) {
                (Some(bytes), Some(handle)) => {
                    assert_eq!(handle.read().await.unwrap().as_ref(), bytes)
                }
                (None, None) => {}
                _ => panic!("blob nullability changed at row {index}"),
            }
        }
        let ranges = dataset
            .read_blob_ranges("blob")
            .unwrap()
            .with_row_indices(vec![
                BlobRangeRequest::new(4, 1, 3),
                BlobRangeRequest::new(0, 1, 3),
            ])
            .execute()
            .await
            .unwrap();
        assert_eq!(ranges[0].data.as_deref(), Some(&b"edi"[..]));
        assert_eq!(ranges[1].data.as_deref(), Some(&b"ega"[..]));
    }
    let historical = Arc::new(dataset.checkout_version(old_snapshot).await.unwrap());
    assert!(!historical.schema().field("blob").unwrap().is_blob_v2());
    assert_eq!(
        historical.scan().try_into_batch().await.unwrap(),
        legacy_descriptors
    );
    let handles = historical
        .take_blobs_by_indices(&[0, 1, 2], "blob")
        .await
        .unwrap();
    assert_eq!(
        handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"legacy bytes"
    );
    assert!(handles[1].is_none());
    assert_eq!(handles[2].as_ref().unwrap().size(), 0);
    assert_eq!(std::fs::read(&old_path).unwrap(), old_file_bytes);
}

#[tokio::test]
async fn test_released_legacy_blob_fragment_reads_after_promotion() {
    // 12.0.0 appended a 2.2 fragment that keeps the legacy layout, and read it back.
    let test_dir =
        crate::utils::test::copy_test_data_to_tmp("v12.0.0/blobs/legacy_fragment.lance").unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let released_version = dataset.version_id();
    assert!(!dataset.schema().field("blob").unwrap().is_blob_v2());
    // A commit that keeps the 2.2 file promotes the column.
    dataset.delete("id = 1").await.unwrap();
    assert!(dataset.schema().field("blob").unwrap().is_blob_v2());
    assert_eq!(dataset.referenced_blob_object_bytes().await.unwrap(), 0);
    let expected = [
        Some(b"legacy bytes".as_slice()),
        Some(b"".as_slice()),
        Some(b"fragment bytes".as_slice()),
        None,
        Some(b"".as_slice()),
    ];

    for compact in [false, true] {
        if compact {
            crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 100,
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(dataset.manifest.fragments.len(), 1);
        }
        let dataset = Arc::new(dataset.clone());
        let descriptors = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            descriptors["blob"].as_struct().fields(),
            &*lance_core::datatypes::BLOB_V2_DESC_FIELDS
        );
        let mut scanner = dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            batch["blob"].as_binary::<i64>().iter().collect::<Vec<_>>(),
            expected
        );
        let handles = dataset.take_blobs_by_indices(&[2], "blob").await.unwrap();
        assert_eq!(
            handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"fragment bytes"
        );
        let ranges = dataset
            .read_blob_ranges("blob")
            .unwrap()
            .with_row_indices(vec![BlobRangeRequest::new(2, 1, 3)])
            .execute()
            .await
            .unwrap();
        assert_eq!(ranges[0].data.as_deref(), Some(&b"rag"[..]));
    }
    // The released version keeps its legacy schema.
    let released = Arc::new(dataset.checkout_version(released_version).await.unwrap());
    assert!(!released.schema().field("blob").unwrap().is_blob_v2());
    assert_eq!(released.referenced_blob_object_bytes().await.unwrap(), 0);
    let handles = released.take_blobs_by_indices(&[3], "blob").await.unwrap();
    assert_eq!(
        handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"fragment bytes"
    );
}

fn prepend_int_columns(batch: RecordBatch, count: usize) -> RecordBatch {
    let schema = batch.schema();
    let fields = (0..count)
        .map(|index| {
            Arc::new(Field::new(
                format!("padding_{index}"),
                DataType::Int32,
                false,
            ))
        })
        .chain(schema.fields().iter().cloned())
        .collect::<Vec<_>>();
    let values = Arc::new(Int32Array::from(vec![42; batch.num_rows()])) as ArrayRef;
    let mut columns = vec![values; count];
    columns.extend_from_slice(batch.columns());
    RecordBatch::try_new(
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        columns,
    )
    .unwrap()
}

#[tokio::test]
async fn test_read_legacy_and_v2_blob_layouts_from_one_file() {
    // A 2.2 data file can keep a legacy blob next to a Blob v2 column. The
    // table has promoted both, including the legacy blob under a struct.
    const NUM_PADDING_COLUMNS: usize = 48;
    let test_dir = TempStrDir::default();
    let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
    let legacy_field = Field::new("legacy", DataType::LargeBinary, true).with_metadata(blob_meta);
    let info_fields = arrow_schema::Fields::from(vec![legacy_field]);
    let info_field = Field::new("info", DataType::Struct(info_fields.clone()), false);
    let info = |values: LargeBinaryArray| -> ArrayRef {
        Arc::new(StructArray::new(
            info_fields.clone(),
            vec![Arc::new(values)],
            None,
        ))
    };
    let packed = |right: Field| -> (Field, ArrayRef) {
        let children =
            arrow_schema::Fields::from(vec![Field::new("left", DataType::Int32, false), right]);
        let array = StructArray::new(
            children.clone(),
            vec![
                Arc::new(Int32Array::from(vec![17])),
                Arc::new(Int32Array::from(vec![93])),
            ],
            None,
        );
        let field =
            Field::new("packed", DataType::Struct(children), false).with_metadata(HashMap::from([
                (PACKED_STRUCT_META_KEY.to_string(), "true".to_string()),
            ]));
        (field, Arc::new(array))
    };
    let stored_right = Field::new("right", DataType::Int32, false);
    let (packed_field, packed_array) = packed(
        stored_right
            .clone()
            .with_nullable(true)
            .with_metadata(HashMap::from([(
                "description".into(),
                "Right value".into(),
            )])),
    );
    let schema = Arc::new(Schema::new(vec![
        info_field.clone(),
        blob_field("blob", true),
        packed_field,
    ]));
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_null().unwrap();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            info(LargeBinaryArray::from(vec![None::<&[u8]>])),
            blobs.finish().unwrap(),
            packed_array,
        ],
    )
    .unwrap();
    let batch = prepend_int_columns(batch, NUM_PADDING_COLUMNS);
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(dataset.schema().field("info.legacy").unwrap().is_blob_v2());

    let mut prepared = BlobDescriptorArrayBuilder::new("blob");
    prepared.push_inline(b"v2 bytes".as_slice()).unwrap();
    let (prepared_field, prepared_array) = prepared.finish().unwrap().into_parts();
    let (packed_field, packed_array) = packed(stored_right);
    let file_schema = Arc::new(Schema::new(vec![info_field, prepared_field, packed_field]));
    let batch = RecordBatch::try_new(
        file_schema,
        vec![
            info(LargeBinaryArray::from(vec![b"legacy bytes".as_slice()])),
            prepared_array,
            packed_array,
        ],
    )
    .unwrap();
    let batch = prepend_int_columns(batch, NUM_PADDING_COLUMNS);
    let data_file_name = format!("{}.lance", Uuid::new_v4());
    let object_writer = dataset
        .table_state
        .storage
        .create(&dataset.data_dir().join(data_file_name.as_str()))
        .await
        .unwrap();
    let mut file_writer = lance_file::versions::v2_2::create_writer(
        object_writer,
        crate::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    file_writer.write_batch(&batch).await.unwrap();
    file_writer.finish().await.unwrap();
    let data_file = dataset
        .create_data_file(&data_file_name, None)
        .await
        .unwrap();
    let persisted_schema = crate::utils::test::data_file_schema(&dataset, &data_file_name).await;
    let stored_right = persisted_schema.field("packed.right").unwrap();
    let requested_right = dataset.schema().field("packed.right").unwrap();
    assert!(!stored_right.nullable && requested_right.nullable);
    assert_ne!(stored_right.metadata, requested_right.metadata);

    let replacement = Transaction::new(
        dataset.manifest.version,
        Operation::DataReplacement {
            replacements: vec![DataReplacementGroup(0, data_file)],
            data_change: true,
        },
        None,
    );
    let mut dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(replacement)
        .await
        .unwrap();
    dataset.drop_columns(&["padding_1"]).await.unwrap();

    // Keep the optimistic tail inside the offsets table so every selected
    // ColumnMetadata is fetched explicitly. Read the expected ranges from disk.
    let dataset = Arc::new(
        DatasetBuilder::from_uri(&test_dir)
            .with_block_size(256)
            .load()
            .await
            .unwrap(),
    );
    let data_file_path = dataset.data_dir().join(data_file_name.as_str());
    let file_bytes = std::fs::read(
        std::path::Path::new(test_dir.as_ref())
            .join("data")
            .join(&data_file_name),
    )
    .unwrap();
    let metadata_region = super::dataset_common::column_metadata_region(&file_bytes);
    let offsets_start = metadata_region.end;
    let metadata_range = |column_index: usize| {
        let offset = offsets_start as usize + column_index * 16;
        let start = LittleEndian::read_u64(&file_bytes[offset..]);
        let length = LittleEndian::read_u64(&file_bytes[offset + 8..]);
        start..start + length
    };
    let metadata_reads = || {
        dataset
            .table_state
            .storage
            .io_stats_incremental()
            .requests
            .into_iter()
            .filter(|request| request.path == data_file_path)
            .filter_map(|request| request.range)
            .filter(|range| range.start < metadata_region.end && range.end > metadata_region.start)
            .collect::<Vec<_>>()
    };

    // Populate the same session's manifest-schema index before an opaque
    // projection needs the stored schema, including the dropped column's slot.
    let scalar = dataset
        .scan()
        .project(&["padding_0"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(scalar["padding_0"].as_primitive::<Int32Type>().value(0), 42);
    assert_eq!(metadata_reads(), [metadata_range(0)]);

    let handles = dataset
        .take_blobs_by_indices(&[0], "info.legacy")
        .await
        .unwrap();
    assert_eq!(metadata_reads(), [metadata_range(NUM_PADDING_COLUMNS)]);
    assert_eq!(
        handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"legacy bytes"
    );

    let mut projection = dataset.schema().project(&["blob"]).unwrap();
    projection.fields[0].unload();
    let fragment = dataset.get_fragment(0).unwrap();
    let _reader = fragment
        .open(&projection, FragReadConfig::default())
        .await
        .unwrap();
    assert_eq!(metadata_reads(), [metadata_range(NUM_PADDING_COLUMNS + 1)]);

    let handles = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert!(
        metadata_reads().is_empty(),
        "classification and decoding must share column metadata"
    );
    assert_eq!(
        handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"v2 bytes"
    );

    let descriptors = dataset
        .scan()
        .project(&["padding_0", "blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        descriptors["padding_0"]
            .as_primitive::<Int32Type>()
            .value(0),
        42
    );
    assert_eq!(descriptor_sizes(descriptors["blob"].as_struct()), [Some(8)]);
    assert!(metadata_reads().is_empty());

    // Scan a child of a packed struct through the dataset. The table's right
    // field is nullable and annotated, while the replacement file's is required.
    let projection = dataset.schema().project(&["packed.right"]).unwrap();
    let output = dataset
        .scan()
        .project_with_schema(&projection)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let packed = output["packed"].as_struct();
    assert_eq!(packed.column_names(), ["right"]);
    assert_eq!(packed.column(0).as_primitive::<Int32Type>().value(0), 93);
    assert_eq!(metadata_reads(), [metadata_range(NUM_PADDING_COLUMNS + 2)]);

    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let batch = scanner.try_into_batch().await.unwrap();
    let legacy = batch["info"].as_struct().column_by_name("legacy").unwrap();
    assert_eq!(legacy.as_binary::<i64>().value(0), b"legacy bytes");
    assert_eq!(batch["blob"].as_binary::<i64>().value(0), b"v2 bytes");
}

#[tokio::test]
async fn test_write_and_take_blobs_with_blob_descriptor_array_builder() {
    let test_dir = TempStrDir::default();

    // Build a blob column with the new BlobArrayBuilder
    let mut blob_builder = BlobArrayBuilder::new(2);
    blob_builder.push_bytes(b"hello").unwrap();
    blob_builder.push_bytes(b"world").unwrap();
    let blob_array: arrow_array::ArrayRef = blob_builder.finish().unwrap();

    let id_array: arrow_array::ArrayRef = Arc::new(UInt32Array::from(vec![0, 1]));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        blob_field("blob", true),
    ]));

    let batch = RecordBatch::try_new(schema.clone(), vec![id_array, blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema.clone());

    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let dataset = Arc::new(
        Dataset::write(reader, &test_dir, Some(params))
            .await
            .unwrap(),
    );

    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();

    assert_eq!(blobs.len(), 2);
    let first = blobs[0].as_ref().unwrap().read().await.unwrap();
    let second = blobs[1].as_ref().unwrap().read().await.unwrap();
    assert_eq!(first.as_ref(), b"hello");
    assert_eq!(second.as_ref(), b"world");
}

#[tokio::test]
async fn test_write_prepared_blob_column_normalizes_schema() {
    let test_dir = TempStrDir::default();
    let mut prepared_writer = BlobDescriptorArrayBuilder::new("blob");
    prepared_writer
        .push_inline(Bytes::from_static(b"prepared-inline"))
        .unwrap();
    let (prepared_field, prepared_array) = prepared_writer.finish().unwrap().into_parts();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        prepared_field,
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![0])) as ArrayRef,
            prepared_array,
        ],
    )
    .unwrap();

    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let dataset_schema = Schema::from(dataset.schema());
    let blob_field = dataset_schema.field_with_name("blob").unwrap();
    let DataType::Struct(fields) = blob_field.data_type() else {
        panic!("expected blob field to be a struct");
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].name(), "data");
    assert_eq!(fields[1].name(), "uri");

    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(blobs.len(), 1);
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"prepared-inline"
    );
}

#[tokio::test]
async fn test_data_replacement_uses_blob_descriptor_array_builder_prepared_packed_blob_column() {
    let test_dir = TempStrDir::default();
    let logical_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        blob_field("blob", true),
    ]));
    let mut initial_builder = BlobArrayBuilder::new(1);
    initial_builder.push_bytes(b"initial").unwrap();
    let initial_batch = RecordBatch::try_new(
        logical_schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![0])) as ArrayRef,
            initial_builder.finish().unwrap(),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial_batch)], logical_schema.clone()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let file_id = Uuid::new_v4().to_string();
    let data_file_name = format!("{file_id}.lance");
    let data_file_path = dataset.data_dir().join(data_file_name.as_str());
    let blob_id = 1;
    let packed_path = blob_path(&dataset.data_dir(), &file_id, blob_id);
    let mut blob_writer = BlobDescriptorArrayBuilder::new("blob");
    let mut packed = PackedBlobWriter::try_new(
        dataset.table_state.storage.as_ref().clone(),
        data_file_path.clone(),
        blob_id,
    )
    .await
    .unwrap();
    assert_eq!(packed.path(), &packed_path);
    packed.write_blob(b"prepared-packed").await.unwrap();
    blob_writer.extend(packed.finish().await.unwrap()).unwrap();
    let prepared_field = blob_writer.field().clone();
    let prepared_array = blob_writer.finish().unwrap().into_parts().1;
    let append_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        prepared_field,
    ]));
    let replacement_batch = RecordBatch::try_new(
        append_schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![1])) as ArrayRef,
            prepared_array,
        ],
    )
    .unwrap();

    let object_writer = dataset
        .table_state
        .storage
        .create(&data_file_path)
        .await
        .unwrap();
    let mut file_writer = lance_file::versions::v2_2::create_writer(
        object_writer,
        crate::datatypes::Schema::try_from(append_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    file_writer.write_batch(&replacement_batch).await.unwrap();
    file_writer.finish().await.unwrap();

    let data_file = dataset
        .create_data_file(&data_file_name, None)
        .await
        .unwrap();
    let transaction = Transaction {
        read_version: dataset.manifest.version,
        uuid: Uuid::new_v4().hyphenated().to_string(),
        operation: Operation::DataReplacement {
            replacements: vec![DataReplacementGroup(0, data_file)],
            data_change: true,
        },
        tag: None,
        transaction_properties: None,
    };
    let dataset = Arc::new(
        CommitBuilder::new(dataset)
            .execute(transaction)
            .await
            .unwrap(),
    );

    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(blobs.len(), 1);
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.read().await.unwrap().as_ref(), b"prepared-packed");
    assert_eq!(blob.kind(), BlobKind::Packed);
}

#[tokio::test]
async fn test_append_uses_blob_descriptor_array_builder_prepared_blob_column() {
    let test_dir = TempStrDir::default();
    let logical_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        blob_field("blob", true),
    ]));
    let mut initial_builder = BlobArrayBuilder::new(1);
    initial_builder.push_bytes(b"initial").unwrap();
    let initial_batch = RecordBatch::try_new(
        logical_schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![0])) as ArrayRef,
            initial_builder.finish().unwrap(),
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial_batch)], logical_schema.clone()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let mut blob_writer = BlobDescriptorArrayBuilder::new("blob");
    blob_writer
        .push_inline(Bytes::from_static(b"append"))
        .unwrap();
    let prepared_column = blob_writer.finish().unwrap();
    let (prepared_field, prepared_array) = prepared_column.into_parts();
    let append_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        prepared_field,
    ]));
    let append_batch = RecordBatch::try_new(
        append_schema.clone(),
        vec![
            Arc::new(UInt32Array::from(vec![1])) as ArrayRef,
            prepared_array,
        ],
    )
    .unwrap();

    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(append_batch)], append_schema),
            dataset,
            Some(WriteParams {
                mode: WriteMode::Append,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let ids = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let id_values = ids.column(0).as_primitive::<UInt32Type>();
    assert_eq!(id_values.values(), &[0, 1]);

    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(blobs.len(), 2);
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"initial"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"append"
    );
}

#[tokio::test]
async fn test_data_replacement_uses_blob_descriptor_array_builder_prepared_nested_blob_column() {
    let test_dir = TempStrDir::default();
    let mut initial_builder = BlobArrayBuilder::new(1);
    initial_builder.push_bytes(b"initial").unwrap();
    let (logical_schema, initial_batch) = nested_blob_v2_batch(initial_builder.finish().unwrap());
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial_batch)], logical_schema.clone()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let file_id = Uuid::new_v4().to_string();
    let data_file_name = format!("{file_id}.lance");
    let data_file_path = dataset.data_dir().join(data_file_name.as_str());
    let blob_id = 1;
    let mut blob_writer = BlobDescriptorArrayBuilder::new("blob");
    let mut packed = PackedBlobWriter::try_new(
        dataset.table_state.storage.as_ref().clone(),
        data_file_path.clone(),
        blob_id,
    )
    .await
    .unwrap();
    packed.write_blob(b"nested-replacement").await.unwrap();
    blob_writer.extend(packed.finish().await.unwrap()).unwrap();
    let prepared_column = blob_writer.finish().unwrap();
    let (prepared_field, prepared_array) = prepared_column.into_parts();

    let info_fields = vec![Field::new("name", DataType::Utf8, false), prepared_field];
    let info_array = Arc::new(
        StructArray::try_new(
            info_fields.clone().into(),
            vec![
                Arc::new(StringArray::from(vec!["replacement"])) as ArrayRef,
                prepared_array,
            ],
            None,
        )
        .unwrap(),
    ) as ArrayRef;
    let replacement_schema = Arc::new(Schema::new(vec![Field::new(
        "info",
        DataType::Struct(info_fields.into()),
        true,
    )]));
    let replacement_batch =
        RecordBatch::try_new(replacement_schema.clone(), vec![info_array]).unwrap();

    let object_writer = dataset
        .table_state
        .storage
        .create(&data_file_path)
        .await
        .unwrap();
    let mut file_writer = lance_file::versions::v2_2::create_writer(
        object_writer,
        crate::datatypes::Schema::try_from(replacement_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    file_writer.write_batch(&replacement_batch).await.unwrap();
    file_writer.finish().await.unwrap();

    let data_file = dataset
        .create_data_file(&data_file_name, None)
        .await
        .unwrap();
    let transaction = Transaction {
        read_version: dataset.manifest.version,
        uuid: Uuid::new_v4().hyphenated().to_string(),
        operation: Operation::DataReplacement {
            replacements: vec![DataReplacementGroup(0, data_file)],
            data_change: true,
        },
        tag: None,
        transaction_properties: None,
    };
    let dataset = Arc::new(
        CommitBuilder::new(dataset)
            .execute(transaction)
            .await
            .unwrap(),
    );

    let blobs = dataset
        .take_blobs_by_indices(&[0], "info.blob")
        .await
        .unwrap();
    assert_eq!(blobs.len(), 1);
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"nested-replacement"
    );
    assert_eq!(blobs[0].as_ref().unwrap().kind(), BlobKind::Packed);
}

#[tokio::test]
async fn test_create_data_file_skips_blob_orphans_with_top_level_name_collision() {
    let test_dir = TempStrDir::default();
    let mut initial_builder = BlobArrayBuilder::new(1);
    initial_builder.push_bytes(b"initial").unwrap();
    let (_, initial_info_batch) = nested_blob_v2_batch(initial_builder.finish().unwrap());
    let info_field = initial_info_batch.schema().field(0).as_ref().clone();
    let logical_schema = Arc::new(Schema::new(vec![
        info_field,
        Field::new("kind", DataType::UInt8, false),
    ]));
    let initial_batch = RecordBatch::try_new(
        logical_schema.clone(),
        vec![
            initial_info_batch.column(0).clone(),
            Arc::new(UInt8Array::from(vec![7])) as ArrayRef,
        ],
    )
    .unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(initial_batch)], logical_schema.clone()),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let file_id = Uuid::new_v4().to_string();
    let data_file_name = format!("{file_id}.lance");
    let data_file_path = dataset.data_dir().join(data_file_name.as_str());
    let mut blob_writer = BlobDescriptorArrayBuilder::new("blob");
    blob_writer
        .push_inline(Bytes::from_static(b"replacement"))
        .unwrap();
    let prepared_column = blob_writer.finish().unwrap();
    let (prepared_field, prepared_array) = prepared_column.into_parts();

    let info_fields = vec![Field::new("name", DataType::Utf8, false), prepared_field];
    let info_array = Arc::new(
        StructArray::try_new(
            info_fields.clone().into(),
            vec![
                Arc::new(StringArray::from(vec!["replacement"])) as ArrayRef,
                prepared_array,
            ],
            None,
        )
        .unwrap(),
    ) as ArrayRef;
    let replacement_schema = Arc::new(Schema::new(vec![Field::new(
        "info",
        DataType::Struct(info_fields.into()),
        true,
    )]));
    let replacement_batch =
        RecordBatch::try_new(replacement_schema.clone(), vec![info_array]).unwrap();

    let object_writer = dataset
        .table_state
        .storage
        .create(&data_file_path)
        .await
        .unwrap();
    let mut file_writer = lance_file::versions::v2_2::create_writer(
        object_writer,
        crate::datatypes::Schema::try_from(replacement_schema.as_ref()).unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    file_writer.write_batch(&replacement_batch).await.unwrap();
    file_writer.finish().await.unwrap();

    let data_file = dataset
        .create_data_file(&data_file_name, None)
        .await
        .unwrap();

    assert_eq!(data_file.fields.len(), 2);
    assert_eq!(data_file.column_indices.as_ref(), &[0, 1]);
}

#[rstest]
#[tokio::test]
async fn test_write_and_scan_struct_nested_list_blob_v2(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    let test_dir = TempStrDir::default();

    let mut blob_builder = BlobArrayBuilder::new(2);
    blob_builder.push_bytes(b"nested").unwrap();
    blob_builder.push_null().unwrap();
    let blob_values = blob_builder.finish().unwrap();

    let item_field = Arc::new(blob_field("item", true));
    let list_field = Field::new("blobs", DataType::List(item_field.clone()), true);
    let list_array: ArrayRef = Arc::new(
        arrow_array::ListArray::try_new(
            item_field,
            arrow_buffer::OffsetBuffer::new(arrow_buffer::ScalarBuffer::from(vec![0i32, 2, 2])),
            blob_values,
            None,
        )
        .unwrap(),
    );
    let info_fields = vec![Field::new("name", DataType::Utf8, false), list_field];
    let info_array: ArrayRef = Arc::new(
        StructArray::try_new(
            info_fields.clone().into(),
            vec![
                Arc::new(StringArray::from(vec!["row-0", "row-1"])) as ArrayRef,
                list_array,
            ],
            None,
        )
        .unwrap(),
    );

    let schema = Arc::new(Schema::new(vec![Field::new(
        "info",
        DataType::Struct(info_fields.into()),
        true,
    )]));
    let batch = RecordBatch::try_new(schema, vec![info_array]).unwrap();
    // Keep the two selected leaves under `info` below the indexed metadata threshold.
    let batch = prepend_int_columns(batch, 8);
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);

    let dataset = Arc::new(
        Dataset::write(
            reader,
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let descriptions = dataset
        .scan()
        .project(&["info"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let info = descriptions.column(0).as_struct();
    assert_eq!(
        info.column_by_name("name")
            .unwrap()
            .as_string::<i32>()
            .value(0),
        "row-0"
    );
    let lists = info.column_by_name("blobs").unwrap().as_list::<i32>();
    assert_eq!(lists.offsets().inner().as_ref(), &[0, 2, 2]);
    let DataType::List(descriptor_field) = lists.data_type() else {
        panic!("unexpected nested list type: {}", lists.data_type());
    };
    assert!(matches!(descriptor_field.data_type(), DataType::Struct(_)));
    assert!(!descriptor_field.metadata().contains_key(ARROW_EXT_NAME_KEY));
    let descriptors = lists.values().as_struct();
    assert_eq!(descriptors.fields().len(), 5);
    assert!(descriptors.is_valid(0));
    assert!(descriptors.is_null(1));

    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let bytes = scanner
        .project(&["info"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let info = bytes.column(0).as_struct();
    let lists = info.column_by_name("blobs").unwrap().as_list::<i32>();
    assert_eq!(lists.offsets().inner().as_ref(), &[0, 2, 2]);
    let DataType::List(value_field) = lists.data_type() else {
        panic!("unexpected nested list type: {}", lists.data_type());
    };
    assert_eq!(value_field.data_type(), &DataType::LargeBinary);
    assert!(!value_field.metadata().contains_key(ARROW_EXT_NAME_KEY));
    let values = lists.values().as_binary::<i64>();
    assert_eq!(values.value(0), b"nested");
    assert!(values.is_null(1));
}

fn blob_list_batch(payload: &[u8], item: Field) -> RecordBatch {
    fn list<O: OffsetSizeTrait>(item: Arc<Field>, values: ArrayRef) -> ArrayRef {
        Arc::new(GenericListArray::<O>::new(
            item,
            OffsetBuffer::from_lengths([3, 0, 0]),
            values,
            Some(NullBuffer::from(vec![true, false, true])),
        ))
    }

    let values: ArrayRef = if item.data_type() == &DataType::LargeBinary {
        Arc::new(LargeBinaryArray::from(vec![
            Some(payload),
            None,
            Some(b"".as_slice()),
        ]))
    } else {
        let mut builder = BlobArrayBuilder::new(3);
        builder.push_bytes(payload).unwrap();
        builder.push_null().unwrap();
        builder.push_empty().unwrap();
        builder.finish().unwrap()
    };
    let item = Arc::new(item);
    RecordBatch::try_from_iter([
        ("list_blobs", list::<i32>(item.clone(), values.clone())),
        ("large_list_blobs", list::<i64>(item, values)),
    ])
    .unwrap()
}

#[rstest]
#[tokio::test]
async fn managed_cleanup_keeps_nested_blob_lists(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    let lists = blob_list_batch(
        b"nested",
        blob_field_with_options(
            "item",
            true,
            // Give each leaf its own object so scanning only one cannot protect both.
            BlobFieldOptions::default()
                .with_inline_size_threshold(0)
                .with_dedicated_size_threshold(std::num::NonZeroUsize::MIN),
        ),
    );
    let info = StructArray::from(lists);
    let schema = Arc::new(managed_blob_schema(vec![Field::new(
        "info",
        info.data_type().clone(),
        false,
    )]));
    let batch = prepend_int_columns(
        RecordBatch::try_new(schema, vec![Arc::new(info)]).unwrap(),
        8,
    );
    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let objects = std::path::Path::new(dir.as_ref()).join("_blobs");
    assert_eq!(std::fs::read_dir(objects).unwrap().count(), 2);
    dataset
        .cleanup(crate::dataset::cleanup::CleanupPolicy {
            before_version: Some(dataset.version_id()),
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let batch = scan.try_into_batch().await.unwrap();
    let info = batch["info"].as_struct();
    check_blob_lists::<i32>(info.column(0).as_ref(), &[b"nested"]);
    check_blob_lists::<i64>(info.column(1).as_ref(), &[b"nested"]);
}

fn check_blob_lists<O: OffsetSizeTrait>(column: &dyn Array, expected: &[&[u8]]) {
    let lists = column.as_list::<O>();
    assert_eq!(lists.len(), expected.len() * 3);
    for (group, payload) in expected.iter().enumerate() {
        let row = group * 3;
        assert!(lists.is_valid(row));
        let items = lists.value(row);
        assert_eq!(
            items.as_binary::<i64>().iter().collect::<Vec<_>>(),
            [Some(*payload), None, Some(b"".as_slice())]
        );
        assert!(lists.is_null(row + 1));
        assert!(lists.is_valid(row + 2));
        assert!(lists.value(row + 2).is_empty());
    }
}

#[rstest]
#[case::native_table(false, LanceFileVersion::V2_2, true)]
#[case::promoted_by_release(true, LanceFileVersion::V2_2, true)]
#[case::legacy_first_upgrade(false, LanceFileVersion::V2_0, true)]
#[case::native_first_upgrade(false, LanceFileVersion::V2_0, false)]
#[tokio::test]
async fn test_append_legacy_blob_lists(
    #[case] promoted_by_release: bool,
    #[case] initial_version: LanceFileVersion,
    #[case] legacy_upgrade_input: bool,
) {
    let batch = |payload: &[u8], legacy: bool| {
        let item = if legacy {
            Field::new("item", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                BLOB_META_KEY.to_string(),
                "true".to_string(),
            )]))
        } else {
            blob_field("item", true)
        };
        blob_list_batch(payload, item)
    };

    let test_dir = if promoted_by_release {
        crate::utils::test::copy_test_data_to_tmp("v14.0.3/blobs/promoted_lists.lance").unwrap()
    } else {
        TempDir::default()
    };
    let uri = test_dir.path_str();
    let write_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let append_params = WriteParams {
        mode: WriteMode::Append,
        ..write_params
    };
    let is_mixed = initial_version == LanceFileVersion::V2_0;
    if !promoted_by_release {
        let initial = batch(b"before", is_mixed);
        Dataset::write(
            RecordBatchIterator::new([Ok(initial.clone())], initial.schema()),
            &uri,
            Some(WriteParams {
                data_storage_version: Some(initial_version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        if !is_mixed {
            let wrong_width =
                RecordBatch::try_from_iter([("list_blobs", initial["large_list_blobs"].clone())])
                    .unwrap();
            let error = Dataset::write(
                RecordBatchIterator::new([Ok(wrong_width.clone())], wrong_width.schema()),
                &uri,
                Some(append_params.clone()),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(&error, Error::SchemaMismatch { difference, .. } if difference == "`list_blobs` should have type list.struct but type was large_list.struct"),
                "{error}"
            );
        }
    }

    let mut expected: Vec<&[u8]> = vec![b"before"];
    if is_mixed {
        let initial_fragment = Dataset::open(&uri).await.unwrap().manifest.fragments[0].clone();
        let input = batch(b"promoted", legacy_upgrade_input);
        Dataset::write(
            RecordBatchIterator::new([Ok(input.clone())], input.schema()),
            &uri,
            Some(append_params.clone()),
        )
        .await
        .unwrap();
        let upgraded = Dataset::open(&uri).await.unwrap();
        assert_eq!(upgraded.manifest.fragments.len(), 2);
        assert_eq!(upgraded.manifest.fragments[0], initial_fragment);
        expected.push(b"promoted");
    }

    let dataset = Dataset::open(&uri).await.unwrap();
    assert_eq!(
        dataset.manifest.data_storage_format.lance_file_format(),
        initial_version.resolve()
    );
    let original_schema = dataset.schema().clone();
    for name in ["list_blobs", "large_list_blobs"] {
        assert!(original_schema.field(name).unwrap().children[0].is_blob_v2());
    }
    let original_fragments = dataset.manifest.fragments.clone();
    for (payload, legacy) in [(b"legacy".as_slice(), true), (b"native".as_slice(), false)] {
        let input = batch(payload, legacy);
        Dataset::write(
            RecordBatchIterator::new([Ok(input.clone())], input.schema()),
            &uri,
            Some(append_params.clone()),
        )
        .await
        .unwrap();
        expected.push(payload);
    }

    let dataset = Dataset::open(&uri).await.unwrap();
    assert_eq!(dataset.schema(), &original_schema);
    assert_eq!(dataset.manifest.fragments.len(), expected.len());
    assert_eq!(
        &dataset.manifest.fragments[..original_fragments.len()],
        original_fragments.as_slice()
    );

    let native_file = &dataset.manifest.fragments.last().unwrap().files[0];
    let file_schema = crate::utils::test::data_file_schema(&dataset, &native_file.path).await;
    for target in &original_schema.fields {
        let written = file_schema.field(&target.name).unwrap();
        assert_eq!(written.logical_type, target.logical_type, "{}", target.name);
        assert_eq!(written.id, target.id);
        assert_eq!(written.children[0].id, target.children[0].id);
    }

    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let result = scanner.try_into_batch().await.unwrap();
    check_blob_lists::<i32>(result["list_blobs"].as_ref(), &expected);
    check_blob_lists::<i64>(result["large_list_blobs"].as_ref(), &expected);
}

#[rstest]
#[case::single(false)]
#[case::multiple(true)]
#[tokio::test]
async fn test_fragment_append_accepts_promoted_blob_lists(#[case] multiple: bool) {
    let test_dir =
        crate::utils::test::copy_test_data_to_tmp("v14.0.3/blobs/promoted_lists.lance").unwrap();
    let uri = test_dir.path_str();
    let dataset = Dataset::open(&uri).await.unwrap();
    let original_schema = dataset.schema().clone();
    let original_fragment = dataset.manifest.fragments[0].clone();
    let read_version = dataset.version_id();

    let native = blob_list_batch(b"fragment", blob_field("item", true));
    let table_arrow_schema = Schema::from(&original_schema);
    assert_eq!(native.schema().as_ref(), &table_arrow_schema);
    let legacy_item = Field::new("item", DataType::LargeBinary, true).with_metadata(HashMap::from(
        [(BLOB_META_KEY.to_string(), "true".to_string())],
    ));
    let legacy = blob_list_batch(b"fragment", legacy_item);
    let input = RecordBatch::try_from_iter([
        ("list_blobs", legacy["list_blobs"].clone()),
        ("large_list_blobs", native["large_list_blobs"].clone()),
    ])
    .unwrap();
    let input_schema = input.schema();
    let round_tripped = lance_core::datatypes::Schema::try_from(input_schema.as_ref()).unwrap();
    let input_large_list = round_tripped.field("large_list_blobs").unwrap();
    let target_large_list = original_schema.field("large_list_blobs").unwrap();
    assert_ne!(
        input_large_list.logical_type,
        target_large_list.logical_type
    );
    // The preceding legacy list has fewer fields, so the round-trip IDs differ.
    assert_ne!(input_large_list.id, target_large_list.id);
    assert_ne!(
        input_large_list.children[0].id,
        target_large_list.children[0].id
    );

    let params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(LanceFileVersion::V2_2),
        max_rows_per_file: 2,
        ..Default::default()
    };
    let source = RecordBatchIterator::new([Ok(input)], input_schema);
    let fragments = if multiple {
        FileFragment::create_fragments(&uri, source, Some(params))
            .await
            .unwrap()
    } else {
        vec![
            FileFragment::create(&uri, 1, source, Some(params))
                .await
                .unwrap(),
        ]
    };
    assert_eq!(fragments.len(), if multiple { 2 } else { 1 });
    for fragment in &fragments {
        let file_schema =
            crate::utils::test::data_file_schema(&dataset, &fragment.files[0].path).await;
        for target in &original_schema.fields {
            let written = file_schema.field(&target.name).unwrap();
            assert_eq!(written.logical_type, target.logical_type, "{}", target.name);
            assert_eq!(written.id, target.id);
            assert_eq!(written.children[0].id, target.children[0].id);
        }
    }
    CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::Append { fragments },
            None,
        ))
        .await
        .unwrap();
    let dataset = Dataset::open(&uri).await.unwrap();
    assert_eq!(dataset.schema(), &original_schema);
    assert_eq!(dataset.manifest.fragments[0], original_fragment);
    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let result = scanner.try_into_batch().await.unwrap();
    let expected: &[&[u8]] = &[b"before", b"fragment"];
    check_blob_lists::<i32>(result["list_blobs"].as_ref(), expected);
    check_blob_lists::<i64>(result["large_list_blobs"].as_ref(), expected);
}

#[tokio::test]
async fn test_fragment_append_rejects_unmarked_struct_as_legacy_blob() {
    let legacy_item = Field::new("item", DataType::LargeBinary, true).with_metadata(HashMap::from(
        [(BLOB_META_KEY.to_string(), "true".to_string())],
    ));
    let expected = Schema::new(vec![
        Field::new(
            "list_blobs",
            DataType::List(Arc::new(legacy_item.clone())),
            true,
        ),
        legacy_item.with_name("blob"),
    ]);
    let expected = lance_core::datatypes::Schema::try_from(&expected).unwrap();

    let native = blob_list_batch(b"after", blob_field("item", true));
    let plain_struct = native["list_blobs"].as_list::<i32>().values().clone();
    let input = RecordBatch::try_from_iter_with_nullable([
        ("list_blobs", native["list_blobs"].clone(), true),
        ("blob", plain_struct, true),
    ])
    .unwrap();
    let params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let test_dir = TempStrDir::default();
    let builder = crate::dataset::fragment::write::FragmentCreateBuilder::new(&test_dir)
        .schema(&expected)
        .write_params(&params);
    let schema = input.schema();
    let source = RecordBatchIterator::new([Ok(input)], schema);
    let error = builder.write(source, None).await.unwrap_err();
    assert!(
        matches!(&error, Error::SchemaMismatch { difference, .. } if difference.contains("`blob`")),
        "{error}"
    );
}

#[tokio::test]
async fn test_nested_blob_v2_requires_v2_2() {
    let test_dir = TempStrDir::default();

    let mut blob_builder = BlobArrayBuilder::new(1);
    blob_builder.push_bytes(b"hello").unwrap();
    let blob_array: ArrayRef = blob_builder.finish().unwrap();

    let (schema, batch) = nested_blob_v2_batch(blob_array);
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let result = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await;

    assert!(
        result.is_err(),
        "Nested blob v2 should be rejected for file version 2.1"
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("Blob v2 requires file version >= 2.2")
    );
}

#[tokio::test]
async fn test_read_blob_ranges_preserves_request_order_across_fragments() {
    let fixture = BlobTestFixture::new().await;
    let selections = [
        (22_u64, 2_usize, 2_usize),
        (2, 0, 2),
        (12, 1, 2),
        (12, 1, 2),
    ];
    let ranges = vec![
        BlobReadRange::new(2, 3),
        BlobReadRange::new(0, 2),
        BlobReadRange::new(3, 2),
        BlobReadRange::new(0, 3),
    ];

    let results = fixture
        .dataset
        .read_blob_ranges("blobs")
        .unwrap()
        .with_row_indices(
            selections
                .iter()
                .zip(&ranges)
                .map(|((row_index, _, _), range)| {
                    BlobRangeRequest::new(*row_index, range.offset, range.length)
                })
                .collect::<Vec<_>>(),
        )
        .execute()
        .await
        .unwrap();

    assert_eq!(results.len(), selections.len());
    for (request_index, (((_, batch_index, row_index), range), result)) in
        selections.iter().zip(&ranges).zip(&results).enumerate()
    {
        let payload = fixture.data[*batch_index]
            .column(1)
            .as_binary::<i64>()
            .value(*row_index);
        let start = range.offset as usize;
        let end = start + range.length as usize;
        assert_eq!(result.request_index, request_index);
        assert_eq!(result.range, *range);
        assert_eq!(result.data.as_deref(), Some(&payload[start..end]));
    }
}

#[tokio::test]
async fn test_blob_selection_apis_preserve_v2_nulls_and_empty_values() {
    let test_dir = TempStrDir::default();
    let mut blob_builder = BlobArrayBuilder::new(3);
    blob_builder.push_empty().unwrap();
    blob_builder.push_null().unwrap();
    blob_builder.push_bytes(b"abc").unwrap();
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_builder.finish().unwrap()]).unwrap();
    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let blob_files = dataset
        .take_blobs_by_indices(&[2, 1, 0], "blob")
        .await
        .unwrap();
    assert_eq!(blob_files.len(), 3);
    assert_eq!(
        blob_files[0]
            .as_ref()
            .unwrap()
            .read()
            .await
            .unwrap()
            .as_ref(),
        b"abc"
    );
    assert!(blob_files[1].is_none());
    assert!(
        blob_files[2]
            .as_ref()
            .unwrap()
            .read()
            .await
            .unwrap()
            .is_empty()
    );

    let blobs = dataset
        .read_blobs("blob")
        .unwrap()
        .with_row_indices([2, 1, 0])
        .execute()
        .await
        .unwrap();
    assert_eq!(
        blobs
            .iter()
            .map(|blob| (blob.row_address, blob.data.as_deref()))
            .collect::<Vec<_>>(),
        vec![
            (2, Some(b"abc".as_slice())),
            (1, None),
            (0, Some(b"".as_slice())),
        ]
    );

    let results = dataset
        .read_blob_ranges("blob")
        .unwrap()
        .with_row_indices([
            BlobRangeRequest::new(0, 0, 0),
            BlobRangeRequest::new(1, 0, 0),
            BlobRangeRequest::new(1, 0, 1),
            BlobRangeRequest::new(2, 1, 1),
        ])
        .execute()
        .await
        .unwrap();

    assert_eq!(results.len(), 4);
    assert_eq!(results[0].request_index, 0);
    assert_eq!(results[0].data.as_deref(), Some(b"".as_slice()));
    assert_eq!(results[1].request_index, 1);
    assert!(results[1].data.is_none());
    assert_eq!(results[2].request_index, 2);
    assert!(results[2].data.is_none());
    assert_eq!(results[3].request_index, 3);
    assert_eq!(results[3].data.as_deref(), Some(b"b".as_slice()));

    let blobs = crate::blob::read_blob_files(blob_files.iter().map(Option::as_ref))
        .execute()
        .await
        .unwrap();
    assert_eq!(
        blobs
            .iter()
            .map(|blob| (blob.request_index, blob.data.as_deref()))
            .collect::<Vec<_>>(),
        vec![
            (0, Some(b"abc".as_slice())),
            (1, None),
            (2, Some(b"".as_slice())),
        ]
    );

    let results = crate::blob::read_blob_file_ranges([
        (blob_files[2].as_ref(), BlobReadRange::new(0, 0)),
        (blob_files[1].as_ref(), BlobReadRange::new(0, 0)),
        (blob_files[1].as_ref(), BlobReadRange::new(0, 1)),
        (blob_files[0].as_ref(), BlobReadRange::new(1, 1)),
    ])
    .execute()
    .await
    .unwrap();
    assert_eq!(
        results
            .iter()
            .map(|result| (result.request_index, result.data.as_deref()))
            .collect::<Vec<_>>(),
        vec![
            (0, Some(b"".as_slice())),
            (1, None),
            (2, None),
            (3, Some(b"b".as_slice())),
        ]
    );
}

#[tokio::test]
async fn test_read_blob_ranges_rejects_overflow_and_out_of_bounds() {
    let fixture = BlobTestFixture::new().await;

    let err = fixture
        .dataset
        .read_blob_ranges("blobs")
        .unwrap()
        .execute()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("requires requests"));

    let err = fixture
        .dataset
        .read_blob_ranges("blobs")
        .unwrap()
        .with_row_indices([BlobRangeRequest::new(0, u64::MAX, 1)])
        .execute()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("offset + length overflowed"));

    let err = fixture
        .dataset
        .read_blob_ranges("blobs")
        .unwrap()
        .with_row_indices([BlobRangeRequest::new(0, 0, u64::MAX)])
        .execute()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("exceeds blob size"));
    assert!(err.to_string().contains("request 0"));
}

/// Write `payloads` as a Blob v2 column whose thresholds store every value as
/// `kind`, with `rows_per_file` rows per fragment.
async fn write_blob_v2_payloads(
    payloads: &[&[u8]],
    kind: BlobKind,
    rows_per_file: usize,
) -> (TempStrDir, Arc<Dataset>) {
    let (inline_threshold, dedicated_threshold) = match kind {
        BlobKind::Packed => (0, 1024 * 1024),
        BlobKind::Dedicated => (0, 1),
        other => panic!("write_blob_v2_payloads does not support {other:?}"),
    };
    let test_dir = TempStrDir::default();
    let mut blob_builder = BlobArrayBuilder::new(payloads.len());
    for payload in payloads {
        blob_builder.push_bytes(payload).unwrap();
    }
    let field = blob_field("blob", true);
    let mut metadata = field.metadata().clone();
    metadata.insert(
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
        inline_threshold.to_string(),
    );
    metadata.insert(
        BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
        dedicated_threshold.to_string(),
    );
    let schema = Arc::new(unmanaged_blob_schema(vec![field.with_metadata(metadata)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_builder.finish().unwrap()]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: rows_per_file,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (test_dir, Arc::new(dataset))
}

#[rstest]
#[case::packed(BlobKind::Packed)]
#[case::dedicated(BlobKind::Dedicated)]
#[tokio::test]
async fn test_read_blob_files_issue_only_payload_requests(#[case] kind: BlobKind) {
    let payloads: [&[u8]; 4] = [b"zero", b"one!", b"two!!", b"three"];
    let (_test_dir, dataset) = write_blob_v2_payloads(&payloads, kind, 2).await;
    assert_eq!(dataset.get_fragments().len(), 2);
    // Handles from separate takes still share I/O on the same backing object.
    let mut handles = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    handles.extend(
        dataset
            .take_blobs_by_indices(&[2, 3], "blob")
            .await
            .unwrap(),
    );
    assert!(
        handles
            .iter()
            .all(|handle| handle.as_ref().unwrap().kind() == kind)
    );
    let payload_paths = handles
        .iter()
        .map(|handle| handle.as_ref().unwrap().data_path().clone())
        .collect::<Vec<_>>();
    let mut distinct_payload_paths = payload_paths.clone();
    distinct_payload_paths.sort();
    distinct_payload_paths.dedup();

    let request_rows = [3_usize, 0, 1, 2, 0];
    let mut requests = request_rows
        .iter()
        .map(|row| handles[*row].as_ref())
        .collect::<Vec<_>>();
    requests.insert(1, None);
    let _ = dataset.table_state.storage.io_stats_incremental();
    let blobs = crate::blob::read_blob_files(requests)
        .execute()
        .await
        .unwrap();
    let handle_stats = dataset.table_state.storage.io_stats_incremental();

    let mut expected = request_rows
        .iter()
        .map(|row| Some(payloads[*row]))
        .collect::<Vec<_>>();
    expected.insert(1, None);
    assert_eq!(
        blobs
            .iter()
            .map(|blob| blob.data.as_deref())
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(
        blobs
            .iter()
            .map(|blob| blob.request_index)
            .collect::<Vec<_>>(),
        (0..expected.len()).collect::<Vec<_>>()
    );
    // One coalesced request per backing object and nothing else: no
    // descriptor read from the data files.
    assert!(
        handle_stats
            .requests
            .iter()
            .all(|request| payload_paths.contains(&request.path)),
        "{handle_stats:?}"
    );
    assert_eq!(
        handle_stats.read_iops,
        distinct_payload_paths.len() as u64,
        "{handle_stats:?}"
    );

    let rows = dataset
        .read_blobs("blob")
        .unwrap()
        .with_row_indices(request_rows.map(|row| row as u64))
        .execute()
        .await
        .unwrap();
    let row_stats = dataset.table_state.storage.io_stats_incremental();
    assert_eq!(
        rows.iter()
            .map(|blob| blob.data.as_deref())
            .collect::<Vec<_>>(),
        request_rows
            .iter()
            .map(|row| Some(payloads[*row]))
            .collect::<Vec<_>>()
    );
    // The row selector reads descriptors from the data files first.
    assert!(
        row_stats
            .requests
            .iter()
            .any(|request| !payload_paths.contains(&request.path)),
        "{row_stats:?}"
    );
    assert!(
        row_stats.read_iops > handle_stats.read_iops,
        "{row_stats:?}"
    );
}

#[tokio::test]
async fn test_read_blob_file_ranges_coalesce_requests_across_handles() {
    let first = (0..64_u8).cycle().take(4096).collect::<Vec<_>>();
    let second = (64..128_u8).cycle().take(4096).collect::<Vec<_>>();
    let (_test_dir, dataset) =
        write_blob_v2_payloads(&[&first, &second], BlobKind::Dedicated, 1).await;
    let handles = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    let first_handle = handles[0].as_ref().unwrap();
    let second_handle = handles[1].as_ref().unwrap();
    let requests = [
        (Some(second_handle), 100_u64, 100_u64),
        (Some(first_handle), 1000, 500),
        (None, 0, 10),
        (Some(first_handle), 0, 1000),
        (Some(first_handle), 500, 0),
        (Some(first_handle), 0, 1000),
    ];

    let _ = dataset.table_state.storage.io_stats_incremental();
    let results = crate::blob::read_blob_file_ranges(
        requests
            .iter()
            .map(|(handle, offset, length)| (*handle, BlobReadRange::new(*offset, *length))),
    )
    .execute()
    .await
    .unwrap();
    let stats = dataset.table_state.storage.io_stats_incremental();

    let expected = requests
        .iter()
        .map(|(handle, offset, length)| {
            handle.map(|handle| {
                let payload = if std::ptr::eq(handle, first_handle) {
                    &first
                } else {
                    &second
                };
                &payload[*offset as usize..(*offset + *length) as usize]
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        results
            .iter()
            .map(|result| (result.request_index, result.data.as_deref()))
            .collect::<Vec<_>>(),
        expected.into_iter().enumerate().collect::<Vec<_>>()
    );
    // Adjacent and duplicate ranges on the first blob become one request; the
    // empty range and the null request issue none.
    let mut requested = stats
        .requests
        .iter()
        .map(|request| (request.path.clone(), request.range.clone()))
        .collect::<Vec<_>>();
    requested.sort_by_key(|(_, range)| range.as_ref().map(|range| range.start));
    let first_start = first_handle.position();
    let second_start = second_handle.position();
    let mut expected_requests = vec![
        (
            first_handle.data_path().clone(),
            Some(first_start..first_start + 1500),
        ),
        (
            second_handle.data_path().clone(),
            Some(second_start + 100..second_start + 200),
        ),
    ];
    expected_requests.sort_by_key(|(_, range)| range.as_ref().map(|range| range.start));
    assert_eq!(requested, expected_requests, "{stats:?}");
    assert_eq!(stats.read_iops, 2, "{stats:?}");
}

#[tokio::test]
async fn test_read_blob_file_ranges_rejects_invalid_requests() {
    let (_test_dir, dataset) =
        write_blob_v2_payloads(&[b"abcdef", b"ghijkl"], BlobKind::Packed, 2).await;
    let handles = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    let handle = handles[0].as_ref();

    for overflowing in [handle, None] {
        let err =
            crate::blob::read_blob_file_ranges([(overflowing, BlobReadRange::new(u64::MAX, 1))])
                .execute()
                .await
                .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("offset + length overflowed"));
    }

    let err = crate::blob::read_blob_file_ranges([
        (handle, BlobReadRange::new(0, 1)),
        (handle, BlobReadRange::new(4, 3)),
    ])
    .execute()
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("request 1"));
    assert!(err.to_string().contains("exceeds blob size"));

    // A null blob has no size to check a range against.
    let results =
        crate::blob::read_blob_file_ranges([(None::<&BlobFile>, BlobReadRange::new(4, 3))])
            .execute()
            .await
            .unwrap();
    assert_eq!(results.len(), 1);
    assert!(results[0].data.is_none());

    let err = crate::blob::read_blob_files([handle])
        .with_io_buffer_size_bytes(0)
        .execute()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("io_buffer_size must be greater than 0")
    );

    // Closing the caller's handle after the read is built still rejects it.
    let builder = crate::blob::read_blob_files([handles[1].as_ref()]);
    handles[1].as_ref().unwrap().close().await.unwrap();
    let err = builder.execute().await.unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("request 0 is already closed"));
}

#[tokio::test]
async fn test_read_blob_files_outlive_later_commits() {
    let (_test_dir, dataset) =
        write_blob_v2_payloads(&[b"first", b"second"], BlobKind::Packed, 2).await;
    let old_handles = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();

    let mut dataset = (*dataset).clone();
    dataset.delete("true").await.unwrap();
    let dataset = Arc::new(dataset);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
    assert!(dataset.get_fragments().is_empty());

    // Handles from an earlier version keep returning that version's bytes
    // until cleanup removes its files.
    let blobs = crate::blob::read_blob_files(old_handles.iter().rev().map(Option::as_ref))
        .execute()
        .await
        .unwrap();
    assert_eq!(
        blobs
            .iter()
            .map(|blob| blob.data.as_deref())
            .collect::<Vec<_>>(),
        vec![Some(b"second".as_slice()), Some(b"first".as_slice())]
    );
}

#[tokio::test]
async fn test_take_blob_v2_from_non_default_base_inline_reuses_store() {
    let fixture = create_multi_base_blob_v2_fixture(b"inline".to_vec(), None, true).await;
    let registry = fixture.dataset.session.store_registry();
    let stats = registry.stats();
    let attempts_before = stats.hits + stats.misses;

    for _ in 0..2 {
        let blobs = fixture
            .dataset
            .take_blobs_by_indices(&[0, 1], "blob")
            .await
            .unwrap();

        assert_eq!(blobs.len(), 2);
        for blob in blobs {
            let blob = blob.as_ref().unwrap();
            assert_eq!(blob.kind(), BlobKind::Inline);
            assert_eq!(blob.base_id(), Some(1));
            assert_eq!(
                blob.read().await.unwrap().as_ref(),
                fixture.expected.as_slice()
            );
        }
    }

    let stats = registry.stats();
    assert_eq!(
        stats.hits + stats.misses - attempts_before,
        1,
        "repeated blob reads must resolve the additional base store once"
    );
}

#[tokio::test]
async fn test_take_blob_v2_from_non_default_base_dedicated() {
    let fixture = create_multi_base_blob_v2_fixture(vec![0xA5; 4096], Some(1), true).await;

    let blobs = fixture
        .dataset
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();

    assert_eq!(blobs.len(), 1);
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.kind(), BlobKind::Dedicated);
    assert_eq!(blob.base_id(), Some(1));
    assert_eq!(
        blob.read().await.unwrap().as_ref(),
        fixture.expected.as_slice()
    );
}

#[cfg(feature = "huggingface")]
#[derive(Debug)]
struct TestHfStoreProvider {
    endpoint: String,
}

#[cfg(feature = "huggingface")]
#[lance_derive::async_trait]
impl StorageProvider for TestHfStoreProvider {
    async fn new_backend(
        &self,
        base_path: url::Url,
        params: &StorageParams,
    ) -> Result<lance_io::storage::BackendConfig> {
        HuggingfaceStoreProvider
            .new_backend_with_test_endpoint(base_path, params, &self.endpoint)
            .await
    }

    fn extract_path(&self, url: &url::Url) -> Result<lance_io::storage::Path> {
        HuggingfaceStoreProvider.extract_path(url)
    }

    fn calculate_storage_prefix(
        &self,
        url: &url::Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        HuggingfaceStoreProvider.calculate_storage_prefix(url, storage_options)
    }

    fn calculate_storage_prefix_for_match(
        &self,
        url: &url::Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Option<String>> {
        HuggingfaceStoreProvider.calculate_storage_prefix_for_match(url, storage_options)
    }
}

#[cfg(feature = "huggingface")]
fn hf_range_response(body: &[u8], request: &MockRequest) -> ResponseTemplate {
    let Some(range) = request
        .headers
        .get("range")
        .and_then(|value| value.to_str().ok())
    else {
        return ResponseTemplate::new(200).set_body_bytes(body.to_vec());
    };
    let Some((start, end)) = range
        .strip_prefix("bytes=")
        .and_then(|range| range.split_once('-'))
    else {
        return ResponseTemplate::new(200).set_body_bytes(body.to_vec());
    };
    let Ok(start) = start.parse::<usize>() else {
        return ResponseTemplate::new(200).set_body_bytes(body.to_vec());
    };
    if start >= body.len() {
        return ResponseTemplate::new(416);
    }
    let end = end
        .parse::<usize>()
        .unwrap_or(body.len() - 1)
        .min(body.len() - 1);
    ResponseTemplate::new(206)
        .insert_header(
            "content-range",
            format!("bytes {start}-{end}/{}", body.len()),
        )
        .set_body_bytes(body[start..=end].to_vec())
}

/// Absolute blob URIs for two commit-pinned bases of one Hugging Face
/// repository resolve through their per-base revision options to different
/// base IDs while keeping the same relative descriptor path. A reader
/// interleaves ranges from both bases in one session and sees each commit's
/// bytes.
#[cfg(feature = "huggingface")]
#[tokio::test]
async fn test_blob_v2_revision_pinned_hf_bases_isolate_reads() {
    const COMMIT_A: &str = "1111111111111111111111111111111111111111";
    const COMMIT_B: &str = "2222222222222222222222222222222222222222";
    const TEST_AUTH: &str = "Bearer synthetic-test-token";
    let body_a = Bytes::from_static(b"AAAA-1111-ZZZZ");
    let body_b = Bytes::from_static(b"BBBB-2222-YYYY");

    let server = MockServer::start().await;
    let auth = Arc::new(std::sync::Mutex::new(Vec::new()));
    for (commit, body) in [(COMMIT_A, body_a.clone()), (COMMIT_B, body_b.clone())] {
        let auth = auth.clone();
        let expected_path = format!(r"^/datasets/acme/repo/resolve/{commit}/data/payload\.bin$");
        Mock::given(method("GET"))
            .and(path_regex(expected_path))
            .respond_with(move |request: &MockRequest| {
                auth.lock().unwrap().push(
                    request
                        .headers
                        .get("authorization")
                        .and_then(|value| value.to_str().ok())
                        == Some(TEST_AUTH),
                );
                hf_range_response(&body, request)
            })
            .mount(&server)
            .await;
    }

    let registry = StorageRegistry::default();
    registry.insert(
        "hf",
        Arc::new(TestHfStoreProvider {
            endpoint: server.uri(),
        }),
    );
    let session = Arc::new(crate::session::Session::new(0, 0, Arc::new(registry)));

    let dataset_dir = TempStrDir::default();
    let base_a = format!("hf://datasets/acme/repo@{COMMIT_A}/data");
    let base_b = format!("hf://datasets/acme/repo@{COMMIT_B}/data");
    let uri_a = format!("hf://datasets/acme/repo@{COMMIT_A}/data/payload.bin");
    let uri_b = format!("hf://datasets/acme/repo@{COMMIT_B}/data/payload.bin");
    let blob_array = complete_blob_v2_array(
        vec![None, None],
        vec![Some(uri_a), Some(uri_b)],
        vec![Some(0), Some(0)],
        vec![Some(body_a.len() as u64), Some(body_b.len() as u64)],
        None,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        complete_blob_v2_field("blob", true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from(vec![0, 1])), blob_array],
    )
    .unwrap();
    let store_params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("hf_token".to_string(), "synthetic-test-token".to_string()),
                ("hf_download_mode".to_string(), "http".to_string()),
                ("base_1.hf_revision".to_string(), COMMIT_A.to_string()),
                ("base_2.hf_revision".to_string(), COMMIT_B.to_string()),
            ]),
        ))),
        ..Default::default()
    };
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dataset_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(vec![
                BasePath::new(1, base_a.clone(), None, false),
                BasePath::new(2, base_b.clone(), None, false),
            ]),
            store_params: Some(store_params.clone()),
            session: Some(session.clone()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let descriptors = dataset
        .scan()
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let descriptor = descriptors.column(0).as_struct();
    let kinds = descriptor
        .column_by_name("kind")
        .unwrap()
        .as_primitive::<UInt8Type>();
    let base_ids = descriptor
        .column_by_name("blob_id")
        .unwrap()
        .as_primitive::<UInt32Type>();
    let uris = descriptor
        .column_by_name("blob_uri")
        .unwrap()
        .as_string::<i32>();
    assert_eq!(kinds.value(0), BlobKind::External as u8);
    assert_eq!(kinds.value(1), BlobKind::External as u8);
    assert_eq!((base_ids.value(0), base_ids.value(1)), (1, 2));
    assert_eq!(
        (uris.value(0), uris.value(1)),
        ("payload.bin", "payload.bin")
    );

    let hf_base_params = |revision: &str| StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([
                ("hf_token".to_string(), "synthetic-test-token".to_string()),
                ("hf_download_mode".to_string(), "http".to_string()),
                ("hf_revision".to_string(), revision.to_string()),
            ]),
        ))),
        ..Default::default()
    };
    let dataset = Arc::new(
        DatasetBuilder::from_uri(&dataset_dir)
            .with_session(session)
            .with_store_params(store_params)
            .with_base_store_params(&base_a, hf_base_params(COMMIT_A))
            .with_base_store_params(&base_b, hf_base_params(COMMIT_B))
            .load()
            .await
            .unwrap(),
    );
    let store_a = dataset.storage(Some(1)).await.unwrap();
    let store_b = dataset.storage(Some(2)).await.unwrap();
    assert_eq!(
        store_a.store_prefix,
        format!("hf$datasets@acme/repo@{COMMIT_A}")
    );
    assert_eq!(
        store_b.store_prefix,
        format!("hf$datasets@acme/repo@{COMMIT_B}")
    );
    assert!(
        !Arc::ptr_eq(&store_a, &store_b),
        "commit-pinned bases of one repository must not share a cached store"
    );

    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    let blob_a = blobs[0].as_ref().unwrap();
    let blob_b = blobs[1].as_ref().unwrap();
    assert_eq!(blob_a.data_path().to_string(), "data/payload.bin");
    assert_eq!(blob_b.data_path().to_string(), "data/payload.bin");

    for (range, expected_a, expected_b) in [
        (0..4, &body_a[0..4], &body_b[0..4]),
        (5..9, &body_a[5..9], &body_b[5..9]),
        (10..14, &body_a[10..14], &body_b[10..14]),
        (0..4, &body_a[0..4], &body_b[0..4]),
    ] {
        assert_eq!(
            blob_a.read_range(range.clone()).await.unwrap().as_ref(),
            expected_a
        );
        assert_eq!(blob_b.read_range(range).await.unwrap().as_ref(), expected_b);
    }

    let auth = auth.lock().unwrap();
    assert!(!auth.is_empty(), "mock received no range request");
    assert!(
        auth.iter().all(|is_synthetic| *is_synthetic),
        "mock request did not carry the synthetic test token"
    );
}

#[tokio::test]
async fn test_blob_v2_external_outside_base_denied_by_default() {
    let dataset_dir = TempDir::default();
    let external_dir = TempDir::default();
    let external_path = external_dir.std_path().join("external.bin");
    std::fs::write(&external_path, b"outside").unwrap();
    let external_uri = format!("file://{}", external_path.display());

    let mut blob_builder = BlobArrayBuilder::new(1);
    blob_builder.push_uri(external_uri).unwrap();
    let blob_array: arrow_array::ArrayRef = blob_builder.finish().unwrap();
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let result = Dataset::write(
        reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await;

    let err = result.unwrap_err();
    assert!(
        err.to_string()
            .contains("outside registered external bases"),
        "{err:?}"
    );
}

/// Counts HEAD requests and the peak number in flight, and holds each one open
/// so that concurrent lookups overlap. `ThrottledStore` cannot be used: it does
/// not support the local file store's `GetResultPayload::File`.
#[derive(Clone, Debug, Default)]
struct HeadProbe {
    heads: Arc<AtomicUsize>,
    blob_heads: Arc<AtomicUsize>,
    blob_reads: Arc<AtomicUsize>,
    in_flight: Arc<AtomicUsize>,
    peak_in_flight: Arc<AtomicUsize>,
}

impl BackendWrapper for HeadProbe {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn lance_io::storage::StorageBackend>,
    ) -> Arc<dyn lance_io::storage::StorageBackend> {
        Arc::new(HeadProbeStore {
            target: original,
            probe: self.clone(),
        })
    }
}

#[derive(Debug)]
struct HeadProbeStore {
    target: Arc<dyn lance_io::storage::StorageBackend>,
    probe: HeadProbe,
}

impl std::fmt::Display for HeadProbeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeadProbeStore")
    }
}

#[lance_derive::async_trait]
impl lance_io::storage::StorageBackend for HeadProbeStore {
    async fn put_opts(
        &self,
        location: &lance_io::storage::Path,
        payload: lance_io::storage::PutPayload,
        opts: lance_io::storage::PutOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PutResult> {
        self.target.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &lance_io::storage::Path,
        opts: lance_io::storage::PutMultipartOptions,
    ) -> lance_io::storage::Result<Box<dyn lance_io::storage::MultipartUpload>> {
        self.target.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &lance_io::storage::Path,
        options: lance_io::storage::GetOptions,
    ) -> lance_io::storage::Result<lance_io::storage::GetResult> {
        if location.extension() == Some("blob") {
            let requests = if options.head {
                &self.probe.blob_heads
            } else {
                &self.probe.blob_reads
            };
            requests.fetch_add(1, Ordering::SeqCst);
        }
        if !options.head {
            return self.target.get_opts(location, options).await;
        }
        self.probe.heads.fetch_add(1, Ordering::SeqCst);
        let in_flight = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.probe
            .peak_in_flight
            .fetch_max(in_flight, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let result = self.target.get_opts(location, options).await;
        self.probe.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn get_ranges(
        &self,
        location: &lance_io::storage::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> lance_io::storage::Result<Vec<bytes::Bytes>> {
        self.target.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::Path>>
    {
        self.target.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&lance_io::storage::Path>,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ObjectMeta>>
    {
        self.target.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&lance_io::storage::Path>,
        offset: &lance_io::storage::Path,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ObjectMeta>>
    {
        self.target.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&lance_io::storage::Path>,
    ) -> lance_io::storage::Result<lance_io::storage::ListResult> {
        self.target.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: lance_io::storage::PaginatedListOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PaginatedListResult> {
        self.target.list_paginated(prefix, options).await
    }

    async fn copy_opts(
        &self,
        from: &lance_io::storage::Path,
        to: &lance_io::storage::Path,
        opts: lance_io::storage::CopyOptions,
    ) -> lance_io::storage::Result<()> {
        self.target.copy_opts(from, to, opts).await
    }

    async fn rename_opts(
        &self,
        from: &lance_io::storage::Path,
        to: &lance_io::storage::Path,
        opts: lance_io::storage::RenameOptions,
    ) -> lance_io::storage::Result<()> {
        self.target.rename_opts(from, to, opts).await
    }
}

#[tokio::test]
async fn blob_object_stats_respect_registered_store_parallelism() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1; 4096], Some(1024), true).await;
    let base = &fixture.dataset.manifest.base_paths[&1].path;
    let probe = Arc::new(HeadProbe::default());
    let dataset = DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_store_params(StorageParams {
            io_parallelism: Some(8),
            ..Default::default()
        })
        .with_base_store_params(
            base,
            StorageParams {
                io_parallelism: Some(1),
                backend_wrappers: vec![probe.clone()],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.referenced_blob_object_bytes().await.unwrap(), 8192);
    assert_eq!(probe.blob_heads.load(Ordering::SeqCst), 2);
    assert_eq!(probe.blob_reads.load(Ordering::SeqCst), 0);
    assert_eq!(probe.peak_in_flight.load(Ordering::SeqCst), 1);
}

/// External blobs written without a range have no stored size. Reading a batch
/// of them, by take or by a scan that returns blob bytes, must look up each
/// distinct object once, with the lookups overlapping.
#[rstest]
#[case::take(false)]
#[case::scan(true)]
#[tokio::test]
async fn test_external_blob_unknown_sizes_are_resolved_once_and_concurrently(#[case] scan: bool) {
    const OBJECTS: usize = 16;
    const ROWS_PER_OBJECT: usize = 2;

    let dataset_dir = TempStrDir::default();
    let external_dir = TempDir::default();
    let payloads: Vec<Vec<u8>> = (0..OBJECTS).map(|i| vec![i as u8; i + 1]).collect();
    let mut blobs = BlobArrayBuilder::new(OBJECTS * ROWS_PER_OBJECT);
    for (i, payload) in payloads.iter().enumerate() {
        let path = external_dir.std_path().join(format!("{i}.bin"));
        std::fs::write(&path, payload).unwrap();
        for _ in 0..ROWS_PER_OBJECT {
            // No range, so the descriptor stores size 0.
            blobs
                .push_uri(format!("file://{}", path.display()))
                .unwrap();
        }
    }
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dataset_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let probe = Arc::new(HeadProbe::default());
    let dataset = DatasetBuilder::from_uri(&dataset_dir)
        .with_allow_external_blob_outside_bases(true)
        .with_store_params(StorageParams {
            backend_wrappers: vec![probe.clone()],
            ..Default::default()
        })
        .load()
        .await
        .map(Arc::new)
        .unwrap();

    probe.heads.store(0, Ordering::SeqCst);
    if scan {
        let mut scanner = dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let bytes = batch["blob"].as_binary::<i64>();
        assert_eq!(bytes.len(), OBJECTS * ROWS_PER_OBJECT);
        for (row, value) in bytes.iter().enumerate() {
            assert_eq!(value.unwrap(), payloads[row / ROWS_PER_OBJECT].as_slice());
        }
    } else {
        let indices: Vec<u64> = (0..(OBJECTS * ROWS_PER_OBJECT) as u64).collect();
        let files = dataset
            .take_blobs_by_indices(&indices, "blob")
            .await
            .unwrap();

        for (row, file) in files.iter().enumerate() {
            let payload = &payloads[row / ROWS_PER_OBJECT];
            let file = file.as_ref().unwrap();
            assert_eq!(file.base_id(), None);
            assert_eq!(file.size(), payload.len() as u64);
            assert_eq!(file.read().await.unwrap().as_ref(), payload.as_slice());
        }
    }
    assert_eq!(
        probe.heads.load(Ordering::SeqCst),
        OBJECTS,
        "expected one HEAD per distinct object"
    );
    assert!(
        probe.peak_in_flight.load(Ordering::SeqCst) > 1,
        "size lookups were issued serially"
    );
}

#[tokio::test]
async fn test_blob_v2_external_under_dataset_root_denied_by_default() {
    let test_dir = TempDir::default();
    let dataset_path = test_dir.std_path().join("dataset");
    std::fs::create_dir_all(dataset_path.join("media")).unwrap();
    let external_path = dataset_path.join("media").join("external.bin");
    std::fs::write(&external_path, b"root-local").unwrap();
    let external_uri = format!("file://{}", external_path.display());

    let mut blob_builder = BlobArrayBuilder::new(1);
    blob_builder.push_uri(external_uri).unwrap();
    let blob_array: arrow_array::ArrayRef = blob_builder.finish().unwrap();
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let result = Dataset::write(
        reader,
        dataset_path.to_str().unwrap(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await;

    let err = result.unwrap_err();
    assert!(
        err.to_string()
            .contains("outside registered external bases"),
        "{err:?}"
    );
}

#[rstest]
#[case::whole_object(None, b"mapped")]
#[case::slice(Some(BlobRange { offset: 1, size: 4 }), b"appe")]
#[tokio::test]
async fn test_blob_v2_external_mapped_to_registered_base(
    #[case] range: Option<BlobRange>,
    #[case] expected: &[u8],
) {
    let test_dir = TempDir::default();
    let dataset_uri = test_dir.std_path().join("dataset");
    let external_base = test_dir.std_path().join("external_base");
    let external_obj_dir = external_base.join("objects");
    std::fs::create_dir_all(&external_obj_dir).unwrap();
    let external_path = external_obj_dir.join("mapped.bin");
    std::fs::write(&external_path, b"mapped").unwrap();
    let external_uri = format!("file://{}", external_path.display());
    let base_uri = format!("file://{}", external_base.display());

    let blob_array = complete_blob_v2_array(
        vec![None],
        vec![Some(external_uri)],
        vec![range.map(|r| r.offset)],
        vec![range.map(|r| r.size)],
        None,
    );
    let schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let dataset = Arc::new(
        Dataset::write(
            reader,
            dataset_uri.to_str().unwrap(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                initial_bases: Some(vec![BasePath {
                    id: 1,
                    name: Some("external".to_string()),
                    path: base_uri,
                    is_dataset_root: false,
                }]),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let desc = dataset
        .scan()
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .column(0)
        .as_struct()
        .to_owned();
    assert_eq!(
        desc.column(0).as_primitive::<UInt8Type>().value(0),
        BlobKind::External as u8
    );
    assert_eq!(desc.column(3).as_primitive::<UInt32Type>().value(0), 1);
    assert_eq!(
        desc.column(4).as_string::<i32>().value(0),
        "objects/mapped.bin"
    );

    let external_store = dataset.storage(Some(1)).await.unwrap();
    let _ = external_store.io_stats_incremental();
    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0].as_ref().unwrap().base_id(), Some(1));
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        expected
    );
    let results = dataset
        .read_blob_ranges("blob")
        .unwrap()
        .with_row_indices([BlobRangeRequest::new(0, 1, 2)])
        .execute()
        .await
        .unwrap();
    assert_eq!(results[0].data.as_deref(), Some(&expected[1..3]));
    let stats = external_store.io_stats_incremental();
    let size_queries = stats
        .requests
        .iter()
        .filter(|request| request.method == "head")
        .count();
    // A descriptor without a length still needs one size query per selection.
    let expected_size_queries = if desc.column(2).as_primitive::<UInt64Type>().value(0) == 0 {
        2
    } else {
        0
    };
    assert_eq!(size_queries, expected_size_queries, "{stats:?}");
}

#[tokio::test]
async fn test_deep_clone_preserves_registered_external_blob_bases() {
    let test_dir = TempDir::default();
    let source_uri = format!("{}/source", test_dir.path_str());
    let shallow_uri = format!("{}/shallow", test_dir.path_str());
    let target_uri = format!("{}/target", test_dir.path_str());
    let first = TrackedExternalBlob::new(7, "first", b"00alpha11");
    let second = TrackedExternalBlob::new(42, "second", b"999bravo00");
    let external_blobs = [&first, &second];
    let values = complete_blob_v2_array(
        vec![None, None],
        vec![Some(first.uri.clone()), Some(second.uri.clone())],
        vec![Some(2), Some(3)],
        vec![Some(5), Some(5)],
        None,
    );
    let (schema, batch) =
        nested_blob_v2_batch_with_field(complete_blob_v2_field("blob", true), values);
    let schema = Arc::new(unmanaged_blob_schema(
        schema
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect(),
    ));
    let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec()).unwrap();
    let mut source = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &source_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 1,
            initial_bases: Some(
                external_blobs
                    .iter()
                    .map(|blob| blob.base.clone())
                    .collect(),
            ),
            base_store_params: Some(
                external_blobs
                    .iter()
                    .map(|blob| (blob.base.path.clone(), blob.store_params()))
                    .collect(),
            ),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(!source.manifest.has_managed_blobs());
    let mut shallow = source
        .shallow_clone(&shallow_uri, source.version().version, None)
        .await
        .unwrap();
    assert!(
        shallow
            .manifest
            .base_paths
            .values()
            .any(|base| base.is_dataset_root)
    );

    for blob in external_blobs {
        let _ = blob.tracker.incremental_stats();
    }
    let cloned = shallow
        .deep_clone(&target_uri, shallow.version().version, None)
        .await
        .unwrap();
    for blob in external_blobs {
        blob.assert_no_payload_io();
    }

    let reopened = DatasetBuilder::from_uri(&target_uri)
        .with_base_store_params(&first.base.path, first.store_params())
        .with_base_store_params(&second.base.path, second.store_params())
        .load()
        .await
        .unwrap();
    for dataset in [cloned, reopened] {
        let dataset = Arc::new(dataset);
        let blobs = dataset
            .take_blobs_by_indices(&[0, 1], "info.blob")
            .await
            .unwrap();
        assert_eq!(blobs.len(), external_blobs.len());
        assert_eq!(dataset.manifest.base_paths.len(), external_blobs.len());
        for ((blob, external), expected) in
            blobs.iter().zip(external_blobs).zip([b"alpha", b"bravo"])
        {
            let blob = blob.as_ref().unwrap();
            assert_eq!(blob.kind(), BlobKind::External);
            assert_eq!(blob.base_id(), Some(external.base.id));
            assert_eq!(blob.read().await.unwrap().as_ref(), expected);
            assert_eq!(
                dataset.manifest.base_paths[&external.base.id],
                external.base
            );
            let stats = external.tracker.incremental_stats();
            lance_io::assert_io_gt!(stats, read_bytes, 0);
        }
        assert!(
            dataset
                .fragments()
                .iter()
                .all(|fragment| fragment.files.iter().all(|file| file.base_id.is_none()))
        );
    }

    let plain = Arc::new(Dataset::open(&target_uri).await.unwrap());
    let blobs = plain
        .take_blobs_by_indices(&[0, 1], "info.blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"alpha"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"bravo"
    );
}

#[tokio::test]
async fn test_blob_v2_external_ingest_inline_slice() {
    let dataset_dir = TempDir::default();
    let external_dir = TempDir::default();
    let external_path = external_dir.std_path().join("external.bin");
    std::fs::write(&external_path, b"prefix-inline-suffix").unwrap();
    let external_uri = format!("file://{}", external_path.display());

    let metadata: std::collections::HashMap<String, String> =
        [(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string())]
            .into_iter()
            .collect();
    let blob_field = Field::new(
        "blob",
        DataType::Struct(
            vec![
                Field::new("data", DataType::LargeBinary, true),
                Field::new("uri", DataType::Utf8, true),
                Field::new("position", DataType::UInt64, true),
                Field::new("size", DataType::UInt64, true),
            ]
            .into(),
        ),
        true,
    )
    .with_metadata(metadata);
    let blob_array: ArrayRef = Arc::new(
        StructArray::try_new(
            vec![
                Field::new("data", DataType::LargeBinary, true),
                Field::new("uri", DataType::Utf8, true),
                Field::new("position", DataType::UInt64, true),
                Field::new("size", DataType::UInt64, true),
            ]
            .into(),
            vec![
                Arc::new(arrow_array::LargeBinaryArray::from(vec![None::<&[u8]>])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some(external_uri.as_str())])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![Some(7)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![Some(6)])) as ArrayRef,
            ],
            None,
        )
        .unwrap(),
    );
    let schema = Arc::new(Schema::new(vec![blob_field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let dataset = Arc::new(
        Dataset::write(
            reader,
            &dataset_dir.path_str(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                external_blob_mode: ExternalBlobMode::Ingest,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let desc = dataset
        .scan()
        .project(&["blob"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .column(0)
        .as_struct()
        .to_owned();
    assert_eq!(
        desc.column_by_name("kind")
            .unwrap()
            .as_primitive::<UInt8Type>()
            .value(0),
        BlobKind::Inline as u8
    );

    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(blobs.len(), 1);
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.kind(), BlobKind::Inline);
    assert_eq!(blob.read().await.unwrap().as_ref(), b"inline");
}

#[tokio::test]
async fn test_complete_blob_v2_schema_survives_create() {
    let dataset_dir = TempDir::default();
    let schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", true)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![complete_blob_v2_array(
            vec![Some(b"created".to_vec())],
            vec![None],
            vec![None],
            vec![None],
            None,
        )],
    )
    .unwrap();

    let dataset = Arc::new(
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dataset_dir.path_str(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let dataset_schema = Schema::from(dataset.schema());
    let DataType::Struct(fields) = dataset_schema.field_with_name("blob").unwrap().data_type()
    else {
        panic!("expected complete logical blob struct after create");
    };
    assert_eq!(fields.as_ref(), BLOB_V2_LOGICAL_FIELDS.as_ref());

    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"created"
    );
}

#[tokio::test]
async fn test_complete_blob_v2_schema_survives_append() {
    let dataset_dir = TempDir::default();
    let schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", true)]));
    let initial_batch = RecordBatch::try_new(
        schema.clone(),
        vec![complete_blob_v2_array(
            vec![Some(b"initial".to_vec())],
            vec![None],
            vec![None],
            vec![None],
            None,
        )],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial_batch)], schema.clone()),
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let append_batch = RecordBatch::try_new(
        schema.clone(),
        vec![complete_blob_v2_array(
            vec![Some(b"appended".to_vec())],
            vec![None],
            vec![None],
            vec![None],
            None,
        )],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(append_batch)], schema),
            None,
        )
        .await
        .unwrap();

    let dataset = Arc::new(dataset);
    let dataset_schema = Schema::from(dataset.schema());
    let DataType::Struct(fields) = dataset_schema.field_with_name("blob").unwrap().data_type()
    else {
        panic!("expected complete logical blob struct after append");
    };
    assert_eq!(fields.as_ref(), BLOB_V2_LOGICAL_FIELDS.as_ref());

    let blobs = dataset
        .take_blobs_by_indices(&[0, 1], "blob")
        .await
        .unwrap();
    assert_eq!(
        blobs[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"initial"
    );
    assert_eq!(
        blobs[1].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"appended"
    );
}

#[rstest]
#[case::reference_missing_size(
    ExternalBlobMode::Reference,
    Some("file:///source.bin"),
    Some(3),
    None,
    "both `position` and `size`"
)]
#[case::reference_missing_position(
    ExternalBlobMode::Reference,
    Some("file:///source.bin"),
    None,
    Some(2),
    "both `position` and `size`"
)]
#[case::reference_range_without_uri(
    ExternalBlobMode::Reference,
    None,
    Some(3),
    Some(2),
    "`uri` is null"
)]
#[case::ingest_missing_size(
    ExternalBlobMode::Ingest,
    Some("file:///source.bin"),
    Some(3),
    None,
    "both `position` and `size`"
)]
#[case::ingest_missing_position(
    ExternalBlobMode::Ingest,
    Some("file:///source.bin"),
    None,
    Some(2),
    "both `position` and `size`"
)]
#[case::ingest_range_without_uri(ExternalBlobMode::Ingest, None, Some(3), Some(2), "`uri` is null")]
#[tokio::test]
async fn test_complete_blob_v2_rejects_invalid_ranges(
    #[case] external_blob_mode: ExternalBlobMode,
    #[case] uri: Option<&str>,
    #[case] position: Option<u64>,
    #[case] size: Option<u64>,
    #[case] expected_message: &str,
) {
    let dataset_dir = TempDir::default();
    let schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", true)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![complete_blob_v2_array(
            vec![None],
            vec![uri.map(str::to_string)],
            vec![position],
            vec![size],
            None,
        )],
    )
    .unwrap();

    let error = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: matches!(
                external_blob_mode,
                ExternalBlobMode::Reference
            ),
            external_blob_mode,
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains(expected_message));
}

#[rstest]
#[case::reference(ExternalBlobMode::Reference)]
#[case::ingest(ExternalBlobMode::Ingest)]
#[tokio::test]
async fn test_complete_blob_v2_rejects_zero_size_range(
    #[case] external_blob_mode: ExternalBlobMode,
) {
    let dataset_dir = TempDir::default();
    let schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", true)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![complete_blob_v2_array(
            vec![None],
            vec![Some("file:///source.bin".to_string())],
            vec![Some(3)],
            vec![Some(0)],
            None,
        )],
    )
    .unwrap();

    let error = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            allow_external_blob_outside_bases: matches!(
                external_blob_mode,
                ExternalBlobMode::Reference
            ),
            external_blob_mode,
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("greater than zero"));
}

#[tokio::test]
async fn test_blob_v2_external_ingest_respects_inline_threshold() {
    let dataset_dir = TempDir::default();
    let external_dir = TempDir::default();
    let external_path = external_dir.std_path().join("external.bin");
    let payload = vec![0x5A; 2048];
    std::fs::write(&external_path, &payload).unwrap();
    let external_uri = format!("file://{}", external_path.display());

    let mut blob_builder = BlobArrayBuilder::new(1);
    blob_builder.push_uri(external_uri).unwrap();
    let blob_array: arrow_array::ArrayRef = blob_builder.finish().unwrap();

    let mut field = blob_field("blob", true);
    let mut metadata = field.metadata().clone();
    metadata.insert(
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
        "1024".to_string(),
    );
    field = field.with_metadata(metadata);
    let schema = Arc::new(unmanaged_blob_schema(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let dataset = Arc::new(
        Dataset::write(
            reader,
            &dataset_dir.path_str(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                external_blob_mode: ExternalBlobMode::Ingest,
                ..Default::default()
            }),
        )
        .await
        .unwrap(),
    );

    let blobs = dataset.take_blobs_by_indices(&[0], "blob").await.unwrap();
    assert_eq!(blobs.len(), 1);
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.kind(), BlobKind::Packed);
    assert_eq!(blob.read().await.unwrap().as_ref(), payload.as_slice());
}

#[tokio::test]
async fn test_blob_v2_requires_v2_2() {
    let test_dir = TempStrDir::default();

    let mut blob_builder = BlobArrayBuilder::new(1);
    blob_builder.push_bytes(b"hello").unwrap();
    let blob_array: arrow_array::ArrayRef = blob_builder.finish().unwrap();

    let id_array: arrow_array::ArrayRef = Arc::new(UInt32Array::from(vec![0]));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        blob_field("blob", true),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![id_array, blob_array]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    let result = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await;

    assert!(
        result.is_err(),
        "Blob v2 should be rejected for file version 2.1"
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("Blob v2 requires file version >= 2.2")
    );
}

#[tokio::test]
async fn test_blob_v2_write_rejects_invalid_inline_threshold_metadata() {
    let dataset_dir = TempDir::default();
    let mut field = blob_field("blob", true);
    let mut metadata = field.metadata().clone();
    metadata.insert(
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
        "not-a-number".to_string(),
    );
    field = field.with_metadata(metadata);
    let schema = Arc::new(Schema::new(vec![field]));

    let mut blob_builder = BlobArrayBuilder::new(1);
    blob_builder.push_bytes(vec![0u8; 256]).unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(blob_builder.finish().unwrap()) as ArrayRef],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);

    let result = Dataset::write(
        reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await;
    let Err(err) = result else {
        panic!("write with invalid blob threshold metadata should fail");
    };
    assert!(
        err.to_string()
            .contains("expected a non-negative integer that fits in usize")
    );
}

#[rstest]
#[case::negative_inline(BLOB_INLINE_SIZE_THRESHOLD_META_KEY, "-5")]
#[case::invalid_dedicated(BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, "abc")]
#[case::zero_dedicated(BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, "0")]
#[case::zero_pack_file(BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY, "0")]
#[tokio::test]
async fn test_blob_v2_empty_create_rejects_invalid_threshold_metadata(
    #[case] key: &str,
    #[case] value: &str,
) {
    let dataset_dir = TempDir::default();
    let mut field = blob_field("blob", true);
    let mut metadata = field.metadata().clone();
    metadata.insert(key.to_string(), value.to_string());
    field = field.with_metadata(metadata);
    let schema = Arc::new(Schema::new(vec![field]));
    let reader = RecordBatchIterator::new(vec![].into_iter().map(Ok), schema);

    let err = Dataset::write(
        reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {err:?}");
    assert!(err.to_string().contains(&format!("{key}=\"{value}\"")));
    assert!(Dataset::open(&dataset_dir.path_str()).await.is_err());
}

#[rstest]
#[case::negative_inline(BLOB_INLINE_SIZE_THRESHOLD_META_KEY, "-5")]
#[case::invalid_dedicated(BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, "abc")]
#[case::zero_pack_file(BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY, "0")]
#[tokio::test]
async fn test_blob_v2_field_metadata_rejects_invalid_threshold(
    #[case] key: &str,
    #[case] value: &str,
) {
    let dataset_dir = TempDir::default();
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let reader = RecordBatchIterator::new(vec![].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let version = dataset.version_id();

    let err = dataset
        .update_field_metadata()
        .update("blob", [(key, value)])
        .unwrap()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {err:?}");
    assert!(err.to_string().contains(&format!("{key}=\"{value}\"")));
    assert_eq!(dataset.version_id(), version);
    let reopened = Dataset::open(&dataset_dir.path_str()).await.unwrap();
    assert_eq!(reopened.version_id(), version);
    assert!(
        !reopened
            .schema()
            .field("blob")
            .unwrap()
            .metadata
            .contains_key(key)
    );
}

#[tokio::test]
async fn test_blob_v2_overwrite_rejects_invalid_threshold_metadata() {
    let dataset_dir = TempDir::default();
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let reader = RecordBatchIterator::new(vec![].into_iter().map(Ok), schema);
    let dataset = Dataset::write(
        reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut field = blob_field("blob", true);
    let mut metadata = field.metadata().clone();
    metadata.insert(
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
        "-5".to_string(),
    );
    field = field.with_metadata(metadata);
    let schema = Arc::new(Schema::new(vec![field]));
    let reader = RecordBatchIterator::new(vec![].into_iter().map(Ok), schema);
    let err = Dataset::write(
        reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "got {err:?}");
    assert!(
        err.to_string()
            .contains(BLOB_INLINE_SIZE_THRESHOLD_META_KEY)
    );
    assert_eq!(
        Dataset::open(&dataset_dir.path_str())
            .await
            .unwrap()
            .version_id(),
        dataset.version_id()
    );
}

#[tokio::test]
async fn test_blob_v2_append_rejects_explicit_inline_threshold_mismatch() {
    let dataset_dir = TempDir::default();
    let payload = vec![0u8; 2048];

    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut initial_builder = BlobArrayBuilder::new(1);
    initial_builder.push_bytes(payload.clone()).unwrap();
    let initial_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(initial_builder.finish().unwrap()) as ArrayRef],
    )
    .unwrap();
    let initial_reader = RecordBatchIterator::new(vec![Ok(initial_batch)], schema);
    let dataset = Dataset::write(
        initial_reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut append_field = blob_field("blob", true);
    let mut append_metadata = append_field.metadata().clone();
    append_metadata.insert(
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
        "1024".to_string(),
    );
    append_field = append_field.with_metadata(append_metadata);
    let append_schema = Arc::new(Schema::new(vec![append_field]));
    let mut append_builder = BlobArrayBuilder::new(1);
    append_builder.push_bytes(payload).unwrap();
    let append_batch = RecordBatch::try_new(
        append_schema.clone(),
        vec![Arc::new(append_builder.finish().unwrap()) as ArrayRef],
    )
    .unwrap();
    let append_reader = RecordBatchIterator::new(vec![Ok(append_batch)], append_schema);

    let result = Dataset::write(
        append_reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await;
    let Err(err) = result else {
        panic!("append with explicit blob threshold mismatch should fail");
    };
    let message = err.to_string();
    assert!(message.contains("Cannot append data with blob threshold metadata"));
    assert!(message.contains(BLOB_INLINE_SIZE_THRESHOLD_META_KEY));
}

#[tokio::test]
async fn test_blob_v2_append_rejects_threshold_mismatch_with_non_blob_input_extension() {
    let dataset_dir = TempDir::default();
    let payload = vec![0u8; 2048];

    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let mut initial_builder = BlobArrayBuilder::new(1);
    initial_builder.push_bytes(payload.clone()).unwrap();
    let initial_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(initial_builder.finish().unwrap()) as ArrayRef],
    )
    .unwrap();
    let initial_reader = RecordBatchIterator::new(vec![Ok(initial_batch)], schema);
    let dataset = Dataset::write(
        initial_reader,
        &dataset_dir.path_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut append_field = blob_field("blob", true);
    let mut append_metadata = append_field.metadata().clone();
    append_metadata.insert(
        ARROW_EXT_NAME_KEY.to_string(),
        "some.other.extension".to_string(),
    );
    append_metadata.insert(
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
        "1024".to_string(),
    );
    append_field = append_field.with_metadata(append_metadata);
    let append_schema = Arc::new(Schema::new(vec![append_field]));
    let mut append_builder = BlobArrayBuilder::new(1);
    append_builder.push_bytes(payload).unwrap();
    let append_batch = RecordBatch::try_new(
        append_schema.clone(),
        vec![Arc::new(append_builder.finish().unwrap()) as ArrayRef],
    )
    .unwrap();
    let append_reader = RecordBatchIterator::new(vec![Ok(append_batch)], append_schema);

    let result = Dataset::write(
        append_reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await;
    let Err(err) = result else {
        panic!("append with ignored blob threshold metadata should fail");
    };
    let message = err.to_string();
    assert!(message.contains("Cannot append data with blob threshold metadata"));
    assert!(message.contains(BLOB_INLINE_SIZE_THRESHOLD_META_KEY));
}

/// Write `batch` as a V2.2 dataset at `uri`, two rows per fragment, with `bases`
/// registered.
async fn write_blob_dataset(uri: &str, batch: RecordBatch, bases: Vec<BasePath>) -> Dataset {
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            max_rows_per_file: 2,
            allow_external_blob_outside_bases: true,
            initial_bases: (!bases.is_empty()).then_some(bases),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// `source` copied to `target_uri` through `scan_blobs_as_logical`, then
/// reopened with the source's directory removed, so every value it reads is
/// its own.
async fn copy_without_source(source: Arc<Dataset>, target_uri: &str) -> Arc<Dataset> {
    let source = Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&source).await);
    let stream = source.scan_blobs_as_logical().await.unwrap();
    let schema = stream.schema();
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    let logical = arrow_select::concat::concat_batches(&schema, &batches).unwrap();
    assert!(logical.column_by_name(lance_core::ROW_ADDR).is_none());
    write_blob_dataset(target_uri, logical, vec![]).await;
    std::fs::remove_dir_all(source.uri()).unwrap();
    Arc::new(
        DatasetBuilder::from_uri(target_uri)
            .with_allow_external_blob_outside_bases(true)
            .load()
            .await
            .unwrap(),
    )
}

/// Every blob of `dataset`'s column picked by `column`, read as bytes.
async fn read_blob_bytes(
    dataset: &Dataset,
    column: impl Fn(&RecordBatch) -> ArrayRef,
) -> Vec<Option<Vec<u8>>> {
    let mut scan = dataset.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let values = column(&scan.try_into_batch().await.unwrap());
    let values = values.as_binary::<i64>();
    (0..values.len())
        .map(|row| values.is_valid(row).then(|| values.value(row).to_vec()))
        .collect()
}

/// Rows scanned from one dataset become another dataset's own data: each stored
/// blob as its bytes and an External blob as a link to the same object, at the
/// top level, in a struct, as a list element and in a column added later,
/// across fragments and without the source's deleted rows. The External
/// object sits under a registered base.
#[tokio::test]
async fn scan_blobs_as_logical_writes_another_dataset() {
    use arrow_buffer::OffsetBuffer;
    use std::num::NonZeroUsize;

    let source_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let external = TempDir::default();
    let external_path = external.std_path().join("external.bin");
    std::fs::write(&external_path, b"the writer's").unwrap();
    // Inline, packed, dedicated, empty, null; the last is External.
    let values: Vec<Option<Vec<u8>>> = vec![
        Some(b"abc".to_vec()),
        Some(vec![b'p'; 20]),
        Some(vec![b'd'; 1000]),
        Some(Vec::new()),
        None,
        Some(b"the writer's".to_vec()),
    ];
    let blob = |name: &str| {
        blob_field_with_options(
            name,
            true,
            BlobFieldOptions {
                inline_size_threshold: Some(4),
                dedicated_size_threshold: NonZeroUsize::new(64),
            },
        )
    };
    let column = || {
        let mut builder = BlobArrayBuilder::new(values.len());
        for (row, value) in values.iter().enumerate() {
            match value {
                Some(_) if row == values.len() - 1 => builder
                    .push_uri(format!("file://{}", external_path.display()))
                    .unwrap(),
                Some(bytes) if bytes.is_empty() => builder.push_empty().unwrap(),
                Some(bytes) => builder.push_bytes(bytes).unwrap(),
                None => builder.push_null().unwrap(),
            }
        }
        builder.finish().unwrap()
    };
    let struct_fields: arrow_schema::Fields = vec![blob("blob")].into();
    let item = Arc::new(blob("blob"));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob("blob"),
        Field::new("meta", DataType::Struct(struct_fields.clone()), true),
        Field::new("items", DataType::List(item.clone()), true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(0..values.len() as i32)),
            column(),
            Arc::new(StructArray::new(struct_fields, vec![column()], None)),
            Arc::new(arrow_array::ListArray::new(
                item,
                OffsetBuffer::from_lengths(vec![1; values.len()]),
                column(),
                None,
            )),
        ],
    )
    .unwrap();
    let base = BasePath::new(
        1,
        external.std_path().to_str().unwrap().to_string(),
        None,
        false,
    );
    let mut source = write_blob_dataset(&source_dir, batch, vec![base]).await;
    // A column added later is written to data files of its own.
    let later = Arc::new(Schema::new(vec![blob("later")]));
    let later = RecordBatch::try_new(later.clone(), vec![column()]).unwrap();
    let later_schema = later.schema();
    source
        .add_columns(
            crate::dataset::NewColumnTransform::Reader(Box::new(RecordBatchIterator::new(
                vec![Ok(later)],
                later_schema,
            ))),
            None,
            None,
        )
        .await
        .unwrap();
    source.delete("id = 3").await.unwrap();

    let target = copy_without_source(Arc::new(source), &target_dir).await;

    let mut expected = values.clone();
    expected.remove(3);
    for column in ["blob", "later"] {
        assert_eq!(
            read_blob_bytes(&target, |rows| rows[column].clone()).await,
            expected,
            "{column}"
        );
    }
    assert_eq!(
        read_blob_bytes(&target, |rows| rows["meta"].as_struct()["blob"].clone()).await,
        expected
    );
    assert_eq!(
        read_blob_bytes(&target, |rows| rows["items"]
            .as_list::<i32>()
            .values()
            .clone())
        .await,
        expected
    );
    let external = target
        .take_blobs_by_indices(&[expected.len() as u64 - 1], "blob")
        .await
        .unwrap();
    assert_eq!(
        external[0].as_ref().unwrap().kind(),
        BlobKind::External,
        "an External blob stays a link"
    );
}

/// The columns, filter and row addresses of a scan are kept. A blob column can be
/// renamed, and a column that only has the name of a blob column is left alone.
#[tokio::test]
async fn logical_blob_stream_copies_part_of_a_dataset() {
    let source_dir = TempStrDir::default();
    let external = TempDir::default();
    let external_path = external.std_path().join("external.bin");
    std::fs::write(&external_path, b"the writer's").unwrap();
    let uri = format!("file://{}", external_path.display());
    let mut blobs = BlobArrayBuilder::new(4);
    blobs.push_bytes(b"left out").unwrap();
    blobs.push_bytes(b"kept").unwrap();
    blobs.push_null().unwrap();
    blobs.push_uri(uri).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blob", true),
    ]));
    let ids = Arc::new(Int32Array::from_iter_values(0..4));
    let batch = RecordBatch::try_new(schema, vec![ids, blobs.finish().unwrap()]).unwrap();
    let source = write_blob_dataset(&source_dir, batch, vec![]).await;
    let source = crate::dataset::blob::test_util::with_legacy_blob_reads(&source).await;

    // Another dataset can have storage options that find another object at the URI.
    let stream = source.scan().try_into_logical_blob_stream().await.unwrap();
    let err = stream.try_collect::<Vec<_>>().await.unwrap_err();
    assert!(
        err.to_string()
            .contains("Cannot copy the external blobs of column 'blob'"),
        "{err}"
    );

    let mut scan = source.scan();
    scan.project(&["blob", "id"]).unwrap();
    scan.filter("id IN (1, 2)").unwrap();
    scan.with_row_address();
    let stream = scan.try_into_logical_blob_stream().await.unwrap();
    let schema = stream.schema();
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    let rows = arrow_select::concat::concat_batches(&schema, &batches).unwrap();

    let names: Vec<_> = schema.fields().iter().map(|field| field.name()).collect();
    assert_eq!(names, ["blob", "id", lance_core::ROW_ADDR]);
    let addresses = rows[lance_core::ROW_ADDR].as_primitive::<UInt64Type>();
    // Two rows per fragment.
    assert_eq!(addresses.values(), &[1, 1 << 32]);
    let blobs = rows["blob"].as_struct();
    let data = blobs["data"].as_binary::<i64>();
    assert_eq!(data.value(0), b"kept");
    assert!(blobs.is_null(1));

    let mut scan = source.scan();
    scan.project_with_transform(&[("blob", "id + 1"), ("copy", "blob")])
        .unwrap();
    scan.filter("id = 1").unwrap();
    let stream = scan.try_into_logical_blob_stream().await.unwrap();
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    assert_eq!(batches[0]["blob"].as_primitive::<Int32Type>().value(0), 2);
    let copy = batches[0]["copy"].as_struct();
    assert_eq!(copy["data"].as_binary::<i64>().value(0), b"kept");

    // The payloads are found through the row addresses.
    let mut scan = source.scan();
    scan.project_with_transform(&[(lance_core::ROW_ADDR, "id"), ("blob", "blob")])
        .unwrap();
    let Err(err) = scan.try_into_logical_blob_stream().await else {
        panic!("the row addresses are hidden");
    };
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");

    let mut scan = source.scan();
    scan.aggregate(AggregateExpr::builder().count_star().build())
        .unwrap();
    let stream = scan.try_into_logical_blob_stream().await.unwrap();
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 4);
}

/// A schema can select some of the children of a struct that holds a blob.
#[tokio::test]
async fn logical_blob_stream_reads_part_of_a_struct() {
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(b"value").unwrap();
    let fields: arrow_schema::Fields = vec![
        blob_field("blob", true),
        Field::new("n", DataType::Int32, true),
    ]
    .into();
    let n = Arc::new(Int32Array::from(vec![7]));
    let meta = StructArray::new(fields.clone(), vec![blobs.finish().unwrap(), n], None);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "meta",
        DataType::Struct(fields),
        true,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(meta)]).unwrap();
    let dir = TempStrDir::default();
    let source = write_blob_dataset(&dir, batch, vec![]).await;

    for (column, child) in [("meta.blob", "blob"), ("meta.n", "n")] {
        let mut scan = source.scan();
        scan.project_with_schema(&source.schema().project(&[column]).unwrap())
            .unwrap();
        let stream = scan.try_into_logical_blob_stream().await.unwrap();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        let meta = batches[0]["meta"].as_struct();
        assert_eq!(meta.column_names(), [child]);
        if child == "blob" {
            let data = &meta["blob"].as_struct()["data"];
            assert_eq!(data.as_binary::<i64>().value(0), b"value");
        } else {
            assert_eq!(meta["n"].as_primitive::<Int32Type>().value(0), 7);
        }
    }
}

/// Legacy blobs are read as their bytes, once the stream is polled.
#[tokio::test]
async fn logical_blob_stream_reads_legacy_blobs() {
    let field = Field::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
        BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let schema = Arc::new(Schema::new(vec![field]));
    let values = LargeBinaryArray::from(vec![Some(b"legacy".as_slice()), None]);
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values.clone())]).unwrap();
    let dir = TempStrDir::default();
    let source = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let scans = Arc::new(AtomicUsize::new(0));
    let counter = scans.clone();
    let mut scan = source.scan();
    scan.scan_stats_callback(Arc::new(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
    }));
    // Reading only the schema does not start the scan.
    let schema = scan.try_into_logical_blob_stream().await.unwrap().schema();
    assert_eq!(scans.load(Ordering::SeqCst), 0);

    let stream = scan.try_into_logical_blob_stream().await.unwrap();
    assert_eq!(stream.schema(), schema);
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    assert_eq!(scans.load(Ordering::SeqCst), 1);
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0]["blob"].as_binary::<i64>(), &values);
}

/// Managed blobs, in the table's own area and under a registered base, copy as
/// their bytes.
#[tokio::test]
async fn scan_blobs_as_logical_copies_managed_blobs() {
    let source_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let objects = TempDir::default();
    std::fs::create_dir_all(objects.std_path().join("_blobs")).unwrap();
    std::fs::write(objects.std_path().join("_blobs/adopted.blob"), b"payload").unwrap();
    let owned = vec![7; 100 * 1024];
    let mut bytes = BlobArrayBuilder::new(1);
    bytes.push_bytes(&owned).unwrap();
    let mut adopted = BlobDescriptorArrayBuilder::new("adopted");
    adopted
        .push(BlobDescriptor::Managed {
            base_id: Some(7),
            uri: "_blobs/adopted.blob".to_string(),
            offset: 1,
            size: 3,
        })
        .unwrap();
    let (adopted_field, adopted) = adopted.finish().unwrap().into_parts();
    let schema = Arc::new(managed_blob_schema(vec![
        blob_field("owned", true),
        adopted_field,
    ]));
    let batch = RecordBatch::try_new(schema, vec![bytes.finish().unwrap(), adopted]).unwrap();
    let source = Arc::new(
        write_blob_dataset(
            &source_dir,
            batch,
            vec![BasePath::new(
                7,
                objects.std_path().to_str().unwrap().to_string(),
                None,
                false,
            )],
        )
        .await,
    );
    let descriptors = source.scan().try_into_batch().await.unwrap();
    for (column, kind) in [
        ("owned", BlobKind::Managed),
        ("adopted", BlobKind::ManagedWithBase),
    ] {
        let kinds = descriptors[column].as_struct()["kind"].as_primitive::<UInt8Type>();
        assert_eq!(kinds.value(0), kind as u8, "{column}");
    }

    let target = copy_without_source(source, &target_dir).await;
    std::fs::remove_dir_all(objects.std_path()).unwrap();

    assert_eq!(
        read_blob_bytes(&target, |rows| rows["owned"].clone()).await,
        vec![Some(owned)]
    );
    assert_eq!(
        read_blob_bytes(&target, |rows| rows["adopted"].clone()).await,
        vec![Some(b"ayl".to_vec())]
    );
}

/// An External link under a registered base keeps naming the same object when
/// its name holds characters a URI escapes.
#[tokio::test]
async fn scan_blobs_as_logical_keeps_escaped_external_names() {
    let source_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let base = TempDir::default();
    // What a lost escape would name instead.
    std::fs::write(base.std_path().join("a"), b"wrong object").unwrap();
    let objects: Vec<_> = [
        ("a#b.bin", "hash"),
        ("a?b.bin", "query"),
        ("a%23b.bin", "percent"),
    ]
    .into_iter()
    // A Windows file name cannot hold `?`.
    .filter(|(name, _)| !(cfg!(windows) && name.contains('?')))
    .collect();
    let mut links = BlobArrayBuilder::new(objects.len());
    for &(name, payload) in &objects {
        let path = base.std_path().join(name);
        std::fs::write(&path, payload).unwrap();
        links
            .push_uri(url::Url::from_file_path(&path).unwrap().to_string())
            .unwrap();
    }
    let schema = Arc::new(Schema::new(vec![blob_field("blob", true)]));
    let batch = RecordBatch::try_new(schema, vec![links.finish().unwrap()]).unwrap();
    let source = write_blob_dataset(
        &source_dir,
        batch,
        vec![BasePath {
            id: 1,
            name: Some("external".to_string()),
            path: url::Url::from_directory_path(base.std_path())
                .unwrap()
                .to_string(),
            is_dataset_root: false,
        }],
    )
    .await;

    let target = copy_without_source(Arc::new(source), &target_dir).await;

    let expected: Vec<_> = objects
        .iter()
        .map(|(_, payload)| Some(payload.as_bytes().to_vec()))
        .collect();
    assert_eq!(
        read_blob_bytes(&target, |rows| rows["blob"].clone()).await,
        expected
    );
}

fn map_schema(value: Field) -> Arc<Schema> {
    let key = Field::new("key", DataType::Utf8, false);
    let entries = Field::new("entries", DataType::Struct(vec![key, value].into()), false);
    let attrs = Field::new("attrs", DataType::Map(Arc::new(entries), false), true);
    Arc::new(Schema::new(vec![attrs]))
}

fn fixed_size_list_struct_schema(value: Field) -> Arc<Schema> {
    let item = Field::new("item", DataType::Struct(vec![value].into()), false);
    let items = Field::new("items", DataType::FixedSizeList(Arc::new(item), 1), true);
    Arc::new(Schema::new(vec![items]))
}

/// Blob v2 nests only under Struct, List and LargeList, and from file version
/// 2.2 every blob is stored as Blob v2: both the writer and the commit refuse a
/// blob in a Map or FixedSizeList. A legacy blob in a 2.1 table stays allowed.
#[tokio::test]
async fn test_blob_in_map_or_fixed_size_list_is_rejected_from_v2_2() {
    fn assert_not_supported<T>(result: Result<T>) {
        assert!(
            matches!(result, Err(Error::NotSupported { .. })),
            "{:?}",
            result.err()
        );
    }
    let empty = |schema| RecordBatchIterator::new(std::iter::empty(), schema);
    let params = |mode, version| WriteParams {
        mode,
        data_storage_version: Some(version),
        ..Default::default()
    };
    let legacy_blob = Field::new("value", DataType::LargeBinary, true).with_metadata(
        HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]),
    );

    let column = Arc::new(Int32Array::from(vec![1])) as ArrayRef;
    let batch = RecordBatch::try_from_iter(["a", "b", "c", "d"].map(|name| (name, column.clone())))
        .unwrap();
    let test_dir = TempStrDir::default();
    let v2_2 = params(WriteMode::Create, LanceFileVersion::V2_2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &test_dir,
        Some(v2_2.clone()),
    )
    .await
    .unwrap();

    // The writer refuses legacy and prepared input alike.
    let prepared_blob = BlobDescriptorArrayBuilder::new("value").field().clone();
    for blob in [legacy_blob.clone(), prepared_blob.clone()] {
        let result = crate::dataset::fragment::write::FragmentCreateBuilder::new(&test_dir)
            .write_params(&v2_2)
            .write(empty(map_schema(blob)), None)
            .await;
        assert_not_supported(result);
    }
    let result = crate::dataset::fragment::write::FragmentCreateBuilder::new(&test_dir)
        .write_params(&v2_2)
        .write(empty(fixed_size_list_struct_schema(prepared_blob)), None)
        .await;
    let Err(err) = result else {
        panic!("Blob v2 in FixedSizeList should be rejected");
    };
    assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("nested in FixedSizeList field 'items'"),
        "{err}"
    );
    // A schema-only add writes no data file, so only the commit can refuse it.
    let result = dataset
        .add_columns(
            crate::dataset::NewColumnTransform::AllNulls(map_schema(blob_field("value", true))),
            None,
            None,
        )
        .await;
    assert_not_supported(result);
    // An empty overwrite restarts the field ids, so the nested blob takes the
    // id of column "d" and must not pass as a field the table already held.
    let result = Dataset::write(
        empty(map_schema(blob_field("value", true))),
        &test_dir,
        Some(params(WriteMode::Overwrite, LanceFileVersion::V2_2)),
    )
    .await;
    assert_not_supported(result);

    let test_dir = TempStrDir::default();
    let dataset = Dataset::write(
        empty(map_schema(legacy_blob)),
        &test_dir,
        Some(params(WriteMode::Create, LanceFileVersion::V2_1)),
    )
    .await
    .unwrap();
    let stream = Arc::new(dataset).scan_blobs_as_logical().await.unwrap();
    assert!(stream.try_collect::<Vec<_>>().await.unwrap().is_empty());
}

/// Marking an ordinary binary field nested in a Map as Blob v2 through the
/// metadata update API is rejected before the new manifest is published.
#[tokio::test]
async fn test_blob_v2_metadata_update_rejects_binary_in_map() {
    let test_dir = TempStrDir::default();
    let value = Field::new("value", DataType::Binary, true);
    let schema = map_schema(value);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![].into_iter().map(Ok), schema),
        &test_dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let value = dataset.schema().field("attrs.entries.value").unwrap();
    assert_eq!(value.data_type(), DataType::Binary);
    assert!(!value.is_blob_v2());
    let published_version = dataset.version_id();
    let published_manifest = dataset.manifest_location().path.clone();

    let err = dataset
        .update_field_metadata()
        .update(
            "attrs.entries.value",
            [(ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME)],
        )
        .unwrap()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");
    assert!(
        err.to_string().contains("nested in Map field 'attrs'"),
        "{err}"
    );

    let reopened = Dataset::open(&test_dir).await.unwrap();
    assert_eq!(reopened.version_id(), published_version);
    assert_eq!(
        reopened.latest_version_id().await.unwrap(),
        published_version
    );
    assert_eq!(reopened.manifest_location().path, published_manifest);
    let value = reopened.schema().field("attrs.entries.value").unwrap();
    assert!(!value.is_blob_v2());
    assert!(!value.metadata.contains_key(ARROW_EXT_NAME_KEY));
}

/// Compaction copies inline blob payloads into the new data files, with or
/// without Managed Blobs. It must read them with planned, coalesced reads, not
/// one storage request per row, and keep each payload on its own row when
/// packed and dedicated blobs sit between them.
#[rstest]
#[case::managed(true)]
#[case::unmanaged(false)]
#[tokio::test]
async fn test_compaction_reads_inline_blob_payloads_in_batches(#[case] managed: bool) {
    const FRAGMENTS: usize = 2;
    const ROWS_PER_FRAGMENT: usize = 64;
    const INLINE_SIZE: usize = 16;
    const PACKED_SIZE: usize = 1024;
    const DEDICATED_SIZE: usize = 8 * 1024;
    const INLINE_THRESHOLD: usize = 64;
    const DEDICATED_THRESHOLD: usize = 4 * 1024;

    let dataset_dir = TempStrDir::default();
    let kind = |row: usize| match row % 16 {
        15 => BlobKind::Dedicated,
        row if row % 4 == 1 => BlobKind::Packed,
        _ => BlobKind::Inline,
    };
    let payload = |row: usize| {
        let size = match kind(row) {
            BlobKind::Dedicated => DEDICATED_SIZE,
            BlobKind::Packed => PACKED_SIZE,
            _ => INLINE_SIZE,
        };
        vec![row as u8; size]
    };
    let inline_rows = (0..FRAGMENTS * ROWS_PER_FRAGMENT)
        .filter(|row| kind(*row) == BlobKind::Inline)
        .count();
    let metadata = if managed {
        HashMap::new()
    } else {
        HashMap::from([(MANAGED_BLOBS_META_KEY.to_string(), "false".to_string())])
    };
    let field = blob_field("blob", true);
    let mut field_metadata = field.metadata().clone();
    field_metadata.extend([
        (
            BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
            INLINE_THRESHOLD.to_string(),
        ),
        (
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
            DEDICATED_THRESHOLD.to_string(),
        ),
    ]);
    let schema = Arc::new(Schema::new_with_metadata(
        vec![field.with_metadata(field_metadata)],
        metadata,
    ));
    for fragment in 0..FRAGMENTS {
        let mut blobs = BlobArrayBuilder::new(ROWS_PER_FRAGMENT);
        for row in 0..ROWS_PER_FRAGMENT {
            blobs
                .push_bytes(payload(fragment * ROWS_PER_FRAGMENT + row))
                .unwrap();
        }
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &dataset_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                mode: if fragment == 0 {
                    WriteMode::Create
                } else {
                    WriteMode::Append
                },
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    let mut dataset = Dataset::open(&dataset_dir).await.unwrap();
    assert_eq!(dataset.manifest.fragments.len(), FRAGMENTS);
    let all_rows = (0..(FRAGMENTS * ROWS_PER_FRAGMENT) as u64).collect::<Vec<_>>();
    let blobs = Arc::new(dataset.clone())
        .take_blobs_by_indices(&all_rows, "blob")
        .await
        .unwrap();
    for (row, blob) in blobs.iter().enumerate() {
        let expected = match kind(row) {
            BlobKind::Inline => BlobKind::Inline,
            _ if managed => BlobKind::Managed,
            sidecar => sidecar,
        };
        assert_eq!(blob.as_ref().unwrap().kind(), expected, "row {row}");
    }

    let _ = dataset.table_state.storage.io_stats_incremental();
    crate::dataset::optimize::compact_files(&mut dataset, Default::default(), None)
        .await
        .unwrap();
    let stats = dataset.table_state.storage.io_stats_incremental();
    assert_eq!(dataset.manifest.fragments.len(), 1);
    assert!(
        stats.read_iops < inline_rows as u64,
        "expected coalesced inline payload reads, got {} read requests for {} inline rows",
        stats.read_iops,
        inline_rows
    );

    let mut scanner = dataset.scan();
    scanner.blob_handling(BlobHandling::AllBinary);
    let batch = scanner.try_into_batch().await.unwrap();
    let values = batch["blob"].as_binary::<i64>();
    assert_eq!(values.len(), FRAGMENTS * ROWS_PER_FRAGMENT);
    for (row, value) in values.iter().enumerate() {
        assert_eq!(value.unwrap(), payload(row).as_slice());
    }
}

use crate::dataset::transaction::UpdateMode;
use crate::dataset::write::merge_insert::MergeStats;
use crate::dataset::{
    MergeInsertBuilder, MergeInsertJob, Session, WhenMatched, WhenNotMatched, WriteDestination,
    prepare_blob_descriptors_for_target,
};
use crate::index::DatasetIndexExt;
use lance_index::{IndexType, scalar::ScalarIndexParams};
use lance_io::storage::providers::{local::FileStoreProvider, memory::MemoryStoreProvider};
use lance_io::storage::{
    CopyOptions as StorageCopyOptions, GetOptions as StorageGetOptions,
    GetResult as StorageGetResult, ListResult as StorageListResult,
    MultipartUpload as StorageMultipartUpload, ObjectMeta as StorageObjectMeta,
    PaginatedListOptions as StoragePaginatedListOptions,
    PaginatedListResult as StoragePaginatedListResult, Path as OsPath,
    PutMultipartOptions as StoragePutMultipartOptions, PutOptions as StoragePutOptions,
    PutPayload as StoragePutPayload, PutResult as StoragePutResult,
    RenameOptions as StorageRenameOptions, Result as StorageResult, StorageBackend as DynOs,
};
use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};
use lance_table_runtime::session::UnregisteredExternalBlobPolicy;

#[derive(Debug)]
struct PrefixStore {
    inner: Arc<dyn DynOs>,
    prefix: OsPath,
}

impl PrefixStore {
    fn new(inner: Arc<dyn DynOs>, prefix: OsPath) -> Self {
        Self { inner, prefix }
    }

    fn full(&self, location: &OsPath) -> OsPath {
        OsPath::from_iter(self.prefix.parts().chain(location.parts()))
    }

    fn strip(&self, location: &OsPath) -> OsPath {
        location
            .prefix_match(&self.prefix)
            .map(OsPath::from_iter)
            .unwrap_or_else(|| location.clone())
    }
}

impl std::fmt::Display for PrefixStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PrefixStore({}, {})", self.prefix, self.inner)
    }
}

#[async_trait::async_trait]
impl DynOs for PrefixStore {
    async fn put_opts(
        &self,
        location: &OsPath,
        payload: StoragePutPayload,
        opts: StoragePutOptions,
    ) -> StorageResult<StoragePutResult> {
        self.inner
            .put_opts(&self.full(location), payload, opts)
            .await
    }

    async fn put_multipart_opts(
        &self,
        location: &OsPath,
        opts: StoragePutMultipartOptions,
    ) -> StorageResult<Box<dyn StorageMultipartUpload>> {
        self.inner
            .put_multipart_opts(&self.full(location), opts)
            .await
    }

    async fn get_opts(
        &self,
        location: &OsPath,
        options: StorageGetOptions,
    ) -> StorageResult<StorageGetResult> {
        let mut res = self.inner.get_opts(&self.full(location), options).await?;
        res.meta.location = self.strip(&res.meta.location);
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &OsPath,
        ranges: &[std::ops::Range<u64>],
    ) -> StorageResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(&self.full(location), ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, StorageResult<OsPath>>,
    ) -> futures::stream::BoxStream<'static, StorageResult<OsPath>> {
        use futures::StreamExt;
        let prefix = self.prefix.clone();
        let mapped = locations
            .map(move |r| r.map(|p| OsPath::from_iter(prefix.parts().chain(p.parts()))))
            .boxed();
        let prefix = self.prefix.clone();
        self.inner
            .delete_stream(mapped)
            .map(move |r| r.map(|p| p.prefix_match(&prefix).map(OsPath::from_iter).unwrap_or(p)))
            .boxed()
    }

    fn list(
        &self,
        prefix: Option<&OsPath>,
    ) -> futures::stream::BoxStream<'static, StorageResult<StorageObjectMeta>> {
        use futures::StreamExt;
        let full = prefix
            .map(|p| self.full(p))
            .unwrap_or_else(|| self.prefix.clone());
        let strip_prefix = self.prefix.clone();
        self.inner
            .list(Some(&full))
            .map(move |r| {
                r.map(|mut m| {
                    m.location = m
                        .location
                        .prefix_match(&strip_prefix)
                        .map(OsPath::from_iter)
                        .unwrap_or(m.location);
                    m
                })
            })
            .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&OsPath>,
        offset: &OsPath,
    ) -> futures::stream::BoxStream<'static, StorageResult<StorageObjectMeta>> {
        use futures::StreamExt;
        let full = prefix
            .map(|p| self.full(p))
            .unwrap_or_else(|| self.prefix.clone());
        let full_offset = self.full(offset);
        let strip_prefix = self.prefix.clone();
        self.inner
            .list_with_offset(Some(&full), &full_offset)
            .map(move |r| {
                r.map(|mut m| {
                    m.location = m
                        .location
                        .prefix_match(&strip_prefix)
                        .map(OsPath::from_iter)
                        .unwrap_or(m.location);
                    m
                })
            })
            .boxed()
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&OsPath>,
    ) -> StorageResult<StorageListResult> {
        let full = prefix
            .map(|p| self.full(p))
            .unwrap_or_else(|| self.prefix.clone());
        let mut res = self.inner.list_with_delimiter(Some(&full)).await?;
        for obj in &mut res.objects {
            obj.location = self.strip(&obj.location);
        }
        for cp in &mut res.common_prefixes {
            *cp = self.strip(cp);
        }
        Ok(res)
    }

    async fn list_paginated(
        &self,
        _prefix: Option<&str>,
        _options: StoragePaginatedListOptions,
    ) -> StorageResult<StoragePaginatedListResult> {
        Err(lance_io::storage::Error::NotSupported {
            source: "PrefixStore list_paginated not supported".into(),
        })
    }

    async fn copy_opts(
        &self,
        from: &OsPath,
        to: &OsPath,
        opts: StorageCopyOptions,
    ) -> StorageResult<()> {
        self.inner
            .copy_opts(&self.full(from), &self.full(to), opts)
            .await
    }

    async fn rename_opts(
        &self,
        from: &OsPath,
        to: &OsPath,
        opts: StorageRenameOptions,
    ) -> StorageResult<()> {
        self.inner
            .rename_opts(&self.full(from), &self.full(to), opts)
            .await
    }
}

#[derive(Clone, Copy, Debug)]
enum BlobAt {
    Top,
    Struct,
    ListItem,
}

impl BlobAt {
    fn col(self) -> &'static str {
        match self {
            Self::Top => "blob",
            Self::Struct => "meta",
            Self::ListItem => "items",
        }
    }

    fn place(self, field: Field, col: ArrayRef) -> (Field, ArrayRef) {
        let (rows, f, name) = (col.len(), Arc::new(field), self.col());
        match self {
            Self::Top => (f.as_ref().clone(), col),
            Self::Struct => {
                let fs: arrow_schema::Fields = vec![f].into();
                let s = Arc::new(StructArray::new(fs.clone(), vec![col], None));
                (Field::new(name, DataType::Struct(fs), true), s)
            }
            Self::ListItem => {
                let off = OffsetBuffer::from_lengths(vec![1; rows]);
                let l = Arc::new(arrow_array::ListArray::new(f.clone(), off, col, None));
                (Field::new(name, DataType::List(f), true), l)
            }
        }
    }

    fn values(self, col: &ArrayRef) -> ArrayRef {
        match self {
            Self::Top => Arc::clone(col),
            Self::Struct => Arc::clone(&col.as_struct()["blob"]),
            Self::ListItem => Arc::clone(col.as_list::<i32>().values()),
        }
    }
}

struct FnWrapper<F>(F);
impl<F> std::fmt::Debug for FnWrapper<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FnWrapper")
    }
}
impl<F: Fn(Arc<dyn DynOs>) -> Arc<dyn DynOs> + Send + Sync> BackendWrapper for FnWrapper<F> {
    fn wrap(&self, _: &str, o: Arc<dyn DynOs>) -> Arc<dyn DynOs> {
        (self.0)(o)
    }
}

fn assert_err<T: std::fmt::Debug>(res: Result<T>, needle: &str) {
    let err = res.unwrap_err().to_string();
    assert!(err.contains(needle), "expected {needle:?} in {err}");
}

fn blob_batch(ids: &[i32], f: Field, c: ArrayRef, managed: bool) -> RecordBatch {
    let fs = vec![Field::new("id", DataType::Int32, false), f];
    let s = if managed {
        managed_blob_schema(fs)
    } else {
        Schema::new(fs)
    };
    let id_col: ArrayRef = Arc::new(Int32Array::from(ids.to_vec()));
    RecordBatch::try_new(Arc::new(s), vec![id_col, c]).unwrap()
}

fn put_blob(dir: &str, name: &str, bytes: &[u8]) {
    let d = std::path::Path::new(dir).join("_blobs");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join(name), bytes).unwrap();
}

fn with_bases(bases: &[(u32, &str)]) -> WriteParams {
    let b = bases
        .iter()
        .map(|&(id, p)| BasePath::new(id, p.into(), None, false))
        .collect();
    WriteParams {
        initial_bases: Some(b),
        ..Default::default()
    }
}

async fn try_write(
    dest: impl Into<WriteDestination<'_>>,
    batch: RecordBatch,
    mut p: WriteParams,
) -> Result<Dataset> {
    p.data_storage_version = Some(LanceFileVersion::V2_2);
    let s = batch.schema();
    Dataset::write(RecordBatchIterator::new([Ok(batch)], s), dest, Some(p)).await
}

async fn write_v2(uri: &str, batch: RecordBatch, p: WriteParams) -> Dataset {
    try_write(uri, batch, p).await.unwrap()
}

async fn try_append(ds: Dataset, batch: RecordBatch, mut p: WriteParams) -> Result<Dataset> {
    p.mode = WriteMode::Append;
    try_write(Arc::new(ds), batch, p).await
}

async fn scan_descs(ds: &Dataset) -> RecordBatch {
    let mut scan = ds.scan();
    scan.with_row_address();
    scan.try_into_batch().await.unwrap()
}

fn prep_batch(ids: &[i32], at: BlobAt, descs: Vec<BlobDescriptor>) -> RecordBatch {
    let mut b = BlobDescriptorArrayBuilder::new("blob");
    descs.into_iter().for_each(|d| b.push(d).unwrap());
    let (f, c) = b.finish().unwrap().into_parts();
    let (f, c) = at.place(f, c);
    blob_batch(ids, f, c, true)
}

fn prep_same(base_id: Option<u32>) -> RecordBatch {
    let d = BlobDescriptor::Managed {
        base_id,
        uri: "_blobs/same.blob".into(),
        offset: 0,
        size: 6,
    };
    prep_batch(&[1], BlobAt::Top, vec![d])
}

async fn seed_table(dir: &str, complete: bool, at: BlobAt, other: bool, p: WriteParams) -> Dataset {
    let (f, c) = if complete {
        let v = vec![Some(b"seed".to_vec()); 2];
        let a = complete_blob_v2_array(v, vec![None; 2], vec![None; 2], vec![None; 2], None);
        (complete_blob_v2_field("blob", true), a)
    } else {
        let mut b = BlobArrayBuilder::new(2);
        for _ in 0..2 {
            b.push_bytes(b"seed").unwrap();
        }
        (blob_field("blob", true), b.finish().unwrap())
    };
    let (f, c) = at.place(f, c);
    let mut fs = vec![Field::new("id", DataType::Int32, false), f];
    let mut cs: Vec<ArrayRef> = vec![Arc::new(Int32Array::from(vec![0, 1])), c];
    if other {
        fs.push(Field::new("other", DataType::Int32, true));
        cs.push(Arc::new(Int32Array::from(vec![6, 7])));
    }
    let batch = RecordBatch::try_new(Arc::new(managed_blob_schema(fs)), cs).unwrap();
    write_v2(dir, batch, p).await
}

fn merge_job(ds: Dataset, m: WhenMatched) -> MergeInsertJob {
    let mut b = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()]).unwrap();
    b.when_matched(m)
        .when_not_matched(WhenNotMatched::InsertAll);
    b.try_build().unwrap()
}

async fn try_merge(
    ds: Dataset,
    src: RecordBatch,
    m: WhenMatched,
) -> Result<(Arc<Dataset>, MergeStats)> {
    let s = src.schema();
    merge_job(ds, m)
        .execute_reader(RecordBatchIterator::new([Ok(src)], s))
        .await
}

async fn merge_rewrite(ds: Dataset, src: RecordBatch) -> (Arc<Dataset>, MergeStats) {
    let res = try_merge(ds, src, WhenMatched::UpdateAll).await.unwrap();
    let tx = res.0.read_transaction().await.unwrap().unwrap();
    let rw = UpdateMode::RewriteRows;
    assert!(matches!(tx.operation, Operation::Update { update_mode: Some(u), .. } if u == rw));
    res
}

async fn assert_rows(
    ds: &Dataset,
    at: BlobAt,
    exp: &[(i32, &[u8], Option<i32>)],
    uri_chk: Option<(&[i32], &str)>,
) {
    let mut scan = ds.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    let rows = scan.try_into_batch().await.unwrap();
    let (ids, blobs) = (
        rows["id"].as_primitive::<Int32Type>(),
        at.values(&rows[at.col()]),
    );
    let blobs = blobs.as_binary::<i64>();
    let other = rows
        .column_by_name("other")
        .map(|c| c.as_primitive::<Int32Type>());
    let got: HashMap<_, _> = (0..rows.num_rows())
        .map(|r| {
            (
                ids.value(r),
                (
                    blobs.value(r).to_vec(),
                    other.and_then(|c| c.is_valid(r).then(|| c.value(r))),
                ),
            )
        })
        .collect();
    let exp: HashMap<_, _> = exp.iter().map(|&(i, b, o)| (i, (b.to_vec(), o))).collect();
    assert_eq!(got, exp);

    if let Some((check_ids, uri)) = uri_chk {
        let rows = ds.scan().try_into_batch().await.unwrap();
        let (ids, vals) = (
            rows["id"].as_primitive::<Int32Type>(),
            at.values(&rows[at.col()]),
        );
        let d = vals.as_struct();
        for r in (0..rows.num_rows()).filter(|&r| check_ids.contains(&ids.value(r))) {
            let k = d["kind"].as_primitive::<UInt8Type>().value(r);
            let bid = d["blob_id"].as_primitive::<UInt32Type>().value(r);
            let u = d["blob_uri"].as_string::<i32>().value(r);
            assert_eq!((k, bid, u), (BlobKind::Managed as u8, 0, uri));
        }
    }
}

fn managed_src(dir: &TempStrDir, at: BlobAt, ids: &[i32], ranges: &[(u64, u64)]) -> RecordBatch {
    put_blob(dir.as_ref(), "adopted.blob", &vec![b'v'; 1000]);
    let ds = ranges
        .iter()
        .map(|&(offset, size)| BlobDescriptor::Managed {
            base_id: None,
            uri: "_blobs/adopted.blob".into(),
            offset,
            size,
        })
        .collect();
    prep_batch(ids, at, ds)
}

async fn adopt(src: &Arc<Dataset>, tgt: &Dataset, batch: RecordBatch) -> Result<RecordBatch> {
    prepare_blob_descriptors_for_target(src, tgt, batch, false).await
}

async fn index_id(ds: &mut Dataset) {
    let p = ScalarIndexParams::default();
    ds.create_index(&["id"], IndexType::BTree, None, &p, true)
        .await
        .unwrap();
}

#[rstest]
#[tokio::test]
async fn merge_insert_adopts_prepared_managed_references(
    #[values(false, true)] partial: bool,
    #[values(false, true)] complete: bool,
    #[values(BlobAt::Top, BlobAt::Struct, BlobAt::ListItem)] at: BlobAt,
    #[values(false, true)] indexed: bool,
) {
    let dir = TempStrDir::default();
    let mut ds = seed_table(&dir, complete, at, partial, WriteParams::default()).await;
    if indexed {
        index_id(&mut ds).await;
    }
    let src = managed_src(&dir, at, &[1, 2], &[(0, 400), (400, 200)]);
    let job = merge_job(ds.clone(), WhenMatched::UpdateAll);
    let plan = job
        .explain_plan(Some(src.schema().as_ref()), false)
        .await
        .unwrap();
    assert_eq!(plan.contains("IndexJoin"), indexed && !partial, "{plan}");
    let (ds, stats) = merge_rewrite(ds, src).await;
    assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (1, 1));
    let (v1, v2) = (vec![b'v'; 400], vec![b'v'; 200]);
    let exp = [
        (0, &b"seed"[..], partial.then_some(6)),
        (1, &v1, partial.then_some(7)),
        (2, &v2, None),
    ];
    assert_rows(&ds, at, &exp, Some((&[1, 2], "_blobs/adopted.blob"))).await;
}

#[tokio::test]
async fn merge_insert_prepared_sidecar_descriptor_and_logical_edge_cases() {
    let (dir, ext_dir) = (TempStrDir::default(), TempDir::default());
    let ext_file = ext_dir.std_path().join("external.bin");
    std::fs::write(&ext_file, b"0123456789").unwrap();
    let ext_uri = format!("file://{}", ext_dir.std_path().display());
    let mut ds = seed_table(&dir, false, BlobAt::Top, true, with_bases(&[(1, &ext_uri)])).await;
    let ver = ds.version().version;

    // 1. Prepared Packed/Dedicated sidecars are refused by both merge_insert and append.
    for (needle, desc) in [
        (
            "prepared Packed blob",
            BlobDescriptor::Packed {
                blob_id: 1,
                offset: 0,
                size: 4,
            },
        ),
        (
            "prepared Dedicated blob",
            BlobDescriptor::Dedicated {
                blob_id: 1,
                size: 4,
            },
        ),
    ] {
        let src = prep_batch(&[1], BlobAt::Top, vec![desc]);
        assert_err(
            try_merge(ds.clone(), src.clone(), WhenMatched::UpdateAll).await,
            needle,
        );
        assert_err(
            try_append(ds.clone(), src, WriteParams::default()).await,
            needle,
        );
    }
    assert_eq!(
        Dataset::open(dir.as_ref()).await.unwrap().version().version,
        ver
    );

    // 2. Insert-only indexed join adopts prepared references and keeps matched rows unchanged.
    index_id(&mut ds).await;
    let src = managed_src(&dir, BlobAt::Top, &[1, 2], &[(0, 400), (400, 200)]);
    let job = merge_job(ds.clone(), WhenMatched::DoNothing);
    assert!(
        job.explain_plan(Some(src.schema().as_ref()), false)
            .await
            .is_err()
    );
    let (ds, stats) = try_merge(ds, src, WhenMatched::DoNothing).await.unwrap();
    assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (0, 1));
    let v200 = vec![b'v'; 200];
    let exp1 = [
        (0, &b"seed"[..], Some(6)),
        (1, &b"seed"[..], Some(7)),
        (2, &v200, None),
    ];
    assert_rows(&ds, BlobAt::Top, &exp1, None).await;

    // 3. Descriptor layout input is refused by merge_insert.
    let desc = lance_table_runtime::blob::prepared_blob_batch_to_descriptors(&managed_src(
        &dir,
        BlobAt::Top,
        &[1],
        &[(0, 4)],
    ))
    .unwrap();
    assert_err(
        try_merge((*ds).clone(), desc, WhenMatched::UpdateAll).await,
        "descriptor layout",
    );

    // 4. Logical external byte range survives a partial-column merge_insert.
    let uri = format!("file://{}", ext_file.display());
    let arr = complete_blob_v2_array(
        vec![None],
        vec![Some(uri)],
        vec![Some(2)],
        vec![Some(3)],
        None,
    );
    let src2 = blob_batch(&[1], complete_blob_v2_field("blob", true), arr, false);
    let (ds, _) = merge_rewrite((*ds).clone(), src2).await;
    let exp2 = [
        (0, &b"seed"[..], Some(6)),
        (1, &b"234"[..], Some(7)),
        (2, &v200, None),
    ];
    assert_rows(&ds, BlobAt::Top, &exp2, None).await;
}

#[rstest]
#[tokio::test]
async fn prepare_blob_descriptors_for_target_adopts_sstable_without_payload_io(
    #[values(BlobAt::Top, BlobAt::Struct, BlobAt::ListItem)] at: BlobAt,
) {
    let (dir, ext_dir) = (TempStrDir::default(), TempDir::default());
    let base_uri = format!("file-object-store://{}", dir.as_str());
    let policy = Arc::new(std::sync::Mutex::new(ProxyBackendPolicy::new()));
    let pc = policy.clone();
    let wrap = Arc::new(FnWrapper(move |o| {
        Arc::new(ProxyBackend::new(o, pc.clone())) as Arc<dyn DynOs>
    }));
    let sp = StorageParams {
        backend_wrappers: vec![wrap],
        ..Default::default()
    };
    std::fs::write(ext_dir.std_path().join("ext.bin"), b"0123456789").unwrap();
    let ext_uri = format!("file://{}", ext_dir.std_path().display());

    let sess = Arc::new(Session::default());
    let bp = WriteParams {
        session: Some(sess.clone()),
        store_params: Some(sp.clone()),
        ..with_bases(&[(1, &ext_uri)])
    };
    let base_table = seed_table(&base_uri, false, at, false, bp).await;
    put_blob(dir.as_ref(), "sstable-adopted.blob", &vec![b'm'; 1000]);

    // SSTable registers base_id=1 -> base_uri and base_id=2 -> ext_uri (remapped to target id=1).
    let d1 = BlobDescriptor::Managed {
        base_id: Some(1),
        uri: "_blobs/sstable-adopted.blob".into(),
        offset: 10,
        size: 300,
    };
    let d2 = BlobDescriptor::Inline {
        data: Bytes::from_static(b"tiny"),
    };
    let d3 = BlobDescriptor::External {
        base_id: 2,
        uri: "ext.bin".into(),
        offset: 2,
        size: 4,
    };
    let sst_batch = prep_batch(&[1, 2, 3], at, vec![d1, d2, d3]);
    let sst_dir = std::path::Path::new(dir.as_ref()).join("_mem_wal/sstable_gen_1");
    let sst_uri = format!("file-object-store://{}", sst_dir.display());
    let sst_p = WriteParams {
        session: Some(sess),
        store_params: Some(sp),
        ..with_bases(&[(1, &base_uri), (2, &ext_uri)])
    };
    let sstable = Arc::new(write_v2(&sst_uri, sst_batch, sst_p).await);

    let blob_io = Arc::new(AtomicUsize::new(0));
    let c = blob_io.clone();
    policy.lock().unwrap().set_before_policy(
        "io",
        Arc::new(move |_, p| {
            if p.as_ref().ends_with("sstable-adopted.blob") {
                c.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }),
    );

    let descs = scan_descs(&sstable).await;
    let prep_addr = prepare_blob_descriptors_for_target(&sstable, &base_table, descs.clone(), true)
        .await
        .unwrap();
    assert_err(
        adopt(&sstable, &base_table, prep_addr).await,
        "prepared input layout",
    );

    let prepared = adopt(&sstable, &base_table, descs).await.unwrap();
    let (merged, stats) = merge_rewrite(base_table, prepared).await;
    assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (1, 2));
    assert_eq!(blob_io.load(Ordering::SeqCst), 0);

    policy.lock().unwrap().clear_before_policy("io");
    drop(sstable);
    std::fs::remove_dir_all(&sst_dir).unwrap();

    let m300 = vec![b'm'; 300];
    let exp = [
        (0, &b"seed"[..], None),
        (1, &m300, None),
        (2, b"tiny", None),
        (3, b"2345", None),
    ];
    assert_rows(
        &merged,
        at,
        &exp,
        Some((&[1], "_blobs/sstable-adopted.blob")),
    )
    .await;
}

#[tokio::test]
async fn cross_dataset_adoption_rejects_unowned_and_untrusted_stores() {
    #[derive(Debug)]
    struct RedirectingLocalProvider(OsPath);
    #[async_trait::async_trait]
    impl lance_io::storage::StorageProvider for RedirectingLocalProvider {
        async fn new_backend(
            &self,
            b: url::Url,
            p: &StorageParams,
        ) -> Result<lance_io::storage::BackendConfig> {
            let mut config = FileStoreProvider.new_backend(b, p).await?;
            config.backend = Arc::new(PrefixStore::new(config.backend, self.0.clone()));
            Ok(config)
        }
    }

    async fn check(src: Dataset, tgt: &Dataset) {
        let src = Arc::new(src);
        assert_err(
            adopt(&src, tgt, scan_descs(&src).await).await,
            "not owned by or registered on",
        );
    }
    let write_mem = |s: Arc<Session>, sp: StorageParams| {
        let p = WriteParams {
            session: Some(s),
            store_params: Some(sp),
            ..Default::default()
        };
        write_v2("memory://table", prep_same(None), p)
    };
    async fn check_base_pair(s1: Arc<Session>, s2: Arc<Session>, uri: &str) {
        let (d1, d2) = (TempStrDir::default(), TempStrDir::default());
        let mk = |d: String, s: Arc<Session>| {
            let mut p = with_bases(&[(7, uri)]);
            p.session = Some(s);
            p.base_store_params =
                Some(HashMap::from([(uri.to_string(), StorageParams::default())]));
            async move { write_v2(&d, prep_same(Some(7)), p).await }
        };
        check(mk(d1.to_string(), s1).await, &mk(d2.to_string(), s2).await).await;
    }

    // 1. Foreign managed base and external packed sidecar are rejected.
    let (tgt_dir, src_a, src_b, foreign) = (
        TempStrDir::default(),
        TempStrDir::default(),
        TempStrDir::default(),
        TempStrDir::default(),
    );
    let target = seed_table(&tgt_dir, false, BlobAt::Top, false, WriteParams::default()).await;
    put_blob(foreign.as_ref(), "same.blob", b"source");
    let ds_a = write_v2(
        src_a.as_ref(),
        prep_same(Some(1)),
        with_bases(&[(1, foreign.as_str())]),
    )
    .await;
    check(ds_a, &target).await;
    let mut b = BlobArrayBuilder::new(1);
    b.push_bytes(vec![b'p'; 100 * 1024]).unwrap();
    let ds_b = write_v2(
        src_b.as_ref(),
        blob_batch(&[1], blob_field("blob", true), b.finish().unwrap(), false),
        WriteParams::default(),
    )
    .await;
    check(ds_b, &target).await;

    // 2. Distinct memory:// stores (sessions, params, replaced provider).
    for mode in 0..3 {
        let s = Arc::new(Session::default());
        let src = write_mem(s.clone(), StorageParams::default()).await;
        let (ts, tp) = match mode {
            0 => (Arc::new(Session::default()), StorageParams::default()),
            1 => (
                s,
                StorageParams {
                    list_is_lexically_ordered: Some(true),
                    ..Default::default()
                },
            ),
            _ => {
                s.store_registry()
                    .insert("memory", Arc::new(MemoryStoreProvider));
                (s, StorageParams::default())
            }
        };
        check(src, &write_mem(ts, tp).await).await;
    }

    // 3. Distinct path-rewriting store wrappers at the same URI.
    let (d1, d2) = (TempStrDir::default(), TempStrDir::default());
    let mk_wrap = |d: &TempStrDir| {
        let root = OsPath::from_filesystem_path(d.as_str()).unwrap();
        let w = Arc::new(FnWrapper(move |o| {
            Arc::new(PrefixStore::new(o, root.clone())) as Arc<dyn DynOs>
        }));
        let sp = StorageParams {
            backend_wrappers: vec![w],
            ..Default::default()
        };
        write_v2(
            "file-object-store:///table",
            prep_same(None),
            WriteParams {
                store_params: Some(sp),
                ..Default::default()
            },
        )
    };
    check(mk_wrap(&d1).await, &mk_wrap(&d2).await).await;

    // 4. Custom/instance-local provider under known/custom schemes.
    for uri in [
        "s3://bucket/root",
        "file-object-store:///root",
        "custom://bucket/root",
    ] {
        let scheme = url::Url::parse(uri).unwrap().scheme().to_string();
        let sess = || {
            let s = Arc::new(Session::default());
            s.store_registry()
                .insert(&scheme, Arc::new(MemoryStoreProvider));
            s
        };
        check_base_pair(sess(), sess(), uri).await;
    }

    // 5. Custom provider delegating to built-in FileStoreProvider under a built-in scheme.
    let (b1, b2) = (TempStrDir::default(), TempStrDir::default());
    let redir = |b: &TempStrDir| {
        let s = Arc::new(Session::default());
        let p = OsPath::from_filesystem_path(b.as_str()).unwrap();
        s.store_registry()
            .insert("file-object-store", Arc::new(RedirectingLocalProvider(p)));
        s
    };
    check_base_pair(redir(&b1), redir(&b2), "file-object-store:///shared_root").await;
}

#[tokio::test]
async fn cross_dataset_adoption_target_base_and_unregistered_external_policy() {
    // 1. Primary-root adoption into a different target_base preserves when registered, rejects otherwise.
    for register_primary in [false, true] {
        let (primary, other) = (TempStrDir::default(), TempStrDir::default());
        let mut p = with_bases(&[(9, other.as_str())]);
        if register_primary {
            p.initial_bases.as_mut().unwrap().push(BasePath::new(
                1,
                primary.to_string(),
                None,
                true,
            ));
        }
        let table = write_v2(primary.as_str(), prep_same(None), p).await;
        put_blob(primary.as_str(), "same.blob", b"source");
        put_blob(other.as_str(), "same.blob", b"TARGET");

        let adopted = adopt(&Arc::new(table.clone()), &table, scan_descs(&table).await)
            .await
            .unwrap();
        let res = try_append(
            table,
            adopted,
            WriteParams {
                target_bases: Some(vec![9]),
                ..Default::default()
            },
        )
        .await;
        if register_primary {
            let vals = read_blob_bytes(&res.unwrap(), |b| b["blob"].clone()).await;
            assert_eq!(vals[1].as_deref(), Some(b"source".as_slice()));
        } else {
            assert_err(res, "no explicit base_id");
        }
    }

    // 2. Unregistered external blob adoption enforces target table & session policy.
    let (ext_dir, src_dir, tgt_dir) = (
        TempStrDir::default(),
        TempStrDir::default(),
        TempStrDir::default(),
    );
    let ext_file = std::path::Path::new(ext_dir.as_str()).join("ext.bin");
    std::fs::write(&ext_file, b"unregistered-ext").unwrap();
    let mut blobs = BlobArrayBuilder::new(1);
    blobs
        .push_uri(url::Url::from_file_path(&ext_file).unwrap().as_str())
        .unwrap();
    let allow_p = WriteParams {
        allow_external_blob_outside_bases: true,
        ..Default::default()
    };
    let src_batch = blob_batch(
        &[1],
        blob_field("blob", true),
        blobs.finish().unwrap(),
        true,
    );
    let source = Arc::new(write_v2(src_dir.as_str(), src_batch, allow_p.clone()).await);
    let default_tgt = seed_table(&tgt_dir, false, BlobAt::Top, true, WriteParams::default()).await;
    let descs = scan_descs(&source).await;

    assert_err(
        adopt(&source, &default_tgt, descs.clone()).await,
        "allow_external_blob_outside_bases=true",
    );

    let open = |sess: Option<Arc<Session>>| async {
        let mut b =
            DatasetBuilder::from_uri(tgt_dir.as_str()).with_allow_external_blob_outside_bases(true);
        if let Some(s) = sess {
            b = b.with_session(s);
        }
        b.load().await.unwrap()
    };
    let deny = Arc::new(
        Session::default()
            .with_unregistered_external_blob_policy(UnregisteredExternalBlobPolicy::Deny),
    );
    assert_err(
        adopt(&source, &open(Some(deny)).await, descs.clone()).await,
        "disallowed by the target session",
    );

    let allowed = open(None).await;
    let adopted = adopt(&source, &allowed, descs).await.unwrap();
    assert_err(
        try_append(allowed.clone(), adopted.clone(), WriteParams::default()).await,
        "base_id=0",
    );
    assert_err(
        try_merge(allowed.clone(), adopted.clone(), WhenMatched::UpdateAll).await,
        "base_id=0",
    );

    try_append(allowed, adopted, allow_p).await.unwrap();
    let vals = read_blob_bytes(&open(None).await, |b| b["blob"].clone()).await;
    assert_eq!(
        vals.last().unwrap().as_deref(),
        Some(b"unregistered-ext".as_slice())
    );
}
