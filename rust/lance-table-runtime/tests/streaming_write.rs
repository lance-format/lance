// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{Array, Int32Array, LargeListArray, ListArray, StructArray};
use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, cast::AsArray, record_batch};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use bytes::Bytes;
use futures::{TryStreamExt, stream};
use lance_core::cache::LanceCache;
use lance_core::datatypes::{BlobHandling, LANCE_UNENFORCED_PRIMARY_KEY_POSITION};
use lance_core::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_ID, Result, datatypes::BlobKind, datatypes::Schema,
    utils::address::RowAddress,
};
use lance_derive::async_trait;
use lance_file::blob_ref_summary::{FieldIdBlobRefSummary, ManagedBlobObject};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::{BackendConfig, StorageBackend};
use lance_io::storage::{
    CommitHandlerType, StorageOptionsAccessor, StorageParams, StorageProvider, StorageRegistry,
};
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_io::utils::CachedFileSize;
use lance_io::utils::testing::memory_backend;
use lance_table::feature_flags::FLAG_ZONE_WRITE_SEEDS;
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::BasePath;
use lance_table::format::index_seed::IndexSeedWriter;
use lance_table::transaction::{Operation, Transaction};
use lance_table_runtime::blob::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
use lance_table_runtime::blob::{
    BlobDescriptor, BlobDescriptorArrayBuilder, blob_leaf_paths, locate::StoredBlob,
    stored_blob_rows,
};
use lance_table_runtime::io::deletion::INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY;
use lance_table_runtime::write::open_update_writer;
use lance_table_runtime::{
    CommitBuilder, InsertBuilder, Table, TableBuilder, TableSession, WriteMode, WriteParams,
    WriteSeedHook,
};
use rstest::rstest;
use url::Url;

fn values(batch: &RecordBatch) -> &[i32] {
    batch["value"].as_primitive::<Int32Type>().values()
}

fn batch_stream(batch: RecordBatch) -> SendableRecordBatchStream {
    Box::pin(RecordBatchStreamAdapter::new(
        batch.schema(),
        stream::iter([Ok(batch)]),
    ))
}

#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::current(LanceFileVersion::V2_3)]
#[tokio::test]
async fn create_append_overwrite_and_reopen(#[case] version: LanceFileVersion) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let params = WriteParams {
        data_storage_version: Some(version),
        max_rows_per_file: 2,
        max_rows_per_group: 1,
        enable_stable_row_ids: true,
        ..Default::default()
    };

    let initial = record_batch!(("value", Int32, [0, 1, 2, 3, 4])).unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&params)
        .execute_stream(batch_stream(initial))
        .await
        .unwrap();
    assert_eq!(table.version_id(), 1);
    assert_eq!(table.count_fragments(), 3);
    assert_eq!(table.count_rows().await.unwrap(), 5);

    let last = table.get_fragments().pop().unwrap();
    let projection = table
        .schema()
        .project_preserve_system_columns(&["value", ROW_ID])
        .unwrap();
    let batch = last.take(&[0], &projection).await.unwrap();
    assert_eq!(values(&batch), &[4]);
    assert_eq!(batch[ROW_ID].as_primitive::<UInt64Type>().value(0), 4);

    let append_params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let append = record_batch!(("value", Int32, [5, 6])).unwrap();
    let reader = RecordBatchIterator::new([Ok(append.clone())], append.schema());
    let table = InsertBuilder::new(uri)
        .with_params(&append_params)
        .execute_stream(reader)
        .await
        .unwrap();
    assert_eq!(table.version_id(), 2);
    assert!(table.manifest().uses_stable_row_ids());
    let projection = table.schema().project(&["value"]).unwrap();
    let taken = table.take_rows(&[6, 0, 4], &projection).await.unwrap();
    assert_eq!(values(&taken), &[6, 0, 4]);

    let overwrite_params = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let replacement = record_batch!(("value", Int32, [99])).unwrap();
    InsertBuilder::new(&table)
        .with_params(&overwrite_params)
        .execute_stream(batch_stream(replacement))
        .await
        .unwrap();

    let reopened = Table::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), 3);
    assert_eq!(reopened.count_fragments(), 1);
    assert_eq!(reopened.count_rows().await.unwrap(), 1);
    let taken = reopened.take(&[0], reopened.schema()).await.unwrap();
    assert_eq!(values(&taken), &[99]);
    let initial = reopened.checkout_version(1).await.unwrap();
    assert_eq!(initial.count_rows().await.unwrap(), 5);
}

#[tokio::test]
async fn open_and_append_report_only_unsupported_feature_flags() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let uri = dir.path().to_str().unwrap();
    let batch = record_batch!(("value", Int32, [1, 2]))?;
    let table = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![batch.clone()])
        .await?;
    let mut manifest = table.manifest().clone();
    manifest.writer_feature_flags |= (1 << 61) | (1 << 63);

    // Writer-only requirements must not prevent opening the snapshot.
    let readable = TableBuilder::from_uri(uri)
        .with_serialized_manifest(&manifest.serialized())?
        .load()
        .await?;
    let error = InsertBuilder::new(&readable)
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("Unsupported flags: 2^61, 2^63."),
        "{error}"
    );

    manifest.reader_feature_flags |= 1 << 62;
    let error = TableBuilder::from_uri(uri)
        .with_serialized_manifest(&manifest.serialized())?
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("Unsupported flags: 2^62."),
        "{error}"
    );
    Ok(())
}

async fn check_blob_summaries(table: &Table, created: bool) -> Vec<FieldIdBlobRefSummary> {
    let store = table.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let mut names = table
        .schema()
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .collect::<Vec<_>>();
    names.push(ROW_ADDR);
    let mut projection = table
        .schema()
        .project_preserve_system_columns(&names)
        .unwrap();
    projection.fields = projection
        .fields
        .into_iter()
        .map(|f| BlobHandling::BlobsDescriptions.unload_if_needed(f))
        .collect();
    let mut summaries = Vec::new();
    for fragment in table.get_fragments() {
        let path = table
            .data_dir()
            .join(fragment.metadata().files[0].path.as_str());
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        store.io_stats_incremental();
        let reader = FileReader::try_open(
            file,
            None,
            Default::default(),
            &lance_core::cache::LanceCache::no_cache(),
            Default::default(),
        )
        .await
        .unwrap();
        let summary = reader
            .read_managed_blob_ref_summary()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            store.io_stats_incremental().read_iops,
            1,
            "one footer GET including the summary"
        );
        let rows = (0..fragment.fast_physical_rows().unwrap() as u32).collect::<Vec<_>>();
        let decoded = fragment.take(&rows, &projection).await.unwrap();
        let mut expected = FieldIdBlobRefSummary::new();
        for (id, path) in blob_leaf_paths(table.schema()) {
            let objects = expected.get_or_insert_default(id);
            for row in stored_blob_rows(&decoded, &path).unwrap() {
                if let (
                    _,
                    StoredBlob::Managed {
                        base_id,
                        uri,
                        position,
                        size,
                    },
                ) = row.unwrap()
                {
                    let object = ManagedBlobObject {
                        base_id,
                        blob_uri: uri.to_owned(),
                    };
                    let extent = objects.entry(object).or_default();
                    extent.max_end = extent.max_end.max(position + size);
                    if created {
                        extent.object_size = Some(
                            std::fs::metadata(std::path::Path::new(table.uri()).join(uri))
                                .unwrap()
                                .len(),
                        );
                    }
                }
            }
        }
        assert_eq!(summary, expected);
        summaries.push(summary);
    }
    summaries
}

#[tokio::test]
async fn managed_blob_summary_nested_packs_and_dedicated() {
    let dir = tempfile::tempdir().unwrap();
    let field = Arc::new(blob_field_with_options(
        "item",
        true,
        BlobFieldOptions::default()
            .with_inline_size_threshold(1)
            .with_dedicated_size_threshold(NonZeroUsize::new(8).unwrap()),
    ));
    let mut builder = BlobArrayBuilder::new(4);
    builder.push_bytes(b"pack").unwrap();
    builder.push_bytes(b"dedicated").unwrap();
    builder.push_empty().unwrap();
    builder.push_null().unwrap();
    let values = builder.finish().unwrap();
    let list = ListArray::new(
        field.clone(),
        OffsetBuffer::from_lengths([2, 2]),
        values.clone(),
        None,
    );
    let large = LargeListArray::new(field, OffsetBuffer::from_lengths([2, 2]), values, None);
    let nested = StructArray::from(vec![
        (
            Arc::new(Field::new("small", list.data_type().clone(), true)),
            Arc::new(list) as ArrayRef,
        ),
        (
            Arc::new(Field::new("large", large.data_type().clone(), true)),
            Arc::new(large) as ArrayRef,
        ),
    ]);
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![Field::new("nested", nested.data_type().clone(), true)],
        [(MANAGED_BLOBS_META_KEY.into(), "true".into())].into(),
    ));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(nested)]).unwrap();
    let table = InsertBuilder::new(dir.path().to_str().unwrap())
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            max_rows_per_file: 4,
            max_rows_per_group: 2,
            ..Default::default()
        })
        .execute_stream(RecordBatchIterator::new(
            [Ok(batch.clone()), Ok(batch.clone()), Ok(batch)],
            schema,
        ))
        .await
        .unwrap();
    let summaries = check_blob_summaries(&table, true).await;
    assert_eq!(summaries.len(), 2);
    for summary in summaries {
        assert_eq!(summary.len(), 2);
        assert!(summary.values().all(|objects| objects.len() >= 2));
        assert!(
            summary
                .values()
                .flatten()
                .any(|(_, extent)| extent.object_size.unwrap() > extent.max_end)
        );
    }
}

#[rstest]
#[case::single(1)]
#[case::multi(2)]
#[tokio::test]
async fn managed_blob_summary_reordered_update(#[case] batches: usize) -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let mut a = BlobDescriptorArrayBuilder::new("a");
    let mut b = BlobDescriptorArrayBuilder::new("b");
    for i in 0..batches {
        a.push(BlobDescriptor::Managed {
            base_id: None,
            uri: format!("_blobs/{i}.blob"),
            offset: 2,
            size: 5,
        })?;
        b.push(BlobDescriptor::Inline {
            data: "inline".into(),
        })?;
    }
    let (a_field, a) = a.finish()?.into_parts();
    let (b_field, b) = b.finish()?.into_parts();
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![a_field, b_field],
        [(MANAGED_BLOBS_META_KEY.into(), "true".into())].into(),
    ));
    let batch = RecordBatch::try_new(schema, vec![a, b])?;
    let table = InsertBuilder::new(dir.path().to_str().unwrap())
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        })
        .execute_stream(batch_stream(batch.clone()))
        .await?;
    let mut writer =
        open_update_writer(ConcreteFileVersion::V2_3, &table, table.schema(), false).await?;
    let swapped = batch.project(&[1, 0])?;
    for i in 0..batches {
        writer.write(&[swapped.slice(i, 1)]).await?;
    }
    let (_, mut data_file) = writer.finish().await?;
    let store = table.storage(None).await?;
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let path = table.data_dir().join(data_file.path.as_str());
    let reader = FileReader::try_open(
        scheduler
            .open_file(&path, &data_file.file_size_bytes)
            .await?,
        None,
        Default::default(),
        &lance_core::cache::LanceCache::no_cache(),
        Default::default(),
    )
    .await?;
    let mut stream = reader
        .read_stream(
            lance_io::ReadBatchParams::RangeFull,
            1,
            1,
            lance_encoding::decoder::FilterExpression::no_filter(),
        )
        .await?;
    let mut expected = FieldIdBlobRefSummary::new();
    while let Some(decoded) = stream.try_next().await? {
        for field in &reader.schema().fields {
            let objects = expected.get_or_insert_default(field.id);
            let descriptors = decoded[field.name.as_str()].as_struct();
            for row in 0..decoded.num_rows() {
                if let Some(StoredBlob::Managed {
                    base_id,
                    uri,
                    position,
                    size,
                }) = StoredBlob::parse(descriptors, row)?
                {
                    let extent = objects
                        .entry(ManagedBlobObject {
                            base_id,
                            blob_uri: uri.into(),
                        })
                        .or_default();
                    extent.max_end = extent.max_end.max(position + size);
                }
            }
        }
    }
    let a = reader.schema().field("a").unwrap().id;
    let b = reader.schema().field("b").unwrap().id;
    assert_eq!(expected.get(a).unwrap().len(), batches);
    assert!(expected.get(b).unwrap().is_empty());
    // Simulate an import swapping manifest IDs, leaving physical columns intact.
    let a_index = data_file.fields.iter().position(|id| *id == a).unwrap();
    let b_index = data_file.fields.iter().position(|id| *id == b).unwrap();
    Arc::make_mut(&mut data_file.fields).swap(a_index, b_index);
    let manifest_a = data_file.fields[a_index];
    let column = data_file.column_indices[a_index];
    let (file_ids, file_columns) =
        lance_file::versions::data_file_columns(ConcreteFileVersion::V2_3, reader.schema());
    let local_id = file_ids[file_columns.iter().position(|c| *c == column).unwrap()];
    let summary = reader.read_managed_blob_ref_summary().await?.unwrap();
    assert_eq!(summary, expected);
    assert_eq!(local_id, a);
    assert!(summary.get(manifest_a).unwrap().is_empty());
    assert_eq!(summary.get(local_id).unwrap().len(), batches);
    Ok(())
}

#[tokio::test]
async fn managed_blob_summary_omits_only_overflowing_fields() {
    let dir = tempfile::tempdir().unwrap();
    let mut many = BlobDescriptorArrayBuilder::new("many");
    let mut exact = BlobDescriptorArrayBuilder::new("exact");
    let mut one = BlobDescriptorArrayBuilder::new("one");
    for i in 0..4098 {
        for (column, index) in [(&mut many, i % 4097), (&mut exact, i % 4096), (&mut one, 0)] {
            column
                .push(BlobDescriptor::Managed {
                    base_id: None,
                    uri: format!("_blobs/{index}.blob"),
                    offset: i,
                    size: 1,
                })
                .unwrap();
        }
    }
    let (many_field, many) = many.finish().unwrap().into_parts();
    let (exact_field, exact) = exact.finish().unwrap().into_parts();
    let (one_field, one) = one.finish().unwrap().into_parts();
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![many_field, exact_field, one_field],
        [(MANAGED_BLOBS_META_KEY.into(), "true".into())].into(),
    ));
    let batch = RecordBatch::try_new(schema, vec![many, exact, one]).unwrap();
    let table = InsertBuilder::new(dir.path().to_str().unwrap())
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        })
        .execute_stream(batch_stream(batch.slice(0, 1)))
        .await
        .unwrap();
    let mut writer = open_update_writer(ConcreteFileVersion::V2_3, &table, table.schema(), false)
        .await
        .unwrap();
    // Cross the limit in a separate batch, then revisit an existing object.
    for (start, len) in [(0, 2048), (2048, 2048), (4096, 1), (4097, 1)] {
        writer.write(&[batch.slice(start, len)]).await.unwrap();
    }
    let (_, data_file) = writer.finish().await.unwrap();
    let store = table.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let path = table.data_dir().join(data_file.path.as_str());
    let metadata_size = data_file.file_metadata_size_bytes.unwrap().get();
    // Exclude both the summary and data pages from the opening tail read, and
    // defeat the small-file cache so any descriptor read is observable.
    assert!(data_file.file_size_bytes.get().unwrap().get() > store.block_size() as u64);
    let file = scheduler
        .open_file(&path, &data_file.file_size_bytes)
        .await
        .unwrap()
        .with_metadata_read_size(metadata_size as usize)
        .unwrap();
    store.io_stats_incremental();
    let reader = FileReader::try_open(
        file,
        None,
        Default::default(),
        &lance_core::cache::LanceCache::no_cache(),
        Default::default(),
    )
    .await
    .unwrap();
    let summary = reader
        .read_managed_blob_ref_summary()
        .await
        .unwrap()
        .unwrap();
    let stats = store.io_stats_incremental();
    assert_eq!(stats.read_iops, 2);
    assert_eq!(
        stats.read_bytes,
        metadata_size + reader.metadata().file_buffers[1].size
    );
    assert_eq!(summary.len(), 2);
    assert!(!summary.contains_key(table.schema().field("many").unwrap().id));
    assert_eq!(
        summary
            .get(table.schema().field("exact").unwrap().id)
            .unwrap()
            .len(),
        4096
    );
    let objects = summary
        .get(table.schema().field("one").unwrap().id)
        .unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects.values().next().unwrap().max_end, 4098);
}

#[tokio::test]
async fn managed_blob_summary_reused_ranges() {
    let dir = tempfile::tempdir().unwrap();
    let mut builder = BlobDescriptorArrayBuilder::new("blob");
    for (base_id, offset, size) in [(None, 10, 4), (Some(u32::MAX), 0, 2), (None, 1, 3)] {
        builder
            .push(BlobDescriptor::Managed {
                base_id,
                uri: "_blobs/shared.blob".into(),
                offset,
                size,
            })
            .unwrap();
    }
    let (field, array) = builder.finish().unwrap().into_parts();
    let schema = Arc::new(ArrowSchema::new_with_metadata(
        vec![field],
        [(MANAGED_BLOBS_META_KEY.into(), "true".into())].into(),
    ));
    let batch = RecordBatch::try_new(schema, vec![array]).unwrap();
    let uri = dir.path().to_str().unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(vec![BasePath::new(u32::MAX, uri.into(), None, true)]),
            ..Default::default()
        })
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    let summaries = check_blob_summaries(&table, false).await;
    let objects = summaries[0].values().next().unwrap();
    assert_eq!(objects.len(), 2);
    assert_eq!(
        objects
            .values()
            .map(|extent| extent.max_end)
            .collect::<Vec<_>>(),
        [14, 2]
    );
}

#[tokio::test]
async fn write_and_read_blob_storage_kinds() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("table");
    let external = dir.path().join("external");
    std::fs::create_dir(&external).unwrap();
    let payload_file = external.join("payload.bin");
    std::fs::write(&payload_file, b"external").unwrap();
    let external_uri = url::Url::from_file_path(payload_file).unwrap();
    let mut blobs = BlobArrayBuilder::new(5);
    blobs.push_bytes(b"tiny").unwrap();
    blobs.push_bytes(b"packed").unwrap();
    blobs.push_bytes(b"dedicated payload").unwrap();
    blobs.push_uri(external_uri.to_string()).unwrap();
    blobs.push_null().unwrap();
    let field = blob_field_with_options(
        "blob",
        true,
        BlobFieldOptions::default()
            .with_inline_size_threshold(4)
            .with_dedicated_size_threshold(NonZeroUsize::new(9).unwrap()),
    );
    let schema = ArrowSchema::new_with_metadata(
        vec![field],
        std::collections::HashMap::from([(
            lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
            "false".to_string(),
        )]),
    );
    let batch = RecordBatch::try_new(Arc::new(schema), vec![blobs.finish().unwrap()]).unwrap();
    let base_uri = url::Url::from_directory_path(&external)
        .unwrap()
        .to_string();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        max_rows_per_file: 3,
        initial_bases: Some(vec![BasePath::new(1, base_uri, None, false)]),
        ..Default::default()
    };
    let uri = output.to_str().unwrap();
    InsertBuilder::new(uri)
        .with_params(&params)
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    let table = Table::open(uri).await.unwrap();
    assert_eq!(table.count_fragments(), 2);
    let handles = table
        .take_blobs_by_indices(&[0, 1, 2, 3, 4], "blob")
        .await
        .unwrap();
    let expected: [(BlobKind, &[u8]); 4] = [
        (BlobKind::Inline, b"tiny"),
        (BlobKind::Packed, b"packed"),
        (BlobKind::Dedicated, b"dedicated payload"),
        (BlobKind::External, b"external"),
    ];
    for (handle, (kind, payload)) in handles.iter().zip(expected) {
        let handle = handle.as_ref().unwrap();
        assert_eq!(handle.kind(), kind);
        assert_eq!(handle.read().await.unwrap().as_ref(), payload);
    }
    assert_eq!(handles.len(), 5);
    assert!(handles[4].is_none());
    let summaries = check_blob_summaries(&table, false).await;
    assert!(
        summaries
            .iter()
            .all(|fields| fields.len() == 1 && fields.values().all(|objects| objects.is_empty()))
    );
}

#[rstest]
#[case::plain(false)]
#[case::with_primary_key_metadata(true)]
#[tokio::test]
async fn overlay_validates_primary_key_values(#[case] preserve_metadata: bool) -> Result<()> {
    let id = Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
        LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_string(),
        "1".to_string(),
    )]));
    let schema = ArrowSchema::new(vec![Field::new("value", DataType::Int32, true), id.clone()]);
    let initial = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from(vec![10])),
            Arc::new(Int32Array::from(vec![1])),
        ],
    )?;
    let table = InsertBuilder::new("memory://")
        .execute(vec![initial])
        .await?;
    let fragment = &table.get_fragments()[0];

    // The batch may declare id nullable, but its values must still be non-null.
    let mut writer = fragment.write_overlay(table.schema()).await?;
    let mut update = record_batch!((ROW_ADDR, UInt64, [0]), ("id", Int32, [2]))?;
    if preserve_metadata {
        update = update.with_schema(Arc::new(ArrowSchema::new(vec![
            ROW_ADDR_FIELD.clone(),
            id.with_nullable(true),
        ])))?;
    }
    writer.write_batch(&update).await?;
    let group = writer.finish().await?.unwrap();
    let updated = CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::DataOverlay {
                groups: vec![group],
            },
            None,
        ))
        .await?;
    let row = updated.take(&[0], updated.schema()).await?;
    assert_eq!(row["id"].as_primitive::<Int32Type>().value(0), 2);
    assert_eq!(values(&row), &[10]);

    let mut writer = fragment.write_overlay(table.schema()).await?;
    let invalid = record_batch!((ROW_ADDR, UInt64, [0]), ("id", Int32, [None::<i32>]))?
        .with_schema(update.schema())?;
    let err = Error::from(writer.write_batch(&invalid).await.unwrap_err());
    writer.abort().await;
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("`id` contained null values"),
        "{err}"
    );
    Ok(())
}

#[rstest]
#[case::external(0)]
#[case::inline(1024)]
#[tokio::test]
async fn publish_overlay_and_extend_deletions(#[case] max_inline_bytes: usize) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let params = WriteParams {
        max_rows_per_file: 4,
        data_storage_version: Some(LanceFileVersion::V2_3),
        ..Default::default()
    };
    let batch = record_batch!(("value", Int32, [0, 1, 2, 3, 4, 5])).unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&params)
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    let table = CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::UpdateConfig {
                config_updates: Some(lance_table::transaction::UpdateMap {
                    update_entries: vec![
                        (
                            INLINE_DELETIONS_MAX_BYTES_CONFIG_KEY.to_string(),
                            max_inline_bytes.to_string(),
                        )
                            .into(),
                    ],
                    replace: false,
                }),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: std::collections::HashMap::new(),
            },
            None,
        ))
        .await
        .unwrap();

    let fragment = &table.get_fragments()[0];
    let addresses =
        [0, 1, 2].map(|offset| u64::from(RowAddress::new_from_parts(fragment.id() as u32, offset)));
    let batch = record_batch!(
        (ROW_ADDR, UInt64, addresses.to_vec()),
        ("value", Int32, [10, 11, 12])
    )
    .unwrap();
    let mut overlay = fragment.write_overlay(table.schema()).await.unwrap();
    overlay.write_batch(&batch).await.unwrap();
    let group = overlay.finish().await.unwrap().unwrap();
    let table = CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::DataOverlay {
                groups: vec![group],
            },
            None,
        ))
        .await
        .unwrap();
    let taken = table.take(&[1, 2, 4], table.schema()).await.unwrap();
    assert_eq!(values(&taken), &[11, 12, 4]);

    let mut fragments = table.get_fragments().into_iter();
    let first = fragments.next().unwrap();
    let second = fragments.next().unwrap();
    let deleted_fragment_id = second.id() as u64;
    let staged = first.extend_deletions([1]).await.unwrap().unwrap();
    let staged = staged.extend_deletions([3]).await.unwrap().unwrap();
    let deletion = staged.metadata().deletion_file.as_ref().unwrap();
    assert_eq!(deletion.num_deleted_rows, Some(2));
    assert_eq!(deletion.is_inline(), max_inline_bytes > 0);
    assert!(second.extend_deletions([0, 1]).await.unwrap().is_none());
    let table = CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::Delete {
                updated_fragments: vec![staged.into()],
                deleted_fragment_ids: vec![deleted_fragment_id],
                predicate: "physical offsets".to_string(),
            },
            None,
        ))
        .await
        .unwrap();

    let latest = Table::open(uri).await.unwrap();
    assert_eq!(latest.version_id(), table.version_id());
    assert_eq!(latest.count_fragments(), 1);
    assert_eq!(latest.count_rows().await.unwrap(), 2);
    let taken = latest.take(&[1, 0], latest.schema()).await.unwrap();
    assert_eq!(values(&taken), &[12, 10]);
}

#[tokio::test]
async fn extend_deletions_rejects_offsets_outside_fragment() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let batch = record_batch!(("value", Int32, [0, 1, 2])).unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&WriteParams::default())
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    let fragment = &table.get_fragments()[0];

    // `u32::MAX` is what a negative Java `int` offset becomes in the JNI binding.
    for offsets in [vec![3], vec![0, 5], vec![u32::MAX]] {
        let err = fragment
            .clone()
            .extend_deletions(offsets.clone())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("out of range"),
            "{offsets:?}: {err}"
        );
    }

    let staged = fragment
        .clone()
        .extend_deletions([2])
        .await
        .unwrap()
        .unwrap();
    let deletion = staged.metadata().deletion_file.as_ref().unwrap();
    assert_eq!(deletion.num_deleted_rows, Some(1));
    let whole = fragment.clone().extend_deletions([0, 1, 2]).await.unwrap();
    assert!(whole.is_none());
}

#[derive(Debug)]
struct TestSeed {
    key: &'static str,
    sum: i32,
    bias: i32,
    flags: u64,
}

impl IndexSeedWriter for TestSeed {
    fn column_name(&self) -> &str {
        "value"
    }

    fn observe_batch(&mut self, values: &ArrayRef) -> Result<()> {
        self.sum += values
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .sum::<i32>();
        Ok(())
    }

    fn finish(&mut self) -> Result<Option<Bytes>> {
        let sum = std::mem::take(&mut self.sum) + self.bias;
        Ok(Some(Bytes::copy_from_slice(&sum.to_le_bytes())))
    }

    fn schema_metadata_key(&self) -> String {
        self.key.to_string()
    }

    fn schema_metadata_value(&self, buf_index: u32) -> String {
        buf_index.to_string()
    }

    fn required_feature_flags(&self) -> u64 {
        self.flags
    }
}

#[derive(Default)]
struct TestSeedHook(AtomicUsize);

#[lance_derive::async_trait]
impl WriteSeedHook for TestSeedHook {
    async fn seed_writers(
        &self,
        table: &Table,
        version: ConcreteFileVersion,
        schema: &Schema,
    ) -> Result<Vec<Box<dyn IndexSeedWriter>>> {
        assert_eq!(table.version_id(), 1);
        assert_eq!(version, ConcreteFileVersion::V2_3);
        assert_eq!(schema.field_id("value")?, table.schema().field_id("value")?);
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok([
            ("test.seed", 0, 0),
            ("test.seed.biased", 100, 0),
            ("test.seed.flagged", 0, FLAG_ZONE_WRITE_SEEDS),
        ]
        .map(|(key, bias, flags)| {
            Box::new(TestSeed {
                key,
                sum: 0,
                bias,
                flags,
            }) as Box<dyn IndexSeedWriter>
        })
        .into_iter()
        .collect())
    }
}

#[tokio::test]
async fn append_seeds_record_actual_buffer_ids_and_reset_between_fragments() {
    let hook = Arc::new(TestSeedHook::default());
    let params = WriteParams::with_storage_version(LanceFileVersion::V2_3);
    let batch = record_batch!(("value", Int32, [0])).unwrap();
    let table = InsertBuilder::new("memory://")
        .with_params(&params)
        .with_seed_hook(hook.clone())
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    assert_eq!(hook.0.load(Ordering::Relaxed), 0);

    let params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 2,
        ..Default::default()
    };
    let batch = record_batch!(("value", Int32, [1, 2, 4])).unwrap();
    let table = InsertBuilder::new(table)
        .with_params(&params)
        .with_seed_hook(hook.clone())
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    assert_eq!(hook.0.load(Ordering::Relaxed), 1);
    let store = table.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    assert_eq!(table.count_fragments(), 3);
    for (fragment, expected) in table.fragments()[1..].iter().zip([3i32, 4]) {
        let path = table.data_dir().join(fragment.files[0].path.as_str());
        let file = scheduler
            .open_file(&path, &CachedFileSize::unknown())
            .await
            .unwrap();
        let reader = FileReader::try_open(
            file,
            None,
            Default::default(),
            &lance_core::cache::LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let metadata = &reader.metadata().file_schema.metadata;
        let plain = metadata["test.seed"].parse().unwrap();
        let biased = metadata["test.seed.biased"].parse().unwrap();
        assert_ne!(plain, biased);
        assert!(!metadata.contains_key("test.seed.flagged"));
        assert_eq!(
            reader.read_global_buffer(plain).await.unwrap().as_ref(),
            &expected.to_le_bytes(),
        );
        assert_eq!(
            reader.read_global_buffer(biased).await.unwrap().as_ref(),
            &(expected + 100).to_le_bytes(),
        );
    }

    let params = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let batch = record_batch!(("value", Int32, [9])).unwrap();
    InsertBuilder::new(table)
        .with_params(&params)
        .with_seed_hook(hook.clone())
        .execute_stream(batch_stream(batch))
        .await
        .unwrap();
    assert_eq!(hook.0.load(Ordering::Relaxed), 1);
}

#[rstest]
#[case::batch(false)]
#[case::stream(true)]
#[tokio::test]
async fn write_uncommitted_fragments_returns_physical_artifacts_without_transaction(
    #[case] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();

    // Create initial table via write_uncommitted_fragments[_stream]
    let create_batch = record_batch!(("value", Int32, [1, 2])).unwrap();
    let create_params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };
    let created = if streaming {
        InsertBuilder::new(uri)
            .with_params(&create_params)
            .write_uncommitted_fragments_stream(batch_stream(create_batch))
            .await
            .unwrap()
    } else {
        InsertBuilder::new(uri)
            .with_params(&create_params)
            .write_uncommitted_fragments(vec![create_batch])
            .await
            .unwrap()
    };
    assert_eq!(created.mode, WriteMode::Create);
    assert_eq!(created.storage_version, ConcreteFileVersion::V2_1);
    assert_eq!(created.fragments.len(), 1);
    assert!(created.schema.field("value").is_some());

    let table = CommitBuilder::new(uri)
        .with_storage_format(LanceFileVersion::V2_1)
        .execute(Transaction::new(
            0,
            Operation::Overwrite {
                schema: created.schema,
                fragments: created.fragments,
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap();
    let table = Arc::new(table);

    // Append via write_uncommitted_fragments[_stream] and verify it inherits V2_1 and table schema
    let append_batch = record_batch!(("value", Int32, [3, 4, 5])).unwrap();
    let append_params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 2,
        ..Default::default()
    };
    let appended = if streaming {
        InsertBuilder::new(table.clone())
            .with_params(&append_params)
            .write_uncommitted_fragments_stream(batch_stream(append_batch))
            .await
            .unwrap()
    } else {
        InsertBuilder::new(table.clone())
            .with_params(&append_params)
            .write_uncommitted_fragments(vec![append_batch])
            .await
            .unwrap()
    };
    assert_eq!(appended.mode, WriteMode::Append);
    assert_eq!(appended.storage_version, ConcreteFileVersion::V2_1);
    assert_eq!(appended.fragments.len(), 2);
    for fragment in &appended.fragments {
        assert_eq!(
            fragment.files[0].file_version().unwrap(),
            ConcreteFileVersion::V2_1
        );
    }
    // Table version hasn't changed yet.
    assert_eq!(Table::open(uri).await.unwrap().version_id(), 1);

    let committed = CommitBuilder::new(table.clone())
        .execute(Transaction::new(
            table.version_id(),
            Operation::Append {
                fragments: appended.fragments,
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 2);
    assert_eq!(committed.count_rows().await.unwrap(), 5);
}

#[rstest]
#[case::single(false)]
#[case::multi(true)]
#[tokio::test]
async fn fragment_create_builder_inherits_effective_write_version_on_append(#[case] multi: bool) {
    use arrow_array::Decimal32Array;
    use lance_table_runtime::fragment::FragmentCreateBuilder;

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();

    // Decimal32 requires 2.3; stable_file_version() is 2.2, so Append without
    // explicit data_storage_version must inherit 2.3 from the existing table.
    let decimals = Decimal32Array::from(vec![10, 20])
        .with_precision_and_scale(9, 2)
        .unwrap();
    let initial = RecordBatch::try_from_iter([("d", Arc::new(decimals) as ArrayRef)]).unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&WriteParams::with_storage_version(LanceFileVersion::V2_3))
        .execute(vec![initial])
        .await
        .unwrap();

    let next_decimals = Decimal32Array::from(vec![30])
        .with_precision_and_scale(9, 2)
        .unwrap();
    let append = RecordBatch::try_from_iter([("d", Arc::new(next_decimals) as ArrayRef)]).unwrap();
    let append_params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let builder = FragmentCreateBuilder::new(uri).write_params(&append_params);
    let fragments = if multi {
        builder.write_fragments(batch_stream(append)).await.unwrap()
    } else {
        vec![builder.write(batch_stream(append), None).await.unwrap()]
    };
    assert_eq!(fragments.len(), 1);
    assert_eq!(
        fragments[0].files[0].file_version().unwrap(),
        ConcreteFileVersion::V2_3
    );

    let committed = CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::Append { fragments },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(committed.count_rows().await.unwrap(), 3);
}

#[rstest]
#[case::v1_single(LanceFileVersion::Legacy, false)]
#[case::v1_multi(LanceFileVersion::Legacy, true)]
#[case::v2_0_single(LanceFileVersion::V2_0, false)]
#[case::v2_0_multi(LanceFileVersion::V2_0, true)]
#[case::v2_1_single(LanceFileVersion::V2_1, false)]
#[case::v2_1_multi(LanceFileVersion::V2_1, true)]
#[tokio::test]
async fn fragment_create_builder_rejects_blob_v2_before_v2_2(
    #[case] version: LanceFileVersion,
    #[case] multi: bool,
) {
    use lance_table_runtime::blob::blob_field;
    use lance_table_runtime::fragment::FragmentCreateBuilder;

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_bytes(b"hello").unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![blob_field("b", true)])),
        vec![blobs.finish().unwrap()],
    )
    .unwrap();

    let params = WriteParams::with_storage_version(version);
    let builder = FragmentCreateBuilder::new(uri).write_params(&params);
    let err = if multi {
        builder
            .write_fragments(batch_stream(batch))
            .await
            .unwrap_err()
    } else {
        builder.write(batch_stream(batch), None).await.unwrap_err()
    };
    assert!(
        err.to_string()
            .contains("Blob v2 requires file version >= 2.2"),
        "{err}"
    );
}

#[tokio::test]
async fn fragment_create_builder_allows_explicit_legacy_version_on_v2_table() {
    use lance_table_runtime::fragment::FragmentCreateBuilder;

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let batch = record_batch!(("id", Int32, [1, 2])).unwrap();
    InsertBuilder::new(uri)
        .with_params(&WriteParams::with_storage_version(LanceFileVersion::V2_2))
        .execute_stream(batch_stream(batch.clone()))
        .await
        .unwrap();

    // Without an explicit data_storage_version, append inherits V2_2.
    let inherited = FragmentCreateBuilder::new(uri)
        .write_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .write(batch_stream(batch.clone()), None)
        .await
        .unwrap();
    assert_eq!(
        inherited.files[0].file_version().unwrap(),
        ConcreteFileVersion::V2_2
    );

    // Explicit data_storage_version override still writes V1 fragments for callers that
    // pass them to overwrite or test commit-time version-mixing checks.
    let legacy = FragmentCreateBuilder::new(uri)
        .write_params(&WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        })
        .write(batch_stream(batch), None)
        .await
        .unwrap();
    assert_eq!(
        legacy.files[0].file_version().unwrap(),
        ConcreteFileVersion::V1
    );
}

#[tokio::test]
async fn fragment_create_builder_write_resolves_existing_external_blob_bases() {
    use lance_table_runtime::blob::blob_field;
    use lance_table_runtime::fragment::FragmentCreateBuilder;

    let dir = tempfile::tempdir().unwrap();
    let table_dir = dir.path().join("table");
    let external = dir.path().join("external");
    std::fs::create_dir(&external).unwrap();
    let payload_file = external.join("clip.bin");
    std::fs::write(&payload_file, b"external-payload").unwrap();
    let external_uri = url::Url::from_file_path(&payload_file).unwrap().to_string();
    let base_uri = url::Url::from_directory_path(&external)
        .unwrap()
        .to_string();

    let mut blobs = BlobArrayBuilder::new(1);
    blobs.push_uri(&external_uri).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![blob_field("b", true)]));
    let initial = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let uri = table_dir.to_str().unwrap();
    let table = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(vec![BasePath::new(1, base_uri.clone(), None, false)]),
            ..Default::default()
        })
        .execute_stream(batch_stream(initial))
        .await
        .unwrap();

    let mut append_blobs = BlobArrayBuilder::new(1);
    append_blobs.push_uri(&external_uri).unwrap();
    let append_batch = RecordBatch::try_new(schema, vec![append_blobs.finish().unwrap()]).unwrap();
    let append_params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    }
    .with_base_store_params(base_uri.clone(), StorageParams::default());
    let fragment = FragmentCreateBuilder::new(uri)
        .write_params(&append_params)
        .write(batch_stream(append_batch), None)
        .await
        .unwrap();

    let committed = CommitBuilder::new(&table)
        .execute(Transaction::new(
            table.version_id(),
            Operation::Append {
                fragments: vec![fragment],
            },
            None,
        ))
        .await
        .unwrap();
    let reopened = TableBuilder::from_uri(uri)
        .with_base_store_params(base_uri, StorageParams::default())
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), committed.version_id());
    let handles = reopened.take_blobs_by_indices(&[1], "b").await.unwrap();
    assert_eq!(
        handles[0].as_ref().unwrap().read().await.unwrap().as_ref(),
        b"external-payload"
    );
}

const TENANT_TABLE: &str = "tenant://bucket/table";
const TENANT_BASE: &str = "tenant://bucket/cold/base1";

/// Keeps a separate store per `tenant` option, the way credentials or endpoints
/// select an account. A file written with the wrong options cannot be read back.
#[derive(Debug, Default)]
struct TenantProvider(Mutex<HashMap<String, Arc<dyn StorageBackend>>>);

impl TenantProvider {
    fn tenant(options: Option<&HashMap<String, String>>) -> String {
        options
            .and_then(|options| options.get("tenant").cloned())
            .unwrap_or_else(|| "ambient".to_string())
    }

    fn backend(&self, tenant: &str) -> Arc<dyn StorageBackend> {
        self.0
            .lock()
            .unwrap()
            .entry(tenant.to_string())
            .or_insert_with(memory_backend)
            .clone()
    }

    async fn base_files(&self, tenant: &str) -> usize {
        let prefix = "cold/base1".into();
        let files = self.backend(tenant).list(Some(&prefix));
        files.try_collect::<Vec<_>>().await.unwrap().len()
    }
}

#[async_trait]
impl StorageProvider for TenantProvider {
    async fn new_backend(&self, url: Url, params: &StorageParams) -> Result<BackendConfig> {
        let tenant = Self::tenant(params.storage_options());
        let mut config = BackendConfig::new(self.backend(&tenant), url.scheme());
        config.list_is_lexically_ordered = true;
        config.io_parallelism = 4;
        Ok(config)
    }

    fn calculate_storage_prefix(
        &self,
        url: &Url,
        options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        Ok(format!(
            "tenant${}@{}",
            url.authority(),
            Self::tenant(options)
        ))
    }

    fn commit_handler(&self) -> Option<CommitHandlerType> {
        Some(CommitHandlerType::ConditionalPut)
    }
}

fn tenant_session() -> (Arc<TenantProvider>, Arc<TableSession>) {
    let provider = Arc::new(TenantProvider::default());
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("tenant", provider.clone());
    let session =
        TableSession::with_caches(LanceCache::no_cache(), LanceCache::no_cache(), registry);
    (provider, Arc::new(session))
}

fn tenant_params(options: &[(&str, &str)]) -> StorageParams {
    let options = options
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            options,
        ))),
        ..Default::default()
    }
}

/// Writing onto an open table must put the files where that table reads them.
#[rstest]
#[case::table_options(&[("tenant", "hot")], None, "hot")]
#[case::base_scoped_options(&[("tenant", "hot"), ("base_1.tenant", "cold")], None, "cold")]
#[case::base_params(&[("tenant", "hot")], Some(TENANT_BASE), "cold")]
#[case::base_params_prefix(&[("tenant", "hot")], Some("tenant://bucket/cold"), "cold")]
#[tokio::test]
async fn target_base_write_uses_open_table_bindings(
    #[case] options: &[(&str, &str)],
    #[case] base_params_uri: Option<&str>,
    #[case] expected_tenant: &str,
    #[values(WriteMode::Append, WriteMode::Overwrite)] mode: WriteMode,
    #[values(true, false)] pass_session: bool,
) {
    let (provider, session) = tenant_session();
    let batch = record_batch!(("value", Int32, [1, 2])).unwrap();
    InsertBuilder::new(TENANT_TABLE)
        .with_params(&WriteParams {
            session: Some(session.clone()),
            store_params: Some(tenant_params(options)),
            initial_bases: Some(vec![BasePath::new(1, TENANT_BASE.to_string(), None, false)]),
            ..Default::default()
        })
        .execute(vec![batch.clone()])
        .await
        .unwrap();

    let mut builder = TableBuilder::from_uri(TENANT_TABLE)
        .with_session(session.clone())
        .with_store_params(tenant_params(options));
    if let Some(uri) = base_params_uri {
        builder = builder.with_base_store_params(uri, tenant_params(&[("tenant", "cold")]));
    }
    let table = builder.clone().load().await.unwrap();
    let write_params = WriteParams {
        mode,
        session: pass_session.then_some(session),
        target_bases: Some(vec![1]),
        ..Default::default()
    };
    InsertBuilder::new(&table)
        .with_params(&write_params)
        .execute(vec![batch])
        .await
        .unwrap();

    assert_eq!(provider.base_files(expected_tenant).await, 1);
    let table = builder.load().await.unwrap();
    let last = table.get_fragments().pop().unwrap();
    let rows = last.take(&[0, 1], table.schema()).await.unwrap();
    assert_eq!(values(&rows), &[1, 2]);
}

/// A write by URI matches `base_store_params` prefixes as the reader does.
#[rstest]
#[case::bucket("tenant://bucket")]
#[case::parent("tenant://bucket/cold")]
#[case::trailing_slash("tenant://bucket/cold/base1/")]
#[tokio::test]
async fn target_base_write_matches_base_params_prefix(#[case] prefix: &str) {
    let (provider, session) = tenant_session();
    let batch = record_batch!(("value", Int32, [1, 2])).unwrap();
    let params = WriteParams {
        session: Some(session),
        store_params: Some(tenant_params(&[("tenant", "hot")])),
        initial_bases: Some(vec![BasePath::new(1, TENANT_BASE.to_string(), None, false)]),
        target_bases: Some(vec![1]),
        ..Default::default()
    }
    .with_base_store_params(prefix, tenant_params(&[("tenant", "cold")]));
    let table = InsertBuilder::new(TENANT_TABLE)
        .with_params(&params)
        .execute(vec![batch])
        .await
        .unwrap();

    assert_eq!(provider.base_files("cold").await, 1);
    let fragment = table.get_fragments().pop().unwrap();
    let rows = fragment.take(&[0, 1], table.schema()).await.unwrap();
    assert_eq!(values(&rows), &[1, 2]);
}

/// A child base nested under another base keeps its own binding, whichever
/// base the table lists first.
#[rstest]
#[tokio::test]
async fn target_base_write_keeps_nested_base_binding(#[values(1, 2)] first_base: u32) {
    let (provider, session) = tenant_session();
    let batch = record_batch!(("value", Int32, [1, 2])).unwrap();
    let options = tenant_params(&[("tenant", "ambient"), ("base_1.tenant", "parent")]);
    InsertBuilder::new(TENANT_TABLE)
        .with_params(&WriteParams {
            session: Some(session.clone()),
            store_params: Some(options.clone()),
            initial_bases: Some(vec![
                BasePath::new(1, "tenant://bucket/cold".to_string(), None, false),
                BasePath::new(2, TENANT_BASE.to_string(), None, false),
            ]),
            ..Default::default()
        })
        .execute(vec![batch.clone()])
        .await
        .unwrap();

    let builder = TableBuilder::from_uri(TENANT_TABLE)
        .with_session(session.clone())
        .with_store_params(options);
    let mut table = None;
    for _ in 0..256 {
        let loaded = builder.clone().load().await.unwrap();
        if loaded.manifest.base_paths.values().next().unwrap().id == first_base {
            table = Some(loaded);
            break;
        }
    }
    let table = table.expect("table listing the requested base first");
    let written = InsertBuilder::new(&table)
        .with_params(&WriteParams {
            mode: WriteMode::Overwrite,
            session: Some(session),
            target_bases: Some(vec![2]),
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();

    assert_eq!(provider.base_files("ambient").await, 1);
    assert_eq!(provider.base_files("parent").await, 0);
    let last = written.get_fragments().pop().unwrap();
    let rows = last.take(&[0, 1], written.schema()).await.unwrap();
    assert_eq!(values(&rows), &[1, 2]);
}

/// A write-level prefix binding does not override the table's more specific
/// exact binding, since the committed table keeps reading with the exact one.
#[tokio::test]
async fn target_base_write_prefers_table_exact_binding_over_write_prefix() {
    let (provider, session) = tenant_session();
    let batch = record_batch!(("value", Int32, [1, 2])).unwrap();
    InsertBuilder::new(TENANT_TABLE)
        .with_params(&WriteParams {
            session: Some(session.clone()),
            store_params: Some(tenant_params(&[("tenant", "hot")])),
            initial_bases: Some(vec![BasePath::new(1, TENANT_BASE.to_string(), None, false)]),
            ..Default::default()
        })
        .execute(vec![batch.clone()])
        .await
        .unwrap();
    let table = TableBuilder::from_uri(TENANT_TABLE)
        .with_session(session.clone())
        .with_store_params(tenant_params(&[("tenant", "hot")]))
        .with_base_store_params(TENANT_BASE, tenant_params(&[("tenant", "old")]))
        .load()
        .await
        .unwrap();
    let write_params = WriteParams {
        mode: WriteMode::Overwrite,
        session: Some(session),
        store_params: Some(tenant_params(&[("tenant", "old")])),
        target_bases: Some(vec![1]),
        ..Default::default()
    }
    .with_base_store_params("tenant://bucket/cold", tenant_params(&[("tenant", "new")]));
    let written = InsertBuilder::new(&table)
        .with_params(&write_params)
        .execute(vec![batch])
        .await
        .unwrap();

    assert_eq!(provider.base_files("old").await, 1);
    assert_eq!(provider.base_files("new").await, 0);
    let last = written.get_fragments().pop().unwrap();
    let rows = last.take(&[0, 1], written.schema()).await.unwrap();
    assert_eq!(values(&rows), &[1, 2]);
}
