// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ListArray, RecordBatch, RecordBatchIterator, StringArray, StructArray, UInt8Array,
    UInt32Array, UInt64Array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use lance_core::datatypes::{BLOB_V2_DESC_FIELDS, BlobKind};
use lance_core::utils::blob::blob_path;
use lance_core::utils::tempfile::TempStdDir;
use lance_core::{Error, Result};

use lance_io::storage::Path;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};

use super::locate::{BlobLocator, StoredBlob, data_file_key_from_path};
use super::test_util::create_multi_base_blob_v2_fixture;
use crate::Dataset;
use lance_table_runtime::blob::thresholds::INLINE_MAX;

mod policies;

#[tokio::test]
async fn selected_list_blob_descriptors_keep_root_fragment_and_leaf_identity() {
    let mut values = crate::blob::BlobArrayBuilder::new(4);
    values.push_bytes(b"first").unwrap();
    values.push_bytes(b"selected").unwrap();
    values.push_null().unwrap();
    values.push_bytes(Vec::new()).unwrap();
    let item = Arc::new(crate::blob::blob_field("item", true));
    let list = ListArray::try_new(
        item.clone(),
        OffsetBuffer::new(vec![0, 2, 2, 4].into()),
        values.finish().unwrap(),
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "attachments",
        arrow_schema::DataType::List(item),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list)]).unwrap();
    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dir,
        Some(crate::dataset::WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 3);
    let field_id = dataset.schema().field("attachments").unwrap().children[0].id as u32;
    let batch = dataset
        .scan()
        .project(&["attachments"])
        .unwrap()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let list = batch["attachments"].as_list::<i32>();
    assert!(list.is_null(1));
    let selected = arrow_select::take::take(
        list.values().as_ref(),
        &UInt32Array::from(vec![1, 2, 3, 1]),
        None,
    )
    .unwrap();
    let addresses = batch["_rowaddr"].as_primitive::<arrow_array::types::UInt64Type>();
    let fragments = [0, 2, 2, 0].map(|row| {
        lance_core::utils::address::RowAddress::from(addresses.value(row)).fragment_id()
    });
    let handles = dataset
        .open_blob_files(field_id, &fragments, selected.as_struct())
        .await
        .unwrap();
    let results = lance_table_runtime::blob::read_blob_files(handles.iter().map(Option::as_ref))
        .execute()
        .await
        .unwrap();
    let actual = results
        .iter()
        .map(|result| result.data.as_deref())
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        vec![
            Some(b"selected".as_slice()),
            None,
            Some(b"".as_slice()),
            Some(b"selected".as_slice())
        ]
    );
}

#[tokio::test]
async fn scanned_descriptors_open_handles_without_descriptor_or_payload_io() {
    let fixture = create_multi_base_blob_v2_fixture(b"abcdefgh".to_vec(), None, false).await;
    let dataset = &fixture.dataset;
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let batch = dataset
        .scan()
        .project(&["blob"])
        .unwrap()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let descriptions = batch["blob"].as_struct();
    let addresses = batch["_rowaddr"].as_primitive::<arrow_array::types::UInt64Type>();
    let selected =
        arrow_select::take::take(descriptions, &UInt32Array::from(vec![1, 0, 1]), None).unwrap();
    let fragments = [1, 0, 1]
        .map(|i| lance_core::utils::address::RowAddress::from(addresses.value(i)).fragment_id());
    let store = dataset.object_store(Some(1)).await.unwrap();
    let _ = store.io_stats_incremental();
    let handles = dataset
        .open_blob_files(field_id, &fragments, selected.as_struct())
        .await
        .unwrap();
    assert!(store.io_stats_incremental().requests.is_empty());
    let bytes = lance_table_runtime::blob::read_blob_file_ranges(handles.iter().map(|handle| {
        (
            handle.as_ref(),
            lance_table_runtime::blob::BlobReadRange::new(2, 3),
        )
    }))
    .execute()
    .await
    .unwrap();
    assert_eq!(bytes.len(), 3);
    for (index, result) in bytes.iter().enumerate() {
        assert_eq!(result.request_index, index);
        assert_eq!(result.data.as_deref(), Some(b"cde".as_slice()));
    }
}

#[tokio::test]
async fn scanned_descriptors_validate_inputs_and_preserve_null_empty() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let dataset = &fixture.dataset;
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    for (kind, valid, is_null) in [
        (None, true, true),
        (Some(BlobKind::Inline), false, true),
        (Some(BlobKind::Inline), true, false),
    ] {
        let descriptions = descriptor(kind, 0, 0, 0, "", valid);
        let handles = dataset
            .open_blob_files(field_id, &[0], &descriptions)
            .await
            .unwrap();
        assert_eq!(handles[0].is_none(), is_null);
        if let Some(handle) = &handles[0] {
            assert!(handle.read().await.unwrap().is_empty());
        }
    }
    let descriptions = descriptor(Some(BlobKind::Inline), 0, 0, 0, "", true);
    for (field, fragments, message) in [
        (field_id, vec![], "fragment_ids length"),
        (field_id, vec![99], "missing fragment_id"),
        (u32::MAX, vec![0], "field_id"),
        (0, vec![0], "not a Blob V2 field"),
    ] {
        let error = dataset
            .open_blob_files(field, &fragments, &descriptions)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }
    let malformed = descriptor(Some(BlobKind::Dedicated), 1, 0, 0, "", true);
    let error = dataset
        .open_blob_files(field_id, &[0], &malformed)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("nonzero position"));
}

#[tokio::test]
async fn scanned_descriptors_require_row_addresses_for_overlaid_fields() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let mut dataset = fixture.dataset.clone();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let manifest = Arc::make_mut(&mut Arc::make_mut(&mut dataset).manifest);
    let fragments = Arc::make_mut(&mut manifest.fragments);
    let data_file = fragments[1].files[0].clone();
    fragments[0].overlays.push(DataOverlayFile {
        data_file: data_file.clone(),
        coverage: OverlayCoverage::dense([0].into_iter().collect()),
        committed_version: 1,
    });
    let descriptions = descriptor(Some(BlobKind::Inline), 0, 1, 0, "", true);
    let error = dataset
        .open_blob_files(field_id, &[0], &descriptions)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error.to_string().contains("physical row addresses"),
        "{error}"
    );

    let files = dataset
        .locate_blobs("blob", &descriptions, &[0])
        .await
        .unwrap();
    let path = dataset
        .data_file_dir(&data_file)
        .unwrap()
        .join(data_file.path.as_str());
    assert_eq!(files[0].as_ref().unwrap().data_path(), &path);
}

fn descriptor(
    kind: Option<BlobKind>,
    position: u64,
    size: u64,
    blob_id: u32,
    uri: &str,
    valid: bool,
) -> StructArray {
    // Older descriptor schemas mark null blobs with a nullable `kind` child.
    let fields = BLOB_V2_DESC_FIELDS
        .iter()
        .map(|field| field.as_ref().clone().with_nullable(true))
        .collect::<Vec<_>>();
    StructArray::try_new(
        fields.into(),
        vec![
            Arc::new(UInt8Array::from(vec![kind.map(|kind| kind as u8)])),
            Arc::new(UInt64Array::from(vec![position])),
            Arc::new(UInt64Array::from(vec![size])),
            Arc::new(UInt32Array::from(vec![blob_id])),
            Arc::new(StringArray::from(vec![uri])),
        ],
        Some(NullBuffer::from(vec![valid])),
    )
    .unwrap()
}

#[tokio::test]
async fn test_blob_locator_locates_each_kind() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let dataset = crate::dataset::builder::DatasetBuilder::from_uri(fixture.dataset.uri())
        .with_allow_external_blob_outside_bases(true)
        .load()
        .await
        .unwrap();
    let field_id = dataset.schema().field("blob").unwrap().id as u32;
    let data_file = dataset.get_fragment(0).unwrap().metadata().files[0].clone();
    let data_dir = dataset.data_file_dir(&data_file).unwrap();
    let base_root = dataset.table_view().blob_base_path(Some(1)).unwrap();
    let sidecar = blob_path(&data_dir, data_file_key_from_path(&data_file.path), 7);
    let external_dir = TempStdDir::default();
    let external_file = external_dir.join("payload.bin");
    std::fs::write(&external_file, b"abcd").unwrap();
    let external_uri = format!("file://{}", external_file.display());
    let data_file_path = data_dir.clone().join(data_file.path.as_str());
    let row_addr = 0;

    let cases = [
        (
            StoredBlob::Empty,
            BlobKind::Inline,
            data_file_path.clone(),
            0,
            0,
            None,
        ),
        (
            StoredBlob::Inline {
                position: 3,
                size: 5,
            },
            BlobKind::Inline,
            data_file_path.clone(),
            3,
            5,
            None,
        ),
        (
            StoredBlob::Packed {
                blob_id: 7,
                position: 3,
                size: 5,
            },
            BlobKind::Packed,
            sidecar.clone(),
            3,
            5,
            None,
        ),
        (
            StoredBlob::Dedicated {
                blob_id: 7,
                size: 5,
            },
            BlobKind::Dedicated,
            sidecar.clone(),
            0,
            5,
            None,
        ),
        (
            StoredBlob::External {
                base_id: 1,
                uri: "a/b.bin",
                position: 3,
                size: 5,
            },
            BlobKind::External,
            base_root.clone().join("a").join("b.bin"),
            3,
            5,
            Some("a/b.bin"),
        ),
        (
            StoredBlob::External {
                base_id: 0,
                uri: &external_uri,
                position: 1,
                size: 0,
            },
            BlobKind::External,
            Path::from_absolute_path(&external_file).unwrap(),
            1,
            4,
            Some(external_uri.as_str()),
        ),
        (
            StoredBlob::Managed {
                base_id: None,
                uri: "_blobs/a.blob",
                position: 3,
                size: 5,
            },
            BlobKind::Managed,
            base_root.clone().join("_blobs").join("a.blob"),
            3,
            5,
            Some("_blobs/a.blob"),
        ),
        (
            StoredBlob::Managed {
                base_id: Some(1),
                uri: "_blobs/a.blob",
                position: 3,
                size: 5,
            },
            BlobKind::Managed,
            base_root.clone().join("_blobs").join("a.blob"),
            3,
            5,
            Some("_blobs/a.blob"),
        ),
    ];
    let table = dataset.table_view().to_table();
    let mut locator = BlobLocator::new(&table, field_id);
    for (blob, kind, path, position, size, uri) in cases {
        let file = locator.locate(&blob, row_addr).await.unwrap();
        assert_eq!(file.kind(), kind, "{blob:?}");
        assert_eq!(file.data_path(), &path, "{blob:?}");
        assert_eq!(file.position(), position, "{blob:?}");
        assert_eq!(file.size(), size, "{blob:?}");
        assert_eq!(file.uri(), uri, "{blob:?}");
    }

    assert_eq!(locator.managed_base(None, row_addr).await.unwrap(), Some(1));
    assert_eq!(
        locator.managed_base(Some(2), row_addr).await.unwrap(),
        Some(2)
    );
    let (sidecar_base, relative) = locator.sidecar(row_addr, 7).await.unwrap();
    assert_eq!(sidecar_base, Some(1));
    assert_eq!(
        Path::from_iter(base_root.parts().chain(relative.parts())),
        sidecar
    );
}

#[tokio::test]
async fn test_blob_locator_rejects_unknown_base() {
    let fixture = create_multi_base_blob_v2_fixture(vec![1], None, false).await;
    let field_id = fixture.dataset.schema().field("blob").unwrap().id as u32;
    let table = fixture.dataset.table_view().to_table();
    let mut locator = BlobLocator::new(&table, field_id);
    for blob in [
        StoredBlob::External {
            base_id: 9,
            uri: "a.bin",
            position: 0,
            size: 1,
        },
        StoredBlob::Managed {
            base_id: Some(9),
            uri: "a.blob",
            position: 0,
            size: 1,
        },
    ] {
        let error = locator.locate(&blob, 0).await.unwrap_err();
        assert!(error.to_string().contains("unknown base_id 9"), "{error}");
    }
}

#[tokio::test]
async fn test_take_blob_v2_from_non_default_base_packed() {
    let fixture =
        create_multi_base_blob_v2_fixture(vec![0x5A; INLINE_MAX + 4096], None, true).await;

    let blobs = fixture
        .dataset
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();

    assert_eq!(blobs.len(), 1);
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.kind(), BlobKind::Packed);
    assert_eq!(blob.base_id(), Some(1));
    assert_eq!(
        blob.read().await.unwrap().as_ref(),
        fixture.expected.as_slice()
    );
}

#[tokio::test]
async fn test_take_blob_v2_from_data_only_base() {
    let fixture =
        create_multi_base_blob_v2_fixture(vec![0x6B; INLINE_MAX + 2048], None, false).await;

    let blobs = fixture
        .dataset
        .take_blobs_by_indices(&[0], "blob")
        .await
        .unwrap();

    assert_eq!(blobs.len(), 1);
    let blob = blobs[0].as_ref().unwrap();
    assert_eq!(blob.kind(), BlobKind::Packed);
    assert_eq!(
        blob.read().await.unwrap().as_ref(),
        fixture.expected.as_slice()
    );
}
