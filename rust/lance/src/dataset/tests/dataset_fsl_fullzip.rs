// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeBinaryArray, FixedSizeListArray, Int32Array, ListArray, RecordBatch,
    RecordBatchIterator, StructArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Fields, Schema};
use arrow_select::concat::concat_batches;
use arrow_select::take::take_record_batch;
use futures::TryStreamExt;
use lance_file::version::LanceFileVersion;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::WriteParams;

const PAYLOAD_LEN: usize = 33_000;
const FSL_DIM: usize = 3;

fn make_payload_bytes(slot: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; PAYLOAD_LEN];
    let tag = (slot as u32).wrapping_mul(2_654_435_761).to_le_bytes();
    bytes[..4].copy_from_slice(&tag);
    bytes[PAYLOAD_LEN / 2] = (slot.wrapping_mul(37)) as u8;
    bytes[PAYLOAD_LEN - 1] = (slot.wrapping_mul(91) ^ 0x5A) as u8;
    bytes
}

fn build_fsl_struct_array(
    dimension: usize,
    num_rows: usize,
    include_tag: bool,
    fsl_nulls: Option<NullBuffer>,
) -> FixedSizeListArray {
    let num_slots = num_rows * dimension;
    let mut flat = Vec::with_capacity(num_slots * PAYLOAD_LEN);
    for slot in 0..num_slots {
        flat.extend_from_slice(&make_payload_bytes(slot));
    }
    let payload =
        Arc::new(FixedSizeBinaryArray::try_new(PAYLOAD_LEN as i32, flat.into(), None).unwrap())
            as ArrayRef;

    let mut fields = vec![Field::new(
        "payload",
        DataType::FixedSizeBinary(PAYLOAD_LEN as i32),
        false,
    )];
    let mut columns = vec![payload];
    if include_tag {
        let tags = Arc::new(Int32Array::from_iter_values(
            (0..num_slots).map(|s| s as i32),
        )) as ArrayRef;
        fields.push(Field::new("tag", DataType::Int32, false));
        columns.push(tags);
    }

    let struct_fields = Fields::from(fields);
    let struct_array = StructArray::new(struct_fields.clone(), columns, None);
    let item_field = Arc::new(Field::new("item", DataType::Struct(struct_fields), false));
    FixedSizeListArray::new(
        item_field,
        dimension as i32,
        Arc::new(struct_array),
        fsl_nulls,
    )
}

async fn write_fsl(fsl: FixedSizeListArray) -> (Dataset, RecordBatch) {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "items",
        fsl.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(fsl)]).unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());

    let uri = format!("memory://fsl-fullzip-{}", Uuid::new_v4());
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let dataset = Dataset::write(reader, &uri, Some(params)).await.unwrap();

    (dataset, batch)
}

#[tokio::test]
async fn test_fullzip_parent_larger_than_read_target() {
    // Each parent exceeds 32 MiB. Two parents force sharding even on large workers.
    let fsl = build_fsl_struct_array(1024, 2, true, None);
    let (dataset, batch) = write_fsl(fsl).await;
    let mut stream = dataset
        .scan()
        .batch_size(1)
        .try_into_stream()
        .await
        .unwrap();
    for row in 0..2 {
        let actual = stream.try_next().await.unwrap().unwrap();
        assert_eq!(actual, batch.slice(row, 1));
    }
    assert!(stream.try_next().await.unwrap().is_none());
}

#[tokio::test]
async fn test_nullable_fsl_struct_fullzip_scan_and_take() {
    // 700 FSL rows * 3 child rows * 33_001 bytes/row = 69,302,100 bytes > 64 MiB
    // split threshold, so before the fix FullZip shards every 1016 child rows (1016 % 3 == 2).
    let num_rows = 700usize;
    let total_bytes_per_child = PAYLOAD_LEN as u64 + 1;
    let data_buf_size = (num_rows * FSL_DIM) as u64 * total_bytes_per_child;
    let load_bytes = 32 * 1024 * 1024_u64;
    let unaligned_rows_per_load = ((num_rows * FSL_DIM) as u64 * load_bytes / data_buf_size).max(1);
    assert_eq!(unaligned_rows_per_load % FSL_DIM as u64, 2);

    let fsl_nulls = NullBuffer::from_iter((0..num_rows).map(|r| r % 11 != 0 && r != num_rows - 1));
    let fsl = build_fsl_struct_array(FSL_DIM, num_rows, true, Some(fsl_nulls));
    let (dataset, batch) = write_fsl(fsl).await;
    let schema = batch.schema();

    let scanned: Vec<RecordBatch> = dataset
        .scan()
        .batch_size(512)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let actual_scan = concat_batches(&schema, &scanned).unwrap();
    assert_eq!(actual_scan.num_rows(), num_rows);
    assert_eq!(actual_scan, batch);

    let contiguous: Vec<u64> = (0..600).collect();
    let actual_contig = dataset
        .take(&contiguous, dataset.schema().clone())
        .await
        .unwrap();
    let expected_contig = take_record_batch(&batch, &Int32Array::from_iter_values(0..600)).unwrap();
    assert_eq!(actual_contig, expected_contig);

    let disjoint: Vec<u64> = (0..200).chain(300..650).chain(698..700).collect();
    let disjoint_i32 = Int32Array::from_iter_values(disjoint.iter().map(|&i| i as i32));
    let actual_disjoint = dataset
        .take(&disjoint, dataset.schema().clone())
        .await
        .unwrap();
    let expected_disjoint = take_record_batch(&batch, &disjoint_i32).unwrap();
    assert_eq!(actual_disjoint, expected_disjoint);
}

#[tokio::test]
async fn test_list_fsl_and_all_valid_fsl_under_nullable_struct_fullzip() {
    // 1) List<FixedSizeList<Struct<payload: FixedSizeBinary(33_000)>, 3>> (> 64 MiB page)
    // with null lists, empty lists, and multi-slot lists.
    let num_fsl_slots = 700usize;
    let fsl_values = build_fsl_struct_array(FSL_DIM, num_fsl_slots, false, None);
    let mut offsets = vec![0_i32];
    let mut list_valid = Vec::new();
    let mut cursor = 0_i32;
    while (cursor as usize) < num_fsl_slots {
        match list_valid.len() % 5 {
            0 => {
                // Null list
                list_valid.push(false);
                offsets.push(cursor);
            }
            1 => {
                // Empty list
                list_valid.push(true);
                offsets.push(cursor);
            }
            2 => {
                // 2-slot list (clamped to remaining)
                let take = 2.min(num_fsl_slots as i32 - cursor);
                list_valid.push(true);
                cursor += take;
                offsets.push(cursor);
            }
            _ => {
                list_valid.push(true);
                cursor += 1;
                offsets.push(cursor);
            }
        }
    }
    let list_field = Arc::new(Field::new("item", fsl_values.data_type().clone(), true));
    let list_array = ListArray::new(
        list_field,
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Arc::new(fsl_values),
        Some(NullBuffer::from(list_valid)),
    );
    let list_schema = Arc::new(Schema::new(vec![Field::new(
        "lists",
        list_array.data_type().clone(),
        true,
    )]));
    let list_batch = RecordBatch::try_new(list_schema.clone(), vec![Arc::new(list_array)]).unwrap();
    let list_rows = list_batch.num_rows();
    let list_uri = format!("memory://list-fsl-fullzip-{}", Uuid::new_v4());
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    let list_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(list_batch.clone())], list_schema.clone()),
        &list_uri,
        Some(params.clone()),
    )
    .await
    .unwrap();
    let list_scanned: Vec<RecordBatch> = list_ds
        .scan()
        .batch_size(256)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        concat_batches(&list_schema, &list_scanned).unwrap(),
        list_batch
    );
    let list_take_idx: Vec<u64> = (0..list_rows as u64).step_by(2).collect();
    let list_take_i32 = Int32Array::from_iter_values(list_take_idx.iter().map(|&i| i as i32));
    assert_eq!(
        list_ds
            .take(&list_take_idx, list_ds.schema().clone())
            .await
            .unwrap(),
        take_record_batch(&list_batch, &list_take_i32).unwrap()
    );

    // 2) All-valid FixedSizeList<Struct<payload>, 3> inside a nullable outer Struct (> 64 MiB).
    let outer_rows = 700usize;
    let inner_fsl = build_fsl_struct_array(FSL_DIM, outer_rows, false, None);
    let outer_fields = Fields::from(vec![Field::new(
        "fsl",
        inner_fsl.data_type().clone(),
        false,
    )]);
    let outer_nulls =
        NullBuffer::from_iter((0..outer_rows).map(|r| r % 13 != 0 && r != outer_rows - 1));
    let outer_struct = StructArray::new(outer_fields, vec![Arc::new(inner_fsl)], Some(outer_nulls));
    let struct_schema = Arc::new(Schema::new(vec![Field::new(
        "outer",
        outer_struct.data_type().clone(),
        true,
    )]));
    let struct_batch =
        RecordBatch::try_new(struct_schema.clone(), vec![Arc::new(outer_struct)]).unwrap();
    let struct_uri = format!("memory://struct-allvalid-fsl-fullzip-{}", Uuid::new_v4());
    let struct_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(struct_batch.clone())], struct_schema.clone()),
        &struct_uri,
        Some(params),
    )
    .await
    .unwrap();
    let struct_scanned: Vec<RecordBatch> = struct_ds
        .scan()
        .batch_size(256)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        concat_batches(&struct_schema, &struct_scanned).unwrap(),
        struct_batch
    );
    let struct_take_idx: Vec<u64> = (0..250).chain(320..698).chain(699..700).collect();
    let struct_take_i32 = Int32Array::from_iter_values(struct_take_idx.iter().map(|&i| i as i32));
    assert_eq!(
        struct_ds
            .take(&struct_take_idx, struct_ds.schema().clone())
            .await
            .unwrap(),
        take_record_batch(&struct_batch, &struct_take_i32).unwrap()
    );
}
