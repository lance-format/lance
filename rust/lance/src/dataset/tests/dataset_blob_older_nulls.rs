// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Blob v2 nulls in 2.2 files written by Lance 8.0, which stored one more validity layer
//! per page than later releases.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{
    Array, ArrayRef, Int64Array, ListArray, RecordBatch, RecordBatchIterator, StructArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field};
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tempfile::TempDir;
use lance_encoding::decoder::{
    DecoderConfig, DecoderPlugins, FilterExpression, RequestedRows, SchedulerDecoderConfig,
    schedule_and_decode,
};
use lance_file::LanceEncodingsIo;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::versions::reader_projection_from_whole_schema;
use lance_io::ReadBatchParams;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Storage;
use lance_io::utils::CachedFileSize;

use crate::Dataset;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::ColumnOrdering;
use crate::dataset::{UpdateBuilder, WriteParams};
use crate::datatypes::BlobHandling;
use crate::utils::test::copy_test_data_to_tmp;

const BLOBS: [Option<&[u8]>; 6] = [Some(b"abc"), None, Some(b""), None, None, None];
/// The row whose `item` is null. The other null blobs are in an `item` with a value.
const NULL_ITEM: usize = 3;

async fn open() -> (Dataset, TempDir) {
    let dir = copy_test_data_to_tmp("v8.0.0/blobs/v2.2_nulls.lance").unwrap();
    let dataset = Dataset::open(&dir.path_str()).await.unwrap();
    (dataset, dir)
}

/// Reads whole blobs in row order.
async fn scan(dataset: &Dataset, columns: &[&str]) -> RecordBatch {
    let mut scan = dataset.scan();
    scan.blob_handling(BlobHandling::AllBinary);
    scan.project(columns).unwrap();
    scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first(
        "id".to_string(),
    )]))
    .unwrap();
    scan.try_into_batch().await.unwrap()
}

fn blobs(array: &ArrayRef) -> Vec<Option<&[u8]>> {
    array.as_binary::<i64>().iter().collect()
}

fn assert_items(item: &StructArray) {
    let blobs = blobs(&item["blob"]);
    let numbers = item["n"].as_primitive::<Int64Type>();
    for row in 0..BLOBS.len() {
        assert_eq!(item.is_null(row), row == NULL_ITEM, "item at row {row}");
        if row != NULL_ITEM {
            assert_eq!(blobs[row], BLOBS[row], "blob at row {row}");
            assert!(numbers.is_valid(row), "n at row {row}");
            assert_eq!(numbers.value(row), 10 + row as i64);
        }
    }
}

async fn assert_values(dataset: &Dataset) {
    for (filter, expected) in [
        ("blob IS NULL", 4),
        ("blob IS NOT NULL", 2),
        ("item IS NULL", 1),
        ("item.blob IS NULL", 4),
        ("outer IS NULL", 0),
        ("outer.item.blob IS NULL", 4),
    ] {
        let count = dataset.count_rows(Some(filter.to_string())).await.unwrap();
        assert_eq!(count, expected, "{filter}");
    }

    let batch = scan(dataset, &["id", "blob", "item", "outer"]).await;
    assert_eq!(
        batch["id"].as_primitive::<Int64Type>().values(),
        &[0, 1, 2, 3, 4, 5]
    );
    assert_eq!(blobs(&batch["blob"]), BLOBS);
    assert_items(batch["item"].as_struct());
    let outer = batch["outer"].as_struct();
    assert_eq!(outer.null_count(), 0);
    assert_items(outer["item"].as_struct());

    for column in ["blob", "item.blob", "outer.item.blob"] {
        let batch = scan(dataset, &[column]).await;
        assert_eq!(blobs(batch.column(0)), BLOBS, "{column}");
    }
}

#[tokio::test]
async fn test_read_older_blob_nulls() {
    let (dataset, _dir) = open().await;
    assert_values(&dataset).await;

    let dataset = Arc::new(dataset);
    for column in ["blob", "item.blob", "outer.item.blob"] {
        let files = dataset
            .take_blobs_by_indices(&[0, 1, 2, 3, 4, 5], column)
            .await
            .unwrap();
        for (row, (file, expected)) in files.iter().zip(BLOBS).enumerate() {
            let value = match file {
                Some(file) => Some(file.read().await.unwrap()),
                None => None,
            };
            assert_eq!(value.as_deref(), expected, "{column} at row {row}");
        }
    }
}

#[tokio::test]
async fn test_read_older_blob_nulls_from_file() {
    let dir = copy_test_data_to_tmp("v8.0.0/blobs/v2.2_nulls.lance").unwrap();
    let dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let file = dataset.get_fragments()[0].metadata().files[0].path.clone();
    let path = lance_io::storage::Path::from_filesystem_path(
        dir.std_path().join("data").join(file.as_str()),
    )
    .unwrap();
    let scheduler = ScanScheduler::new(
        Arc::new(Storage::local()),
        SchedulerConfig::default_for_testing(),
    );
    let file = scheduler
        .open_file(&path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let cache = lance_file::testing::test_cache();
    let reader = FileReader::try_open(
        file.clone(),
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let from_reader: Vec<RecordBatch> = reader
        .read_stream(
            ReadBatchParams::RangeFull,
            1024,
            16,
            FilterExpression::no_filter(),
        )
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    // Decoding without a file reader sets up its page readers separately.
    let projection =
        reader_projection_from_whole_schema(reader.schema(), ConcreteFileVersion::V2_2);
    let direct: Vec<RecordBatch> = schedule_and_decode(
        reader.metadata().column_infos.clone(),
        RequestedRows::Ranges(std::iter::once(0..4).collect()),
        FilterExpression::no_filter(),
        projection.column_indices,
        projection.schema,
        SchedulerDecoderConfig {
            decoder_plugins: Arc::default(),
            batch_size: 1024,
            io: Arc::new(LanceEncodingsIo::new(file)),
            cache,
            decoder_config: DecoderConfig::default(),
            batch_size_bytes: None,
        },
    )
    .await
    .unwrap()
    .then(|batch| batch.task)
    .try_collect()
    .await
    .unwrap();

    for batches in [from_reader, direct] {
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        let nulls = |array: &ArrayRef| (0..4).map(|row| array.is_null(row)).collect::<Vec<_>>();
        assert_eq!(nulls(&batch["blob"]), [false, true, false, true]);
        let item = batch["item"].as_struct();
        assert_eq!(nulls(&batch["item"]), [false, false, false, true]);
        assert_eq!(nulls(&item["blob"])[..3], [false, true, false]);
    }
}

#[tokio::test]
async fn test_compact_older_blob_nulls() {
    let (mut dataset, _dir) = open().await;
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    assert_values(&dataset).await;
}

/// The updated rows move to a file with the current layout, and compaction then reads both.
#[tokio::test]
async fn test_update_then_compact_older_blob_nulls() {
    let (dataset, _dir) = open().await;
    let result = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id IN (1, 2, 3)")
        .unwrap()
        .set("id", "id + 0")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut dataset = result.new_dataset.as_ref().clone();
    assert_values(&dataset).await;
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_values(&dataset).await;
}

/// Without null blobs, a current page for a blob in a list of structs also starts with two
/// all-valid layers. The first one belongs to the blob and must stay.
#[tokio::test]
async fn test_current_list_blob_layers_are_kept() {
    let expected: [Option<&[u8]>; 3] = [Some(b"a"), Some(b"b"), Some(b"")];
    let mut builder = BlobArrayBuilder::new(3);
    for value in expected.iter().flatten() {
        builder.push_bytes(value).unwrap();
    }
    let items = StructArray::from(vec![
        (
            Arc::new(blob_field("blob", true)),
            builder.finish().unwrap(),
        ),
        (
            Arc::new(Field::new("n", DataType::Int64, true)),
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        ),
    ]);
    let items: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", items.data_type().clone(), true)),
        OffsetBuffer::from_lengths([2, 0, 0, 1]),
        Arc::new(items),
        Some(NullBuffer::from(vec![true, false, true, true])),
    ));
    let ids: ArrayRef = Arc::new(Int64Array::from(vec![0, 1, 2, 3]));
    let batch = RecordBatch::try_from_iter([("id", ids), ("items", items)]).unwrap();
    let schema = batch.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let batch = scan(&dataset, &["id", "items"]).await;
    let list = batch["items"].as_list::<i32>();
    assert_eq!(list.value_offsets(), [0, 2, 2, 2, 3]);
    let nulls = (0..4).map(|row| list.is_null(row)).collect::<Vec<_>>();
    assert_eq!(nulls, [false, true, false, false]);
    let items = list.values().as_struct();
    assert_eq!(items.null_count(), 0);
    assert_eq!(blobs(&items["blob"]), expected);
    assert_eq!(items["n"].as_primitive::<Int64Type>().values(), &[1, 2, 3]);
}
