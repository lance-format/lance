// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, ListArray, RecordBatch, RecordBatchIterator, StringArray};
use arrow_buffer::OffsetBuffer;
use arrow_schema::Field;
use arrow_select::concat::concat_batches;
use lance_core::ArrowResult;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_io::ReadBatchParams;
use rstest::rstest;

use crate::reader::FileReaderOptions;
use crate::testing::{FsFixture, open_lance_file, write_lance_file};
use crate::version::ConcreteFileVersion;
use crate::writer::FileWriterOptions;

/// A 2.0 list column whose items span several pages schedules every list
/// row up front, so the blocking reader must still wait for the item pages
/// behind each later batch.
#[rstest]
#[tokio::test]
async fn test_blocking_read_v2_0_list_items_across_pages(
    #[values(1, 7, 100)] batch_size: u32,
    #[values(false, true)] strings: bool,
) {
    let batches: Vec<RecordBatch> = (0..10)
        .map(|b| {
            let lengths: Vec<usize> = (0..100).map(|i| (i * 7 + b) % 5).collect();
            let num_items = lengths.iter().sum::<usize>();
            let items: ArrayRef = if strings {
                Arc::new(StringArray::from_iter_values(
                    (0..num_items).map(|i| format!("value-{b}-{i}")),
                ))
            } else {
                Arc::new(Int32Array::from_iter_values(0..num_items as i32))
            };
            let list = ListArray::new(
                Arc::new(Field::new("item", items.data_type().clone(), true)),
                OffsetBuffer::<i32>::from_lengths(lengths),
                items,
                None,
            );
            RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap()
        })
        .collect();
    let schema = batches[0].schema();
    let expected = concat_batches(&schema, &batches).unwrap();

    let fs = FsFixture::default();
    write_lance_file(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()),
        &fs,
        ConcreteFileVersion::V2_0,
        // Small enough that the item column is split into several pages.
        FileWriterOptions {
            data_cache_bytes: Some(8192),
            ..Default::default()
        },
    )
    .await;
    let reader = open_lance_file(
        &fs,
        Arc::<DecoderPlugins>::default(),
        FileReaderOptions::default(),
    )
    .await;

    let batches = tokio::task::spawn_blocking(move || {
        reader
            .read_stream_projected_blocking(
                ReadBatchParams::RangeFull,
                batch_size,
                None,
                FilterExpression::no_filter(),
            )
            .unwrap()
            .collect::<ArrowResult<Vec<_>>>()
            .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(concat_batches(&schema, &batches).unwrap(), expected);
}
