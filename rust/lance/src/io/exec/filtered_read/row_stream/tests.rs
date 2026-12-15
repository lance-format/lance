// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::sync::atomic::Ordering;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt32Type};
use arrow_array::{
    ArrayRef, FixedSizeBinaryArray, Float32Array, RecordBatch, RecordBatchIterator, UInt32Array,
    UInt64Array,
};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use futures::TryStreamExt;
use lance_core::ROW_ID;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::reader::FileReaderOptions;
use lance_file::version::LanceFileVersion;
use rstest::rstest;

use super::DecodeProbe;
use crate::Dataset;
use crate::dataset::WriteParams;
use crate::io::exec::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode,
};

#[rstest]
#[case::physical_windows(false)]
#[case::stable_ids_without_addresses(true)]
#[tokio::test]
async fn repeated_wide_hits_respect_decode_admission(#[case] stable_ids: bool) {
    let source = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(UInt32Array::from_iter_values(0..48)) as ArrayRef,
        ),
        (
            "payload",
            Arc::new(FixedSizeBinaryArray::try_from_iter((0..48u8).map(|id| [id; 512])).unwrap())
                as ArrayRef,
        ),
    ])
    .unwrap();
    let dir = TempStrDir::default();
    let schema = source.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(source)], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            max_rows_per_file: 2,
            max_rows_per_group: 2,
            enable_stable_row_ids: stable_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id % 17 = 0").await.unwrap();
    let dataset = Arc::new(dataset);
    let ids: Vec<u32> = (0..480).map(|i| i * 13 % 48).collect();
    let keys = ids.iter().map(|&id| {
        if stable_ids {
            u64::from(id)
        } else {
            u64::from(RowAddress::new_from_parts(id / 2, id % 2))
        }
    });
    let input = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(keys)) as ArrayRef,
        ),
        (
            "occurrence",
            Arc::new(UInt32Array::from_iter_values(0..480)) as ArrayRef,
        ),
        (
            "score",
            Arc::new(Float32Array::from_iter_values(
                (0..480).map(|i| i as f32 + 0.5),
            )) as ArrayRef,
        ),
        (
            "tag",
            Arc::new(FixedSizeBinaryArray::try_from_iter((0..480).map(|i| [i as u8; 128])).unwrap())
                as ArrayRef,
        ),
    ])
    .unwrap();
    let plan =
        MemorySourceConfig::try_new_exec(&[vec![input.clone()]], input.schema(), None).unwrap();
    let probe = Arc::new(DecodeProbe::default());
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(8192)
        .with_file_reader_options(FileReaderOptions {
            batch_size_bytes: Some(32768),
            ..Default::default()
        })
        .with_threading_mode(FilteredReadThreadingMode::OnePartitionMultipleThreads(4));
    options.unordered_row_stream = true;
    options.selected_page_rows = Some(ids.len());
    options.decode_probe = Some(probe.clone());
    let read = FilteredReadExec::try_new(dataset, options, Some(plan)).unwrap();
    let batches = read
        .execute(0, Arc::new(TaskContext::default()))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut actual = Vec::new();
    let mut output_ids = Vec::new();
    for batch in batches {
        let occurrences = batch["occurrence"].as_primitive::<UInt32Type>();
        let returned = batch["id"].as_primitive::<UInt32Type>();
        let scores = batch["score"].as_primitive::<Float32Type>();
        let tags = batch["tag"].as_fixed_size_binary();
        let payload = batch["payload"].as_fixed_size_binary();
        for i in 0..batch.num_rows() {
            let occurrence = occurrences.value(i);
            let id = ids[occurrence as usize];
            assert_eq!(returned.value(i), id);
            assert_eq!(scores.value(i), occurrence as f32 + 0.5);
            assert_eq!(tags.value(i), &[occurrence as u8; 128]);
            assert_eq!(payload.value(i), &[id as u8; 512]);
            actual.push(occurrence);
            output_ids.push(id);
        }
    }
    actual.sort_unstable();
    let expected: Vec<_> = (0..480)
        .filter(|&i| !ids[i as usize].is_multiple_of(17))
        .collect();
    assert_eq!(actual, expected);
    assert!(probe.polls.load(Ordering::Relaxed) > 1);
    if !stable_ids {
        assert!(output_ids.windows(2).any(|pair| pair[0] > pair[1]));
        assert_eq!(probe.peak.load(Ordering::Relaxed), 1);
    }
}
