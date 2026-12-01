// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! How far a read's estimate is from what the read loads, for column shapes
//! whose bytes are uneven across rows: mostly null, nulls clustered in one
//! region, a few long values among short ones, and compressible text.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use datafusion::physical_plan::metrics::Time;
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_encoding::constants::COMPRESSION_META_KEY;
use lance_file::version::LanceFileVersion;
use lance_io::read_budget::{QueryId, ReadMemoryBudget};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::dataset_read_budget::{assert_released, open, read_all};
use crate::Dataset;
use crate::dataset::WriteParams;
use crate::dataset::fragment::FragReadConfig;
use crate::io::exec::read_budget::ScanBudget;

/// Column shapes whose bytes per row are uneven.
#[derive(Clone, Copy, Debug)]
enum Uneven {
    /// 100-byte strings, for reference.
    Even,
    /// 100-byte strings, 95% null at random.
    MostlyNull,
    /// 1 KiB strings, all null except the last tenth of the rows.
    ClusteredNulls,
    /// 300-byte strings with a 400 KiB one every 200 rows.
    LongOutliers,
    /// 4 KiB of repetitive JSON per row, compressed per value.
    CompressibleText,
}

impl Uneven {
    fn values(self, rows: usize) -> (StringArray, HashMap<String, String>) {
        let mut rng = StdRng::seed_from_u64(7);
        let mut text = |len: usize| -> String {
            (0..len)
                .map(|_| char::from(b'a' + rng.random_range(0..26u8)))
                .collect()
        };
        let mut metadata = HashMap::new();
        let values: Vec<Option<String>> = match self {
            Self::Even => (0..rows).map(|_| Some(text(100))).collect(),
            Self::MostlyNull => (0..rows)
                .map(|row| (row % 20 == 0).then(|| text(100)))
                .collect(),
            Self::ClusteredNulls => (0..rows)
                .map(|row| (row >= rows * 9 / 10).then(|| text(1024)))
                .collect(),
            Self::LongOutliers => (0..rows)
                .map(|row| Some(text(if row % 200 == 0 { 400 * 1024 } else { 300 })))
                .collect(),
            Self::CompressibleText => {
                metadata.insert(COMPRESSION_META_KEY.to_string(), "zstd".to_string());
                (0..rows)
                    .map(|row| {
                        let record = format!(
                            "{{\"row\":{row},\"status\":\"ok\",\"tags\":[\"alpha\",\"beta\"]}},"
                        );
                        Some(record.repeat(4096 / record.len()))
                    })
                    .collect()
            }
        };
        (StringArray::from(values), metadata)
    }
}

/// Writes `id` and `value` columns, in one fragment unless `rows_per_fragment`
/// is set.
async fn write_fragments(
    dir: &str,
    version: LanceFileVersion,
    shape: Uneven,
    rows: usize,
    rows_per_fragment: Option<usize>,
) {
    let (values, metadata) = shape.values(rows);
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Utf8, true).with_metadata(metadata),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows as i32)) as ArrayRef,
            Arc::new(values),
        ],
    )
    .unwrap();
    let params = WriteParams {
        data_storage_version: Some(version),
        max_rows_per_file: rows_per_fragment.unwrap_or(rows),
        ..Default::default()
    };
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    Dataset::write(reader, dir, Some(params)).await.unwrap();
}

async fn write(dir: &str, version: LanceFileVersion, shape: Uneven, rows: usize) {
    write_fragments(dir, version, shape, rows, None).await;
}

/// Reads the `value` column of the dataset's only fragment in `chunks` equal
/// row ranges, one at a time, each as a budgeted chunk that records its
/// requests and charges its batches. Returns, per chunk, the bytes it read and
/// decoded, and what the budget held for it once its batches were charged.
async fn read_budgeted_chunks(dataset: &Arc<Dataset>, chunks: u64) -> Vec<(u64, u64, u64)> {
    let fragment = dataset.get_fragments().remove(0);
    let projection = dataset.schema().project(&["value"]).unwrap();
    let reader = fragment
        .open(&projection, FragReadConfig::default())
        .await
        .unwrap();
    let rows = fragment.physical_rows().await.unwrap() as u64;
    let budget = Arc::new(ReadMemoryBudget::new(u64::MAX));
    let scan = ScanBudget::new(budget.reader(QueryId::unique()), Time::new());
    let mut reads = Vec::new();
    for chunk in 0..chunks {
        let ranges: Arc<[Range<u64>]> =
            vec![chunk * rows / chunks..(chunk + 1) * rows / chunks].into();
        let estimate = reader.estimate_read(ranges.clone()).await.unwrap();
        let chunk_rows = ranges[0].end - ranges[0].start;
        let chunk_budget = scan.admission().reserve(chunk_rows, estimate).await;
        dataset.table_state.object_store.io_stats_incremental();
        let batches: Vec<RecordBatch> = reader
            .with_io_stats(chunk_budget.clone())
            .read_ranges(ranges, 1024)
            .await
            .unwrap()
            .buffered(1)
            .try_collect()
            .await
            .unwrap();
        let read_bytes = dataset
            .table_state
            .object_store
            .io_stats_incremental()
            .read_bytes;
        let mut outputs = Vec::new();
        let mut decoded = 0;
        for batch in &batches {
            chunk_budget.observe_decoded(batch);
            let bytes = batch.get_array_memory_size() as u64;
            decoded += bytes;
            outputs.push(chunk_budget.charge_output(bytes));
        }
        reads.push((read_bytes, decoded, budget.reserved_bytes()));
        drop(outputs);
        drop(chunk_budget);
        assert_eq!(budget.reserved_bytes(), 0);
    }
    reads
}

/// Shapes whose bytes per row are even, uneven, or decode to many times their
/// size, in the file versions that lay them out differently.
const SHAPES: [(LanceFileVersion, Uneven, usize); 8] = [
    (LanceFileVersion::V2_2, Uneven::Even, 64 * 1024),
    (LanceFileVersion::V2_2, Uneven::MostlyNull, 256 * 1024),
    (LanceFileVersion::V2_2, Uneven::ClusteredNulls, 32 * 1024),
    (LanceFileVersion::V2_2, Uneven::LongOutliers, 8 * 1024),
    (LanceFileVersion::V2_2, Uneven::CompressibleText, 8 * 1024),
    (LanceFileVersion::V2_3, Uneven::MostlyNull, 256 * 1024),
    (LanceFileVersion::V2_3, Uneven::ClusteredNulls, 32 * 1024),
    (LanceFileVersion::V2_3, Uneven::LongOutliers, 8 * 1024),
];

/// A chunk whose rows hold more of a page's bytes than their share, such as
/// the only non-null rows of the page, reads more than estimated. Its
/// reservation still covers every byte it read and every batch it decoded.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_chunk_reservations_cover_what_they_load() {
    for (version, shape, rows) in SHAPES {
        let dir = TempStrDir::default();
        write(&dir, version, shape, rows).await;
        let dataset = open(&dir, None).await;
        for (chunk, (read, decoded, reserved)) in read_budgeted_chunks(&dataset, 16)
            .await
            .into_iter()
            .enumerate()
        {
            assert!(
                reserved >= read + decoded,
                "{version:?} {shape:?} chunk {chunk}: reserved {reserved} for {read} bytes read \
                 and {decoded} decoded"
            );
        }
    }
}

/// Reads of every path return what they return without a limit, under limits
/// where every unit overdraws, units wait for each other, or they fit, and
/// release everything.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_uneven_shapes() {
    for (version, shape, rows) in SHAPES {
        let dir = TempStrDir::default();
        write(&dir, version, shape, rows).await;
        let expected = read_all(&open(&dir, None).await, 1024, rows as u64).await;
        for limit in [1, 256 * 1024, 4 * 1024 * 1024] {
            let dataset = open(&dir, Some(limit)).await;
            let actual = tokio::time::timeout(
                std::time::Duration::from_secs(300),
                read_all(&dataset, 1024, rows as u64),
            )
            .await
            .unwrap();
            assert_eq!(actual, expected, "{version:?} {shape:?} limit {limit}");
            assert_released(&dataset);
        }
    }
}

/// Concurrent scans of text that decodes to tens of times its size on disk
/// stay near the limit: a scan measures one batch before it admits more of
/// it, instead of admitting the limit's worth at an assumed ratio.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_compressible_scans_stay_near_the_limit() {
    const LIMIT: u64 = 16 * 1024 * 1024;
    let dir = TempStrDir::default();
    write_fragments(
        &dir,
        LanceFileVersion::V2_2,
        Uneven::CompressibleText,
        16 * 2048,
        Some(2048),
    )
    .await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let budget = dataset.session.read_budget().unwrap().clone();
    let scans = (0..4).map(|_| {
        let dataset = dataset.clone();
        async move {
            let mut stream = dataset.scan().try_into_stream().await.unwrap();
            let mut rows = 0;
            while let Some(batch) = stream.try_next().await.unwrap() {
                rows += batch.num_rows();
            }
            rows
        }
    });
    let rows = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        futures::future::join_all(scans),
    )
    .await
    .unwrap();
    assert_eq!(rows, vec![16 * 2048; 4]);
    let peak = budget.stats().peak_reserved_bytes;
    assert!(
        peak <= 2 * LIMIT,
        "scans reserved {peak} bytes under a limit of {LIMIT}"
    );
    assert_released(&dataset);
}
