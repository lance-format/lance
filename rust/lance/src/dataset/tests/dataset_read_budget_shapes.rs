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
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_encoding::constants::COMPRESSION_META_KEY;
use lance_file::version::LanceFileVersion;
use lance_io::read_budget::{DEFAULT_MIN_UNIT_BYTES, QueryId, ReadMemoryBudget};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rstest::rstest;

use super::dataset_read_budget::{
    SMALL_UNIT_BYTES, assert_released, open, open_with_min_unit, read_all, with_io_stats, within,
};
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
    /// 512-byte strings with 100 distinct values, so they are stored as a
    /// dictionary and small per-row indices.
    FewDistinct,
}

impl Uneven {
    /// The smallest unit to read [`SHAPES`] in. Long outliers keep their
    /// default size and units: at a sixteenth, either too few rows would hold
    /// an outlier or the 300-byte values would shrink into another encoding.
    fn min_unit_bytes(self) -> u64 {
        match self {
            Self::LongOutliers => DEFAULT_MIN_UNIT_BYTES,
            _ => SMALL_UNIT_BYTES,
        }
    }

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
            Self::FewDistinct => (0..rows)
                .map(|row| Some(format!("{:03}", row % 100).repeat(171)[..512].to_string()))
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

/// Reads the `value` column of the dataset's only fragment in `units` equal
/// row ranges, one at a time, each as a budgeted unit that records its
/// requests and charges its batches. Returns, per unit, the bytes it read and
/// decoded, and what the budget held for it once its batches were charged.
async fn read_budgeted_units(dataset: &Arc<Dataset>, units: u64) -> Vec<(u64, u64, u64)> {
    let fragment = dataset.get_fragments().remove(0);
    let projection = dataset.schema().project(&["value"]).unwrap();
    let reader = fragment
        .open(&projection, FragReadConfig::default())
        .await
        .unwrap();
    let rows = fragment.physical_rows().await.unwrap() as u64;
    let budget = Arc::new(ReadMemoryBudget::new(u64::MAX));
    let scan = ScanBudget::new(budget.reader(QueryId::unique()), Default::default());
    let mut reads = Vec::new();
    for unit in 0..units {
        let ranges: Arc<[Range<u64>]> = vec![unit * rows / units..(unit + 1) * rows / units].into();
        let estimate = reader.estimate_read(ranges.clone()).await.unwrap();
        let unit_rows = ranges[0].end - ranges[0].start;
        let unit_reservation = scan.admission().reserve(unit_rows, estimate).await;
        let (batches, io) = with_io_stats(dataset, async {
            reader
                .with_io_stats(unit_reservation.clone())
                .read_ranges(ranges, 1024)
                .await
                .unwrap()
                .buffered(1)
                .try_collect::<Vec<RecordBatch>>()
                .await
                .unwrap()
        })
        .await;
        let read_bytes = io.read_bytes;
        let mut outputs = Vec::new();
        let mut decoded = 0;
        for batch in &batches {
            unit_reservation.observe_decoded(batch);
            let bytes = batch.get_array_memory_size() as u64;
            decoded += bytes;
            outputs.push(unit_reservation.charge_output(bytes));
        }
        reads.push((read_bytes, decoded, budget.reserved_bytes()));
        drop(outputs);
        drop(unit_reservation);
        assert_eq!(budget.reserved_bytes(), 0);
    }
    reads
}

/// Shapes whose bytes per row are even, uneven, or decode to many times their
/// size, in the file versions that lay them out differently. Most are a
/// sixteenth of a few MB, read in units a sixteenth of the default.
const SHAPES: [(LanceFileVersion, Uneven, usize); 8] = [
    (LanceFileVersion::V2_2, Uneven::Even, 1024),
    (LanceFileVersion::V2_2, Uneven::MostlyNull, 4 * 1024),
    (LanceFileVersion::V2_2, Uneven::ClusteredNulls, 2 * 1024),
    (LanceFileVersion::V2_2, Uneven::LongOutliers, 2 * 1024),
    (LanceFileVersion::V2_2, Uneven::CompressibleText, 512),
    (LanceFileVersion::V2_3, Uneven::MostlyNull, 4 * 1024),
    (LanceFileVersion::V2_3, Uneven::ClusteredNulls, 2 * 1024),
    (LanceFileVersion::V2_3, Uneven::LongOutliers, 2 * 1024),
];

/// A unit whose rows hold more of a page's bytes than their share, such as
/// the only non-null rows of the page, reads more than estimated. Its
/// reservation still covers every byte it read and every batch it decoded.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_unit_reservations_cover_what_they_load(
    #[values(
        SHAPES[0], SHAPES[1], SHAPES[2], SHAPES[3], SHAPES[4], SHAPES[5], SHAPES[6], SHAPES[7]
    )]
    shape: (LanceFileVersion, Uneven, usize),
) {
    let (version, shape, rows) = shape;
    let dir = TempStrDir::default();
    write_fragments(&dir, version, shape, rows, None).await;
    let dataset = open(&dir, None).await;
    for (unit, (read, decoded, reserved)) in read_budgeted_units(&dataset, 16)
        .await
        .into_iter()
        .enumerate()
    {
        assert!(
            reserved >= read + decoded,
            "{version:?} {shape:?} unit {unit}: reserved {reserved} for {read} bytes read \
             and {decoded} decoded"
        );
    }
}

/// Reads of every path return what they return without a limit, under limits
/// where every unit overdraws, units wait for each other, or they fit, and
/// release everything.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_uneven_shapes(
    #[values(
        SHAPES[0], SHAPES[1], SHAPES[2], SHAPES[3], SHAPES[4], SHAPES[5], SHAPES[6], SHAPES[7]
    )]
    shape: (LanceFileVersion, Uneven, usize),
) {
    let (version, shape, rows) = shape;
    let min_unit_bytes = shape.min_unit_bytes();
    let dir = TempStrDir::default();
    write_fragments(&dir, version, shape, rows, None).await;
    let expected = read_all(&open(&dir, None).await, 1024, rows as u64).await;
    for limit in [1, 4 * min_unit_bytes] {
        let dataset = open_with_min_unit(&dir, limit, min_unit_bytes).await;
        let actual = within(300, read_all(&dataset, 1024, rows as u64)).await;
        assert_eq!(actual, expected, "{version:?} {shape:?} limit {limit}");
        assert_released(&dataset);
    }
}

/// Concurrent scans of text that decodes to tens of times its size on disk
/// stay near the limit.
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
    let scans = (0..4).map(|_| scan_rows(&dataset));
    let rows = within(300, futures::future::join_all(scans)).await;
    assert_eq!(rows, vec![16 * 2048; 4]);
    let peak = budget.stats().peak_reserved_bytes;
    assert!(
        peak <= 2 * LIMIT,
        "scans reserved {peak} bytes under a limit of {LIMIT}"
    );
    assert_released(&dataset);
}

/// Scans `dataset` and counts its rows.
async fn scan_rows(dataset: &Arc<Dataset>) -> usize {
    let mut stream = dataset.scan().try_into_stream().await.unwrap();
    let mut rows = 0;
    while let Some(batch) = stream.try_next().await.unwrap() {
        rows += batch.num_rows();
    }
    rows
}

/// A scan of one large fragment of dictionary-encoded strings stays near the
/// limit. Its small first unit loads the whole dictionary, so its decoded
/// size per byte read is far below that of larger units; units after it are
/// also sized by its decoded size per row.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_dictionary_scan_stays_near_the_limit() {
    const LIMIT: u64 = 4 * 1024 * 1024;
    const ROWS: usize = 65_536;
    let dir = TempStrDir::default();
    write_fragments(
        &dir,
        LanceFileVersion::V2_2,
        Uneven::FewDistinct,
        ROWS,
        None,
    )
    .await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let budget = dataset.session.read_budget().unwrap().clone();
    assert_eq!(within(300, scan_rows(&dataset)).await, ROWS);
    let peak = budget.stats().peak_reserved_bytes;
    assert!(
        peak <= 2 * LIMIT,
        "a scan reserved {peak} bytes under a limit of {LIMIT}"
    );
    assert_released(&dataset);
}
