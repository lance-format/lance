// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reads under a session read memory limit return what unlimited reads return,
//! for every file version, column shape, page size, limit and batch size, alone
//! and concurrently, and release everything they reserve, including when they
//! are cancelled or fail.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, Float32Array, Int32Array,
    Int64Array, ListArray, MapArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
    UInt8Array, UInt64Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::ExecutionPlan;
use futures::{StreamExt, TryStreamExt};
use lance_core::ROW_ID;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, CacheLoader, CacheTier, InternalCacheKey,
    MokaCacheBackend, WeakLanceCache,
};
use lance_core::datatypes::{BlobHandling, OnMissing};
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{ArrayGenerator, ArrayGeneratorExt, ByteCount, array, gen_batch};
use lance_encoding::constants::{
    COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
};
use lance_encoding::decoder::DecoderConfig;
use lance_encoding::encoder::DEFAULT_PAGE_BUFFER_ALIGNMENT;
use lance_file::reader::{FileReader, FileReaderOptions, ReadEstimate};
use lance_file::version::LanceFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_index::IndexType;
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::prefilter::NoFilter;
use lance_index::scalar::ScalarIndexParams;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::planes::EntryColumns;
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::storage::RABIT_PARTITION_PLANES;
use lance_index::vector::{ApproxMode, Query, VectorIndex};
use lance_io::read_budget::{DEFAULT_MIN_UNIT_BYTES, QueryId, ReadMemoryBudget};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::StorageParams;
use lance_io::utils::tracking_store::IoStats;
use mock_instant::thread_local::MockClock;
use rand::{Rng, RngCore, SeedableRng};
use rstest::rstest;

use super::dataset_scanner_read::v2_blob_array;
use crate::Dataset;
use crate::blob::blob_field;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::fragment::FragReadConfig;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::{ColumnOrdering, DecodedColumnWidths};
use crate::dataset::{ColumnAlteration, ProjectionRequest, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::VectorIndexParams;
use crate::index::vector::ivf::search_memory::{
    PartitionReservation, PartitionSearchMemory, SegmentSearchMemory, with_partition_memory,
};
use crate::index::vector::ivf::v2::{IVFIndex, IvfFlatIndex, load_shared_quantized_partition};
use crate::io::exec::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode, GatherProbe, io_buffer_size,
};
use crate::io::exec::read_budget::{PROBE_UNIT_ROWS, ScanBudget, UnitSplitter, plan_units};
use crate::io::exec::utils::IndexMetrics;
use crate::io::exec::{LanceScanConfig, LanceScanExec, TakeExec};
use crate::session::{ResidentColumnsSetting, Session};
use crate::utils::test::{DatagenExt, FailingProxyStore, FragmentCount, FragmentRowCount};

/// The shapes of column the read budget is checked against.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Int,
    Utf8,
    VarBinary,
    FixedBinary,
    ListOfBinary,
    Vector,
    Struct,
    LargeBinary,
    /// Few distinct strings, dictionary encoded.
    LowCardinality,
    AllNull,
}

impl Shape {
    /// The column's generator and the rows of a table of a few MB.
    fn generator(self) -> (Box<dyn ArrayGenerator>, u64) {
        match self {
            Self::Int => (array::step::<Int32Type>(), 64 * 1024),
            Self::Utf8 => (array::rand_utf8(ByteCount::from(100), false), 16 * 1024),
            Self::VarBinary => (
                array::rand_varbin(ByteCount::from(1), ByteCount::from(8192)),
                2048,
            ),
            Self::FixedBinary => (array::rand_fixedbin(ByteCount::from(2048), true), 4096),
            Self::ListOfBinary => (
                array::rand_list_any(array::rand_fixedbin(ByteCount::from(4096), true), false),
                1024,
            ),
            Self::Vector => (array::rand_vec::<Float32Type>(128.into()), 8192),
            Self::Struct => (
                array::rand_struct(Fields::from(vec![
                    Field::new("a", DataType::Int32, true),
                    Field::new("b", DataType::Utf8, true),
                ])),
                16 * 1024,
            ),
            Self::LowCardinality => (
                array::cycle_utf8_literals(&["red", "green", "blue", "yellow"]),
                64 * 1024,
            ),
            Self::AllNull => (
                array::rand_utf8(ByteCount::from(100), false).with_random_nulls(1.0),
                16 * 1024,
            ),
            // Rows larger than the tighter limits below.
            Self::LargeBinary => (
                array::rand_varbin(ByteCount::from(256 * 1024), ByteCount::from(1024 * 1024)),
                64,
            ),
        }
    }

    /// The column of [`Self::generator`] at about a sixteenth of the bytes,
    /// so it spans as many [`SMALL_UNIT_BYTES`] units as that table spans
    /// default units. Wide values narrow but stay at 256 bytes or more, so
    /// they keep their encoding, and every shape but large binary keeps over
    /// `PROBE_UNIT_ROWS` rows per fragment of four.
    fn small_generator(self) -> (Box<dyn ArrayGenerator>, u64) {
        match self {
            Self::VarBinary => (
                array::rand_varbin(ByteCount::from(1), ByteCount::from(1024)),
                1024,
            ),
            Self::FixedBinary => (array::rand_fixedbin(ByteCount::from(256), true), 2048),
            Self::ListOfBinary => (
                array::rand_list_any(array::rand_fixedbin(ByteCount::from(256), true), false),
                1024,
            ),
            Self::Vector => (array::rand_vec::<Float32Type>(128.into()), 1024),
            // Rows still at least a unit and an eighth of the tighter limits.
            Self::LargeBinary => (
                array::rand_varbin(ByteCount::from(64 * 1024), ByteCount::from(256 * 1024)),
                64,
            ),
            // Split units of a sixteenth of the nulls make no more requests
            // than one unit, so a split that adds requests would go unseen.
            Self::AllNull => self.generator(),
            Self::Int | Self::Utf8 | Self::Struct | Self::LowCardinality => {
                let (generator, rows) = self.generator();
                (generator, rows / 16)
            }
        }
    }
}

/// Units a sixteenth of the default, for tables a sixteenth the size.
pub(super) const SMALL_UNIT_BYTES: u64 = DEFAULT_MIN_UNIT_BYTES / 16;

/// Writes `id` and a `value` column of `shape` in `fragments` fragments.
async fn write(
    dir: &str,
    version: LanceFileVersion,
    shape: Shape,
    fragments: u32,
    max_page_bytes: Option<u64>,
) -> u64 {
    write_generated(dir, version, shape.generator(), fragments, max_page_bytes).await
}

/// [`write`] of [`Shape::small_generator`], to read with [`SMALL_UNIT_BYTES`].
async fn write_small(
    dir: &str,
    version: LanceFileVersion,
    shape: Shape,
    fragments: u32,
    max_page_bytes: Option<u64>,
) -> u64 {
    write_generated(
        dir,
        version,
        shape.small_generator(),
        fragments,
        max_page_bytes,
    )
    .await
}

async fn write_generated(
    dir: &str,
    version: LanceFileVersion,
    (generator, rows): (Box<dyn ArrayGenerator>, u64),
    fragments: u32,
    max_page_bytes: Option<u64>,
) -> u64 {
    let rows_per_fragment = (rows / fragments as u64).max(1) as u32;
    let params = WriteParams {
        max_rows_per_file: rows_per_fragment as usize,
        data_storage_version: Some(version),
        file_writer_options: max_page_bytes.map(|max_page_bytes| FileWriterOptions {
            max_page_bytes: Some(max_page_bytes),
            data_cache_bytes: Some(max_page_bytes),
            ..Default::default()
        }),
        ..Default::default()
    };
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", generator)
        .into_dataset_with_params(
            dir,
            FragmentCount::from(fragments),
            FragmentRowCount::from(rows_per_fragment),
            Some(params),
        )
        .await
        .unwrap();
    rows_per_fragment as u64 * fragments as u64
}

pub(super) async fn open(dir: &str, limit: Option<u64>) -> Arc<Dataset> {
    let mut session = Session::default();
    if let Some(limit) = limit {
        session = session.with_read_memory_limit(limit);
    }
    open_with(dir, session).await
}

/// [`open`] under `limit`, split into units of at least `min_unit_bytes`.
pub(super) async fn open_with_min_unit(dir: &str, limit: u64, min_unit_bytes: u64) -> Arc<Dataset> {
    let budget = ReadMemoryBudget::new(limit)
        .with_min_unit_bytes(min_unit_bytes)
        .unwrap();
    open_with(dir, Session::default().with_read_memory_budget(budget)).await
}

/// The dataset at `dir` opened on `session`.
async fn open_with(dir: &str, session: Session) -> Arc<Dataset> {
    // Through the object store, as remote storage is read, rather than the
    // local file reader.
    let dataset = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_session(Arc::new(session))
        .load()
        .await
        .unwrap();
    Arc::new(dataset)
}

fn compressed_strings() -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("value", DataType::Utf8, false).with_metadata(HashMap::from([(
            COMPRESSION_META_KEY.into(),
            "zstd".into(),
        )])),
    ]));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(StringArray::from(vec![
            "small".to_owned(),
            "a".repeat(4096),
            "b".repeat(4096),
        ]))],
    )
    .unwrap()
}

#[rstest]
#[case::scan(false)]
#[case::filtered_read(true)]
#[tokio::test]
async fn rebuilt_nodes_use_decoded_widths_in_a_cold_session(#[case] filtered: bool) {
    // Reopened snapshots need a nonzero commit timestamp to establish identity.
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempStrDir::default();
    let batch = compressed_strings();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(params),
    )
    .await
    .unwrap();
    let limit = Some(16 * 1024 * 1024);
    let source = open(&dir, limit).await;
    assert!(source.snapshot_identity().is_some());
    source.scan().batch_size(1).try_into_batch().await.unwrap();
    let widths = source
        .get_fragment(0)
        .unwrap()
        .cached_decoded_column_widths(source.schema());
    let value = source.schema().field("value").unwrap();
    let mean = widths.get(value).unwrap();
    let target = open(&dir, limit).await;
    assert_eq!(
        target
            .get_fragment(0)
            .unwrap()
            .cached_decoded_column_widths(target.schema())
            .get(value),
        None
    );
    let batches = if filtered {
        let build = |ds: &Arc<Dataset>| {
            FilteredReadExec::try_new(ds.clone(), FilteredReadOptions::basic_full_read(ds), None)
                .unwrap()
        };
        let read = build(&source).with_decoded_column_widths(widths);
        let read = read
            .with_projection(read.options().projection.clone())
            .unwrap();
        let rebuilt = build(&target);
        assert!(rebuilt.decoded_column_widths().is_none());
        let rebuilt = read.carry_read_estimates(rebuilt);
        assert_eq!(
            rebuilt.decoded_column_widths().unwrap().get(value),
            Some(mean)
        );
        collect(&rebuilt).await
    } else {
        let build = |ds: &Arc<Dataset>| fragment_scan(ds, None, LanceScanConfig::default());
        let scan = build(&source).with_decoded_column_widths(widths);
        let rebuilt = build(&target);
        assert!(rebuilt.decoded_column_widths().is_none());
        let rebuilt = scan.carry_read_estimates(rebuilt);
        assert_eq!(
            rebuilt.decoded_column_widths().unwrap().get(value),
            Some(mean)
        );
        collect(&rebuilt).await
    };
    let read = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(
        read["value"].as_string::<i32>(),
        batch["value"].as_string::<i32>()
    );
    let stats = target.session.read_budget().unwrap().stats();
    assert!(
        stats.peak_reserved_bytes >= (mean * batch.num_rows() as f64) as u64,
        "{stats:?}"
    );
    assert_released(&target);
}

#[tokio::test]
async fn decoded_width_requires_a_complete_file_and_survives_append() {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempStrDir::default();
    let batch = compressed_strings();
    let schema = batch.schema();
    let input = || RecordBatchIterator::new(vec![Ok(batch.clone())], schema.clone());
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(input(), &dir, Some(params)).await.unwrap();
    let mut dataset = open(&dir, Some(16 * 1024 * 1024)).await.as_ref().clone();
    dataset.append(input(), None).await.unwrap();

    let estimate = async |dataset: &Dataset, frag_id| {
        dataset
            .get_fragment(frag_id)
            .unwrap()
            .open(dataset.schema(), FragReadConfig::default())
            .await
            .unwrap()
            .estimate_read_for_budget(Arc::from([0..3]))
            .await
            .unwrap()
    };
    let cached = |id| {
        let fragment = dataset.get_fragment(id).unwrap();
        let store = &dataset.table_state.storage;
        store.io_stats_incremental();
        let widths = fragment.cached_decoded_column_widths(dataset.schema());
        let io = store.io_stats_incremental();
        assert!(io.requests.is_empty(), "{io:?}");
        assert_eq!((io.read_iops, io.read_bytes), (0, 0));
        widths
    };
    let value = dataset.schema().field("value").unwrap();
    assert_eq!(cached(0).get(value), None);
    let cold = estimate(&dataset, 0).await;
    assert!(cold.baseline.unknown_bytes > 0);
    assert!(cold.with_widths.is_none());
    let reader = dataset
        .get_fragment(0)
        .unwrap()
        .open(dataset.schema(), FragReadConfig::default())
        .await
        .unwrap();
    let partial = reader
        .read_ranges(Arc::from([0..1]), 1)
        .await
        .unwrap()
        .buffered(1)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(partial[0].num_rows(), 1);
    assert_eq!(cached(0).get(value), None);
    assert_eq!(estimate(&dataset, 0).await, cold);

    // A complete fragment can be learned even when the scan covers only a
    // subset of the dataset and produces more than one batch.
    let full = dataset
        .scan()
        .with_fragments(vec![dataset.fragments()[0].clone()])
        .batch_size(1)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        full["value"].as_string::<i32>(),
        batch["value"].as_string::<i32>()
    );
    let warm = estimate(&dataset, 0).await;
    assert_eq!(warm.baseline, cold.baseline);
    let initial = warm.with_widths.unwrap();
    assert_eq!(initial.bytes, warm.baseline.bytes);
    assert!(initial.decoded_bytes >= 2 * 4096);
    let learned = cached(0);
    let mean = learned.get(value).unwrap();
    assert!(mean >= 8192.0 / 3.0);
    assert!(cached(1).is_empty());

    assert!(estimate(&dataset, 1).await.with_widths.is_none());

    let scan =
        |ds: &Dataset| fragment_scan(&Arc::new(ds.clone()), None, LanceScanConfig::default());
    let previous = scan(&dataset).with_decoded_column_widths(learned);
    dataset.append(input(), None).await.unwrap();
    let current = scan(&dataset);
    assert_eq!(previous.schema(), current.schema());
    assert!(
        previous
            .carry_read_estimates(current)
            .decoded_column_widths()
            .is_none()
    );
    assert_eq!(estimate(&dataset, 0).await, warm);
    assert!(estimate(&dataset, 2).await.with_widths.is_none());

    const CALLER_BYTES_PER_ROW: u64 = 128 * 1024;
    let mut widths = DecodedColumnWidths::default();
    widths
        .insert(
            dataset.schema().field("value").unwrap(),
            CALLER_BYTES_PER_ROW as f64,
        )
        .unwrap();
    let budget = dataset.session.read_budget().unwrap();
    budget.reset_peak();
    let reread = dataset
        .scan()
        .with_fragments(vec![dataset.fragments()[0].clone()])
        .with_decoded_column_widths(widths)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        reread["value"].as_string::<i32>(),
        batch["value"].as_string::<i32>()
    );
    let peak = budget.stats().peak_reserved_bytes;
    assert!(
        peak >= initial.decoded_bytes && peak < CALLER_BYTES_PER_ROW,
        "{peak}"
    );
    assert_released(&dataset);
}

#[rstest]
#[case::scanner(false)]
#[case::row_stream(true)]
#[tokio::test]
async fn caller_decoded_width_sizes_first_reservation(#[case] row_stream: bool) {
    const TEXT_BYTES_PER_ROW: u64 = 128 * 1024;
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("value", Utf8, ["a", "bb", "ccc", "dddd"])
    )
    .unwrap();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(params),
    )
    .await
    .unwrap();
    let dataset = open(&dir, Some(16 * 1024 * 1024)).await;
    let mut widths = DecodedColumnWidths::default();
    widths
        .insert(
            dataset.schema().field("value").unwrap(),
            TEXT_BYTES_PER_ROW as f64,
        )
        .unwrap();
    widths
        .insert(dataset.schema().field("id").unwrap(), 8.0 * 1024.0 * 1024.0)
        .unwrap();
    let batches = if row_stream {
        let keys = arrow_array::record_batch!((ROW_ID, UInt64, [0, 1, 2, 3])).unwrap();
        let keys_schema = keys.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![keys]], keys_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(4);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input))
            .unwrap()
            .with_decoded_column_widths(widths);
        collect(&plan).await
    } else {
        vec![
            dataset
                .scan()
                .batch_size(4)
                .with_decoded_column_widths(widths)
                .try_into_batch()
                .await
                .unwrap(),
        ]
    };
    let read = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(
        read["value"].as_string::<i32>(),
        batch["value"].as_string::<i32>()
    );
    let stats = dataset.session.read_budget().unwrap().stats();
    assert!(
        stats.peak_reserved_bytes >= 4 * TEXT_BYTES_PER_ROW,
        "{stats:?}"
    );
    assert!(stats.peak_reserved_bytes < 1024 * 1024, "{stats:?}");
    assert_released(&dataset);
}

#[tokio::test]
async fn warmed_decoded_width_still_probes_a_skewed_tail() {
    const SMALL_ROWS: usize = 4096;
    const TAIL_ROWS: usize = 384;
    const TAIL_WIDTH: usize = 8 * 1024;
    const LIMIT: u64 = 16 * 1024 * 1024;
    let dir = TempStrDir::default();
    let field = Field::new("value", DataType::Utf8, false).with_metadata(HashMap::from([(
        COMPRESSION_META_KEY.into(),
        "zstd".into(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let mut rng = rand::rngs::StdRng::seed_from_u64(4);
    let mut values = vec!["x".to_owned(); SMALL_ROWS];
    values.extend((0..TAIL_ROWS).map(|_| {
        let mut value: String = (0..512)
            .map(|_| char::from(rng.random_range(b'a'..=b'z')))
            .collect();
        value.extend(std::iter::repeat_n('x', TAIL_WIDTH - value.len()));
        value
    }));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(values))]).unwrap();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &dir,
        Some(params),
    )
    .await
    .unwrap();
    let dataset = open(&dir, Some(LIMIT)).await;
    let mut full = dataset
        .scan()
        .batch_size(64)
        .try_into_stream()
        .await
        .unwrap();
    while full.try_next().await.unwrap().is_some() {}

    let reader = dataset
        .get_fragment(0)
        .unwrap()
        .open(dataset.schema(), FragReadConfig::default())
        .await
        .unwrap();
    let tail = SMALL_ROWS as u64..(SMALL_ROWS + TAIL_ROWS) as u64;
    let budget = dataset.session.read_budget().unwrap();
    let scan = ScanBudget::new(budget.reader(QueryId::unique()), Default::default());
    let warmed = reader
        .estimate_read_for_budget(Arc::from([tail.clone()]))
        .await
        .unwrap()
        .with_widths
        .unwrap();
    assert!(warmed.bytes + warmed.decoded_bytes <= scan.unit_bytes());

    let batch_size = TAIL_ROWS as u32;
    let mut planned = plan_units(&reader, &[tail], batch_size, &scan)
        .await
        .unwrap();
    assert_eq!(planned.len(), 1);
    let mut splitter = UnitSplitter::new(planned.pop().unwrap(), batch_size);
    let mut probe = splitter.next_unit(&reader, &scan).await.unwrap().unwrap();
    let probe_rows = probe.rows();
    assert!(probe_rows <= PROBE_UNIT_ROWS);
    let reservation = scan.admission().reserve_unit(&mut probe).await;
    let mut batches = reader
        .with_io_stats(reservation.clone())
        .read_ranges(probe.ranges.into(), batch_size)
        .await
        .unwrap()
        .buffered(1);
    let batch = batches.try_next().await.unwrap().unwrap();
    assert_eq!(batch.num_rows() as u64, probe_rows);
    assert_eq!(batch["value"].as_string::<i32>().value(0).len(), TAIL_WIDTH);
    reservation.observe_decoded(&batch);
    drop(batches);
    drop(reservation);

    assert!(scan.is_measured());
    let next = splitter.next_unit(&reader, &scan).await.unwrap().unwrap();
    assert!(next.rows() < TAIL_ROWS as u64 - probe_rows);
    assert_released(&dataset);
}

#[tokio::test]
async fn decoded_width_follows_physical_children_across_a_rename() {
    let dir = TempStrDir::default();
    let children = Fields::from(vec![
        Field::new("a", DataType::Utf8, false),
        Field::new("b", DataType::Utf8, false),
    ]);
    let wide = "wide".repeat(1024);
    let nested = StructArray::new(
        children,
        vec![
            Arc::new(StringArray::from(vec!["x"; 4])),
            Arc::new(StringArray::from(vec![wide.as_str(); 4])),
        ],
        None,
    );
    let batch = RecordBatch::try_from_iter([("s", Arc::new(nested) as ArrayRef)]).unwrap();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(params),
    )
    .await
    .unwrap();
    let mut dataset = open(&dir, Some(16 * 1024 * 1024)).await.as_ref().clone();
    let version_before_rename = dataset.version().version;
    let before_rename = dataset.schema().project(&["s.a"]).unwrap();
    let path = dataset.fragments()[0].files[0].path.clone();
    let estimate = async |dataset: &Dataset| {
        let projection = dataset.schema().project(&["s.a"]).unwrap();
        dataset
            .get_fragment(0)
            .unwrap()
            .open(&projection, FragReadConfig::default())
            .await
            .unwrap()
            .estimate_read_for_budget(Arc::from([0..4]))
            .await
            .unwrap()
    };
    dataset
        .scan()
        .project(&["s.a"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let warm = estimate(&dataset).await;
    assert!(warm.with_widths.is_some());
    let learned = dataset
        .get_fragment(0)
        .unwrap()
        .cached_decoded_column_widths(&before_rename);
    assert!(learned.get(&before_rename.fields[0]).is_some());
    assert_eq!(learned.get(&dataset.schema().fields[0]), None);

    dataset
        .alter_columns(&[
            ColumnAlteration::new("s.a".into()).rename("old".into()),
            ColumnAlteration::new("s.b".into()).rename("a".into()),
        ])
        .await
        .unwrap();
    let renamed = dataset.schema().project(&["s.a"]).unwrap();
    assert_eq!(dataset.fragments()[0].files[0].path, path);
    assert_eq!(renamed.fields[0].id, before_rename.fields[0].id);
    assert_eq!(
        renamed.fields[0].data_type(),
        before_rename.fields[0].data_type()
    );
    assert_ne!(
        renamed.fields[0].children[0].id,
        before_rename.fields[0].children[0].id
    );
    assert!(estimate(&dataset).await.with_widths.is_none());
    assert_eq!(learned.get(&renamed.fields[0]), None);
    assert_eq!(
        dataset
            .get_fragment(0)
            .unwrap()
            .cached_decoded_column_widths(&renamed)
            .get(&renamed.fields[0]),
        None
    );

    let reopened = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_session(dataset.session.clone())
        .load()
        .await
        .unwrap();
    let old_version = reopened
        .checkout_version(version_before_rename)
        .await
        .unwrap();
    assert_eq!(estimate(&old_version).await, warm);
    assert!(estimate(&reopened).await.with_widths.is_none());
    let read = reopened
        .scan()
        .project(&["s.a"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let values = read["s.a"].as_string::<i32>();
    assert_eq!(values, batch["s"].as_struct().column(1).as_string::<i32>());
    let learned = estimate(&reopened).await.with_widths.unwrap();
    assert!(learned.decoded_bytes >= (4 * wide.len()) as u64);
    assert_released(&reopened);
}

/// The rows of `batches` in `id` order, so reads that return rows in any
/// order or batching compare equal.
fn by_id(batches: Vec<RecordBatch>) -> Option<RecordBatch> {
    let schema = batches.first()?.schema();
    let batch = concat_batches(&schema, &batches).unwrap();
    let order = sort_to_indices(&batch["id"], None, None).unwrap();
    Some(take_record_batch(&batch, &order).unwrap())
}

fn context() -> Arc<TaskContext> {
    Arc::new(TaskContext::default())
}

/// A whole-fragment scan of `columns` (all when `None`) through `LanceScanExec`.
fn fragment_scan(
    dataset: &Arc<Dataset>,
    columns: Option<&[&str]>,
    config: LanceScanConfig,
) -> LanceScanExec {
    let schema = match columns {
        Some(columns) => dataset.schema().project(columns).unwrap(),
        None => dataset.schema().clone(),
    };
    LanceScanExec::new(
        dataset.clone(),
        dataset.fragments().clone(),
        None,
        Arc::new(schema),
        config,
    )
}

async fn collect(plan: &dyn ExecutionPlan) -> Vec<RecordBatch> {
    plan.execute(0, context())
        .unwrap()
        .try_collect()
        .await
        .unwrap()
}

/// What `read` returns, and the storage requests it makes on `dataset`.
pub(super) async fn with_io_stats<T>(
    dataset: &Dataset,
    read: impl std::future::Future<Output = T>,
) -> (T, IoStats) {
    dataset.table_state.storage.io_stats_incremental();
    let result = read.await;
    (result, dataset.table_state.storage.io_stats_incremental())
}

/// Fails the test if `read` does not finish in `secs` seconds.
pub(super) async fn within<T>(secs: u64, read: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(secs), read)
        .await
        .expect("a budgeted read hung")
}

/// The read paths a budget governs.
#[derive(Clone, Copy, Debug)]
enum Read {
    /// A full scan.
    Scan,
    /// A filtered scan that loads `value` only for matching rows.
    FilteredScan,
    /// A scan with a limit and an offset.
    LimitedScan,
    /// `Dataset::take` of scattered rows, with duplicates and out of order.
    Take,
    /// A whole-fragment scan through `LanceScanExec`.
    FragmentScan,
    /// Row addresses from a scan, then `value` through `TakeExec`.
    TakeExec,
    /// A filtered read split into partitions read at once.
    Partitions,
}

const READS: [Read; 7] = [
    Read::Scan,
    Read::FilteredScan,
    Read::LimitedScan,
    Read::Take,
    Read::FragmentScan,
    Read::TakeExec,
    Read::Partitions,
];

async fn read(dataset: &Arc<Dataset>, read: Read, batch_size: usize, rows: u64) -> RecordBatch {
    let batches: Vec<RecordBatch> = match read {
        Read::Scan | Read::FilteredScan | Read::LimitedScan => {
            let mut scanner = dataset.scan();
            scanner
                .batch_size(batch_size)
                .project(&["id", "value"])
                .unwrap();
            match read {
                Read::FilteredScan => {
                    scanner.filter("id % 7 = 3").unwrap();
                }
                Read::LimitedScan => {
                    scanner.limit(Some(10), Some(5)).unwrap();
                }
                _ => {}
            }
            vec![scanner.try_into_batch().await.unwrap()]
        }
        Read::Take => {
            // Rows that exist after any deletions.
            let rows = rows.min(dataset.count_rows(None).await.unwrap() as u64);
            let mut rows: Vec<u64> = (0..rows).step_by(13).collect();
            rows.reverse();
            rows.extend_from_slice(&[0, 0, rows[0]]);
            let projection = ProjectionRequest::from_columns(["id", "value"], dataset.schema());
            // In request order: compared as is, not sorted.
            return dataset.take(&rows, projection).await.unwrap();
        }
        Read::FragmentScan => {
            let config = LanceScanConfig {
                batch_size,
                ..Default::default()
            };
            collect(&fragment_scan(dataset, Some(&["id", "value"]), config)).await
        }
        Read::TakeExec => collect(&take_exec(dataset, dataset, batch_size))
            .await
            .into_iter()
            .map(|batch| {
                let schema = batch.schema();
                let columns = [
                    schema.index_of("id").unwrap(),
                    schema.index_of("value").unwrap(),
                ];
                batch.project(&columns).unwrap()
            })
            .collect(),
        Read::Partitions => {
            let mut options = FilteredReadOptions::basic_full_read(dataset)
                .with_batch_size(batch_size as u32)
                .with_projection(
                    dataset
                        .empty_projection()
                        .union_columns(["id", "value"], lance_core::datatypes::OnMissing::Error)
                        .unwrap(),
                );
            options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(3);
            let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
            let context = context();
            let partitions = futures::future::try_join_all((0..3).map(|partition| {
                plan.execute(partition, context.clone())
                    .unwrap()
                    .try_collect::<Vec<_>>()
            }))
            .await
            .unwrap();
            partitions.into_iter().flatten().collect()
        }
    };
    by_id(batches).unwrap_or_else(|| RecordBatch::new_empty(Arc::new(dataset.schema().into())))
}

/// `TakeExec` of `value` on `dataset`, for the row addresses of a scan of
/// `input`.
fn take_exec(input: &Arc<Dataset>, dataset: &Arc<Dataset>, batch_size: usize) -> TakeExec {
    let config = LanceScanConfig {
        batch_size,
        with_row_address: true,
        ..Default::default()
    };
    let scan = fragment_scan(input, Some(&["id"]), config);
    let value = dataset
        .empty_projection()
        .union_column("value", OnMissing::Error)
        .unwrap();
    TakeExec::try_new(dataset.clone(), Arc::new(scan), value)
        .unwrap()
        .unwrap()
}

pub(super) async fn read_all(
    dataset: &Arc<Dataset>,
    batch_size: usize,
    rows: u64,
) -> Vec<RecordBatch> {
    let mut results = Vec::new();
    for kind in READS {
        results.push(read(dataset, kind, batch_size, rows).await);
    }
    results
}

pub(super) fn assert_released(dataset: &Dataset) {
    let budget = dataset.session.read_budget().unwrap();
    assert_eq!(budget.reserved_bytes(), 0, "a read kept a reservation");
    assert_eq!(
        budget.waiting_readers(),
        0,
        "a read left an admission waiting"
    );
}

/// Waits until at least `count` admissions wait for memory.
async fn wait_for_waiters(budget: &ReadMemoryBudget, count: usize) {
    within(30, async {
        while budget.waiting_readers() < count {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
}

/// Waits for spawned reads of dropped streams to wind down and release.
pub(super) async fn assert_released_eventually(dataset: &Dataset) {
    let budget = dataset.session.read_budget().unwrap();
    for _ in 0..1000 {
        if budget.reserved_bytes() == 0 && budget.waiting_readers() == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!(
        "{} bytes stayed reserved and {} admissions waiting",
        budget.reserved_bytes(),
        budget.waiting_readers()
    );
}

/// Every read path, run at once, returns exactly what it returns without a
/// limit, for every file version and column shape, when every unit overdraws.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_match_unbudgeted(
    #[values(
        LanceFileVersion::V2_0,
        LanceFileVersion::V2_1,
        LanceFileVersion::V2_2,
        LanceFileVersion::V2_3
    )]
    version: LanceFileVersion,
    #[values(
        Shape::Int,
        Shape::Utf8,
        Shape::VarBinary,
        Shape::FixedBinary,
        Shape::ListOfBinary,
        Shape::Vector,
        Shape::Struct,
        Shape::LargeBinary,
        Shape::LowCardinality,
        Shape::AllNull
    )]
    shape: Shape,
) {
    let dir = TempStrDir::default();
    let rows = write_small(&dir, version, shape, 4, None).await;
    let expected = read_all(&open(&dir, None).await, 1024, rows).await;
    let dataset = open_with_min_unit(&dir, 1, SMALL_UNIT_BYTES).await;
    within(300, async {
        let concurrent = futures::future::join_all(READS.iter().map(|kind| {
            let dataset = dataset.clone();
            async move { read(&dataset, *kind, 1024, rows).await }
        }))
        .await;
        assert_eq!(concurrent, expected);
    })
    .await;
    assert_released_eventually(&dataset).await;
}

/// Each read path reserves memory under a read memory limit. `TakeExec` takes its row
/// addresses from an unlimited scan, so only the take can reserve.
#[rstest]
#[case::scan(Read::Scan)]
#[case::filtered_scan(Read::FilteredScan)]
#[case::limited_scan(Read::LimitedScan)]
#[case::take(Read::Take)]
#[case::fragment_scan(Read::FragmentScan)]
#[case::take_exec(Read::TakeExec)]
#[case::partitions(Read::Partitions)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_every_read_path_is_budgeted(#[case] kind: Read) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 4, None).await;
    let dataset = open(&dir, Some(1)).await;
    if let Read::TakeExec = kind {
        let take = take_exec(&open(&dir, None).await, &dataset, 1024);
        within(300, collect(&take)).await;
    } else {
        within(300, read(&dataset, kind, 1024, rows)).await;
    }
    let stats = dataset.session.read_budget().unwrap().stats();
    assert!(stats.peak_reserved_bytes > 0, "{kind:?} reserved nothing");
    assert_released(&dataset);
}

/// Compaction under a read memory limit admits each fragment it rewrites, whether every
/// fragment overdraws or they fit, and writes the same rows.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_compaction(#[values(1, 4 * 1024 * 1024)] limit: u64) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 8, None).await;
    let expected = read(&open(&dir, None).await, Read::Scan, 1024, rows).await;
    let dataset = open(&dir, Some(limit)).await;
    let budget = dataset.session.read_budget().unwrap().clone();
    let mut dataset = (*dataset).clone();
    within(
        300,
        compact_files(&mut dataset, CompactionOptions::default(), None),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    assert!(
        budget.stats().peak_reserved_bytes > 0,
        "compaction read without admission"
    );
    let dataset = Arc::new(dataset);
    assert_eq!(read(&dataset, Read::Scan, 1024, rows).await, expected);
    assert_released(&dataset);
}

/// Writes `rows` rows of an id and a `payload`-byte binary value of random,
/// so incompressible, bytes.
async fn write_payloads(dir: &TempStrDir, rows: u32, payload: usize) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let source = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..rows as i32)) as ArrayRef,
        ),
        (
            "value",
            Arc::new(BinaryArray::from_iter_values((0..rows).map(|_| {
                let mut value = vec![0u8; payload];
                rng.fill_bytes(&mut value);
                value
            }))) as ArrayRef,
        ),
    ])
    .unwrap();
    let schema = source.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(source)], schema),
        dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// A row-stream read of `dataset` for the row ids in `row_ids`, as one input
/// batch.
async fn read_row_ids(dataset: &Arc<Dataset>, row_ids: Vec<u64>) -> Vec<RecordBatch> {
    let input =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(row_ids)) as ArrayRef)])
            .unwrap();
    let rows =
        MemorySourceConfig::try_new_exec(&[vec![input.clone()]], input.schema(), None).unwrap();
    let options = FilteredReadOptions::basic_full_read(dataset);
    let read = FilteredReadExec::try_new(dataset.clone(), options, Some(rows)).unwrap();
    within(300, collect(&read)).await
}

/// A row-stream read copies a fetched value once per repeat of its key, and
/// the expanded output is charged until it is emitted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_charges_repeated_keys() {
    const PAYLOAD: usize = 64 * 1024;
    const REPEATS: usize = 64;
    let dir = TempStrDir::default();
    write_payloads(&dir, 4, PAYLOAD).await;
    let dataset = open(&dir, Some(1 << 30)).await;
    // Row address 0 of fragment 0, repeated.
    let batches = read_row_ids(&dataset, vec![0; REPEATS]).await;
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        REPEATS
    );
    let peak = dataset
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(
        peak >= (REPEATS * PAYLOAD) as u64,
        "{peak} bytes reserved for {REPEATS} copies of a {PAYLOAD}-byte value"
    );
    assert_released(&dataset);
}

/// Under a limit, a row-stream read splits a large input batch, so it holds
/// about one unit at a time rather than every row of the batch.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_row_stream_splits_large_input_batches() {
    const PAYLOAD: usize = 64 * 1024;
    const ROWS: u32 = 256;
    const LIMIT: u64 = 4 << 20;
    let dir = TempStrDir::default();
    write_payloads(&dir, ROWS, PAYLOAD).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let batches = read_row_ids(&dataset, (0..ROWS as u64).collect()).await;
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        ROWS as usize
    );
    let peak = dataset
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(
        peak <= LIMIT,
        "{peak} bytes reserved under a limit of {LIMIT}"
    );
    assert_released(&dataset);
}

/// Partitions of a budgeted read keep reading every unit after the plan that
/// started them is dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_outlive_their_plan() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 40, None).await;
    let dataset = open(&dir, Some(1)).await;
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_fragment_readahead(1)
        .with_projection(
            dataset
                .empty_projection()
                .union_columns(["id"], OnMissing::Error)
                .unwrap(),
        );
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(3);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let context = context();
    let partitions: Vec<_> = (0..3)
        .map(|partition| plan.execute(partition, context.clone()).unwrap())
        .collect();
    drop(plan);
    let read = within(
        300,
        futures::future::try_join_all(
            partitions
                .into_iter()
                .map(|partition| partition.try_collect::<Vec<_>>()),
        ),
    )
    .await
    .unwrap();
    let read_rows: usize = read.iter().flatten().map(RecordBatch::num_rows).sum();
    assert_eq!(read_rows as u64, rows);
    assert_released_eventually(&dataset).await;
}

/// Compaction cancelled while its reads wait for memory leaves no admission
/// waiting.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_cancelled_compaction_stops_waiting() {
    const LIMIT: u64 = 4 * 1024 * 1024;
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 8, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let budget = dataset.session.read_budget().unwrap().clone();
    // Another query holds the overdraft and the whole limit.
    let held = budget
        .reader(QueryId::unique())
        .admission()
        .reserve(LIMIT + 1)
        .await;
    let mut compacted = (*dataset).clone();
    let compaction = tokio::spawn(async move {
        compact_files(&mut compacted, CompactionOptions::default(), None).await
    });
    wait_for_waiters(&budget, 1).await;
    assert!(!compaction.is_finished(), "compaction read without room");
    compaction.abort();
    let _ = compaction.await;
    // The overdraft is still held, so a waiting read could only have left
    // by being dropped.
    within(30, async {
        while budget.waiting_readers() > 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    drop(held);
    // Aborting compaction does not join its spawned reads.
    assert_released_eventually(&dataset).await;
}

/// Under a read memory limit, a filtered read has no I/O buffer of its own unless one is
/// set on it: the limit's admissions already count its bytes in flight.
#[tokio::test]
async fn test_limit_replaces_the_default_io_buffer() {
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::Int, 1, None).await;
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let options = FilteredReadOptions::basic_full_read(&dataset);
    assert_eq!(io_buffer_size(&dataset, &options), Some(0));
    let options = options.with_io_buffer_size(4096);
    assert_eq!(io_buffer_size(&dataset, &options), Some(4096));
}

/// A limit that never binds makes exactly the storage requests an unlimited
/// read makes.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_unbinding_limit_adds_no_requests(
    #[values(
        Shape::Int,
        Shape::Utf8,
        Shape::VarBinary,
        Shape::FixedBinary,
        Shape::ListOfBinary,
        Shape::Vector,
        Shape::Struct,
        Shape::LargeBinary,
        Shape::LowCardinality,
        Shape::AllNull
    )]
    shape: Shape,
) {
    let dir = TempStrDir::default();
    let rows = write_small(&dir, LanceFileVersion::V2_2, shape, 4, None).await;
    let unbudgeted = open(&dir, None).await;
    let (expected, unbudgeted_io) =
        with_io_stats(&unbudgeted, read_all(&unbudgeted, 1024, rows)).await;
    let dataset = open(&dir, Some(u64::MAX)).await;
    let (actual, io) = with_io_stats(&dataset, within(300, read_all(&dataset, 1024, rows))).await;
    assert_eq!(actual, expected);
    assert_eq!(
        io.read_iops, unbudgeted_io.read_iops,
        "a limit that never binds added requests"
    );
    assert_released(&dataset);
}

/// A fragment whose first rows are all deleted is read in a few requests:
/// the unit cut down to measure decodes no rows, and the units after it are
/// not cut down too.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_deleted_rows_do_not_shrink_every_unit() {
    const ROWS: u32 = 20_000;
    let dir = TempStrDir::default();
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::rand_utf8(ByteCount::from(100), false))
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(1),
            FragmentRowCount::from(ROWS),
            Some(WriteParams {
                max_rows_per_file: ROWS as usize,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .delete("id < 16000")
        .await
        .unwrap();
    let scan = |dataset: Arc<Dataset>| async move {
        let plan = fragment_scan(&dataset, None, LanceScanConfig::default());
        with_io_stats(&dataset, within(300, collect(&plan))).await
    };
    let (expected, unbudgeted_io) = scan(open(&dir, None).await).await;
    // A fragment many units of this limit would not be measured whole.
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let (actual, io) = scan(dataset.clone()).await;
    assert_eq!(by_id(actual), by_id(expected));
    assert!(
        io.read_iops <= unbudgeted_io.read_iops + 16,
        "{} requests under a limit, {} without",
        io.read_iops,
        unbudgeted_io.read_iops
    );
    assert_released(&dataset);
}

/// Sessions given the same budget share one limit.
#[test]
fn test_sessions_share_a_budget() {
    let budget = Arc::new(ReadMemoryBudget::new(1 << 20));
    let first = Session::default().with_read_memory_budget(budget.clone());
    let second = Session::default().with_read_memory_budget(budget.clone());
    assert!(Arc::ptr_eq(first.read_budget().unwrap(), &budget));
    assert!(Arc::ptr_eq(second.read_budget().unwrap(), &budget));
}

/// Every read path returns what it returns without a limit for any batch size,
/// whether every unit overdraws or units wait for each other.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_any_batch_size(#[values(3, 1024, 65536)] batch_size: usize) {
    let dir = TempStrDir::default();
    let rows = write_small(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 4, None).await;
    let expected = read_all(&open(&dir, None).await, batch_size, rows).await;
    for limit in [1, 4 * SMALL_UNIT_BYTES] {
        let dataset = open_with_min_unit(&dir, limit, SMALL_UNIT_BYTES).await;
        let actual = within(300, read_all(&dataset, batch_size, rows)).await;
        assert_eq!(actual, expected, "limit {limit}");
        assert_released(&dataset);
    }
}

/// Many queries at once, each a different read path, under a read memory limit far below
/// what they want together.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_many_concurrent_budgeted_reads() {
    let dir = TempStrDir::default();
    let rows = write_small(&dir, LanceFileVersion::V2_2, Shape::LargeBinary, 8, None).await;
    let expected = read_all(&open(&dir, None).await, 1024, rows).await;
    let dataset = open_with_min_unit(&dir, 4 * SMALL_UNIT_BYTES, SMALL_UNIT_BYTES).await;
    let reads = (0..4 * READS.len()).map(|query| {
        let (dataset, kind) = (dataset.clone(), READS[query % READS.len()]);
        async move { (query % READS.len(), read(&dataset, kind, 1024, rows).await) }
    });
    let results = within(300, futures::future::join_all(reads)).await;
    for (kind, result) in results {
        assert_eq!(result, expected[kind], "{:?}", READS[kind]);
    }
    assert_released(&dataset);
}

/// Tiny pages, pages larger than the limit, and hundreds of tiny fragments.
#[rstest]
#[case::tiny_pages(Shape::Utf8, 4, Some(4096))]
#[case::huge_pages(Shape::FixedBinary, 4, Some(1 << 30))]
#[case::many_fragments(Shape::FixedBinary, 200, None)]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_extreme_layouts(
    #[case] shape: Shape,
    #[case] fragments: u32,
    #[case] max_page_bytes: Option<u64>,
) {
    let dir = TempStrDir::default();
    let rows = write_small(
        &dir,
        LanceFileVersion::V2_2,
        shape,
        fragments,
        max_page_bytes,
    )
    .await;
    let expected = read_all(&open(&dir, None).await, 1024, rows).await;
    let dataset = open_with_min_unit(&dir, 4 * SMALL_UNIT_BYTES, SMALL_UNIT_BYTES).await;
    assert_eq!(within(300, read_all(&dataset, 1024, rows)).await, expected);
    assert_released(&dataset);
}

/// Writes vectors with a BTree index on `id` and an IVF_FLAT index on `value`.
async fn write_indexed(dir: &str) -> u64 {
    let rows = write(dir, LanceFileVersion::V2_2, Shape::Vector, 4, None).await;
    let mut dataset = (*open(dir, None).await).clone();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(4, lance_linalg::distance::MetricType::L2),
            true,
        )
        .await
        .unwrap();
    rows
}

fn query_vector() -> arrow_array::Float32Array {
    arrow_array::Float32Array::from(vec![0.5; 128])
}

/// Index-driven reads: a scalar-index filter loads scattered rows, and a
/// vector search refines its candidates with a take.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_index_reads() {
    let dir = TempStrDir::default();
    let rows = write_indexed(&dir).await;
    let query = query_vector();
    let search = |dataset: Arc<Dataset>| {
        let query = query.clone();
        async move {
            let mut filtered = dataset.scan();
            filtered
                .filter("id < 50 OR id = 4000 OR id > 8100")
                .unwrap()
                .project(&["id", "value"])
                .unwrap();
            let filtered = by_id(vec![filtered.try_into_batch().await.unwrap()]);
            let mut knn = dataset.scan();
            knn.nearest("value", &query, 10)
                .unwrap()
                .refine(4)
                .project(&["id"])
                .unwrap();
            let knn = by_id(vec![knn.try_into_batch().await.unwrap()]);
            (filtered, knn)
        }
    };
    let expected = search(open(&dir, None).await).await;
    assert_eq!(
        expected.0.as_ref().map(RecordBatch::num_rows),
        Some(50 + 1 + (rows as usize - 8101))
    );
    for limit in [1, 4 * 1024 * 1024] {
        let dataset = open(&dir, Some(limit)).await;
        let actual = within(300, search(dataset.clone())).await;
        assert_eq!(actual, expected, "limit {limit}");
        assert_released(&dataset);
    }
}

/// Index searches that read no table data, so only their index loads reserve.
#[derive(Clone, Copy, Debug)]
enum IndexSearch {
    /// An IVF search, which loads partitions.
    Vector,
    /// A BTree equality filter, which loads a page.
    BTree,
    /// A BTree filter every page matches in full, which reads only their row
    /// ids when the index cache is off.
    BTreeAllIds,
    /// The first rows by `id`, which the ordered index scan walks the BTree
    /// for.
    OrderedBTree,
    /// An IVF search prefiltered by a BTree filter.
    PrefilteredVector,
}

/// The row ids `search` finds, without reading any column.
async fn index_search(dataset: &Arc<Dataset>, search: IndexSearch) -> RecordBatch {
    let mut scanner = dataset.scan();
    match search {
        IndexSearch::Vector => {
            scanner.nearest("value", &query_vector(), 10).unwrap();
        }
        IndexSearch::BTree => {
            scanner.filter("id = 4000").unwrap();
        }
        IndexSearch::BTreeAllIds => {
            scanner.filter("id >= 0").unwrap();
        }
        IndexSearch::OrderedBTree => {
            scanner
                .order_by(Some(vec![ColumnOrdering::asc_nulls_last("id".into())]))
                .unwrap()
                .limit(Some(10), None)
                .unwrap();
        }
        IndexSearch::PrefilteredVector => {
            scanner
                .nearest("value", &query_vector(), 10)
                .unwrap()
                .prefilter(true)
                .filter("id < 4000")
                .unwrap();
        }
    }
    scanner.with_row_id().project::<&str>(&[]).unwrap();
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    concat_batches(&batches[0].schema(), &batches).unwrap()
}

/// An index search on a cold cache reserves what its index loads read and
/// releases it once loaded, so it peaks above the same search on a warm cache.
#[rstest]
#[case::vector(IndexSearch::Vector)]
#[case::btree(IndexSearch::BTree)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_index_loads_reserve_the_budget(#[case] search: IndexSearch) {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let expected = index_search(&open(&dir, None).await, search).await;
    assert!(expected.num_rows() > 0);
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let budget = dataset.session.read_budget().unwrap();
    let mut peaks = Vec::new();
    for _ in 0..2 {
        budget.reset_peak();
        assert_eq!(index_search(&dataset, search).await, expected);
        assert_released(&dataset);
        peaks.push(budget.stats().peak_reserved_bytes);
    }
    assert!(peaks[0] > peaks[1], "cold peak {peaks:?} not above warm");
}

/// A finite task pool that records the peak the IVF search's partition
/// admission reserves in it.
#[derive(Debug)]
struct IvfAdmissionPool {
    inner: GreedyMemoryPool,
    admitted: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

impl IvfAdmissionPool {
    const CONSUMER: &str = "IVF partition search";

    fn new() -> Self {
        Self {
            inner: GreedyMemoryPool::new(64 * 1024 * 1024),
            admitted: Default::default(),
            peak: Default::default(),
        }
    }

    fn admit(&self, reservation: &MemoryReservation, bytes: usize) {
        use std::sync::atomic::Ordering;
        if reservation.consumer().name() == Self::CONSUMER {
            let now = self.admitted.fetch_add(bytes, Ordering::SeqCst) + bytes;
            self.peak.fetch_max(now, Ordering::SeqCst);
        }
    }
}

impl std::fmt::Display for IvfAdmissionPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl MemoryPool for IvfAdmissionPool {
    fn name(&self) -> &str {
        "ivf admission"
    }
    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
        self.admit(reservation, additional);
    }
    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
        if reservation.consumer().name() == Self::CONSUMER {
            self.admitted
                .fetch_sub(shrink, std::sync::atomic::Ordering::SeqCst);
        }
    }
    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> datafusion::error::Result<()> {
        self.inner.try_grow(reservation, additional)?;
        self.admit(reservation, additional);
        Ok(())
    }
    fn reserved(&self) -> usize {
        self.inner.reserved()
    }
    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

/// The peaks a vector search for row ids reaches in the session's read
/// budget, when it has one, and in a finite task pool's partition admission,
/// when `pooled`; without it the search runs in an unbounded pool.
async fn vector_search_peaks(dataset: &Arc<Dataset>, pooled: bool) -> (Option<u64>, usize) {
    let budget = dataset.session.read_budget();
    if let Some(budget) = &budget {
        budget.reset_peak();
    }
    let pool = Arc::new(IvfAdmissionPool::new());
    let batch = vector_search_in(dataset, pooled.then(|| pool.clone())).await;
    assert!(batch.num_rows() > 0);
    assert_eq!(pool.reserved(), 0);
    if budget.is_some() {
        assert_released(dataset);
    }
    (
        budget.map(|budget| budget.stats().peak_reserved_bytes),
        pool.peak.load(std::sync::atomic::Ordering::SeqCst),
    )
}

/// The row ids of a vector search run in `pool`, or an unbounded pool.
async fn vector_search_in(
    dataset: &Arc<Dataset>,
    pool: Option<Arc<IvfAdmissionPool>>,
) -> RecordBatch {
    let mut runtime = RuntimeEnvBuilder::new();
    if let Some(pool) = pool {
        runtime = runtime.with_memory_pool(pool);
    }
    let context = Arc::new(TaskContext::default().with_runtime(runtime.build_arc().unwrap()));
    let mut scanner = dataset.scan();
    scanner.nearest("value", &query_vector(), 10).unwrap();
    scanner.with_row_id().project::<&str>(&[]).unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let batches = datafusion::physical_plan::collect(plan, context)
        .await
        .unwrap();
    concat_batches(&batches[0].schema(), &batches).unwrap()
}

/// How a RaBitQ (IVF_RQ) search loads its partitions.
#[derive(Clone, Copy, Debug)]
enum RabitPath {
    /// The direct scan an unlimited task pool takes, over cached codes.
    Direct,
    /// Code-only partition entries, as under a finite task pool.
    CodeOnly,
    /// The sign and ex planes of the plane cache.
    Planes,
}

/// A scan strategy that keeps the plane cache and leaves the search to the
/// built-in scan.
#[derive(Debug)]
struct PlaneCacheScan;

#[async_trait::async_trait]
impl crate::index::vector::ivf::v2::rabit_scan::RabitScan for PlaneCacheScan {
    fn cache_layout(&self) -> crate::index::vector::ivf::v2::rabit_scan::RabitCacheLayout {
        crate::index::vector::ivf::v2::rabit_scan::RabitCacheLayout::Planes
    }
    async fn search(
        &self,
        _context: Arc<crate::index::vector::ivf::v2::rabit_scan::RabitScanContext>,
    ) -> lance_core::Result<Option<RecordBatch>> {
        Ok(None)
    }
}

impl crate::index::vector::ivf::v2::rabit_scan::RabitScanFactory for PlaneCacheScan {
    fn create(
        &self,
        _file: &lance_index::vector::storage::IndexFileKey,
        _latency: lance_index::vector::storage::OriginLatencyClass,
    ) -> lance_core::Result<Arc<dyn crate::index::vector::ivf::v2::rabit_scan::RabitScan>> {
        Ok(Arc::new(Self))
    }
}

/// Vector data with an IVF_RQ index on `value`.
async fn write_rabit_indexed(dir: &str) {
    write(dir, LanceFileVersion::V2_2, Shape::Vector, 4, None).await;
    let mut dataset = (*open(dir, None).await).clone();
    let params = VectorIndexParams::with_ivf_rq_params(
        lance_linalg::distance::MetricType::L2,
        lance_index::vector::ivf::IvfBuildParams::new(4),
        lance_index::vector::bq::RQBuildParams::new(5),
    );
    dataset
        .create_index(&["value"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
}

/// Each way a RaBitQ search loads partitions waits for the budget.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_rabit_partition_loads_wait_for_the_budget(
    #[values(RabitPath::Direct, RabitPath::CodeOnly, RabitPath::Planes)] path: RabitPath,
) {
    let dir = TempStrDir::default();
    write_rabit_indexed(&dir).await;
    let session = || match path {
        RabitPath::Planes => Session::default().with_rabit_scan_factory(Arc::new(PlaneCacheScan)),
        _ => Session::default(),
    };
    let pooled = matches!(path, RabitPath::CodeOnly);
    let search = move |dataset: Arc<Dataset>| async move {
        vector_search_in(&dataset, pooled.then(|| Arc::new(IvfAdmissionPool::new()))).await
    };
    let expected = search(open_with(&dir, session()).await).await;
    let dataset = open_with(&dir, session().with_read_memory_limit(64 * 1024)).await;
    assert_waits_for_the_budget(&dataset, search, &expected).await;
}

async fn open_budgeted_ivf(dataset: &Dataset) -> (Arc<dyn VectorIndex>, IndexMetrics) {
    let metadata = dataset
        .load_index_by_name("value_idx")
        .await
        .unwrap()
        .unwrap();
    let index = dataset
        .open_vector_index("value", &metadata.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let metrics =
        IndexMetrics::new(&Default::default(), 0).with_read_budget(&dataset.session, &context());
    (index, metrics)
}

async fn load_ivf_partition(
    dataset: &Arc<Dataset>,
    rabit: bool,
    write_cache: bool,
) -> Box<dyn std::any::Any + Send> {
    let (index, metrics) = open_budgeted_ivf(dataset).await;
    let index = index.as_any();
    if rabit {
        let ivf = index
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        Box::new(ivf.load_partition(0, write_cache, &metrics).await.unwrap())
    } else {
        let ivf = index.downcast_ref::<IvfFlatIndex>().unwrap();
        Box::new(ivf.load_partition(0, write_cache, &metrics).await.unwrap())
    }
}

/// A plane in RAM at admission can be evicted before the load reads it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quantized_batch_charges_planes_evicted_after_admission() {
    let dir = TempStrDir::default();
    write_rabit_indexed(&dir).await;
    let session = Session::default()
        .with_index_resident_columns(ResidentColumnsSetting::On)
        .with_rabit_scan_factory(Arc::new(PlaneCacheScan))
        .with_read_memory_limit(64 * 1024 * 1024);
    let dataset = open_with(&dir, session).await;
    let (index, metrics) = open_budgeted_ivf(&dataset).await;
    let storage = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap()
        .storage();
    let metadata = dataset
        .load_index_by_name("value_idx")
        .await
        .unwrap()
        .unwrap();
    let store = dataset.storage_for_index(&metadata).await.unwrap();
    let path = dataset
        .indice_files_dir(&metadata)
        .unwrap()
        .join(metadata.uuid.to_string())
        .join(lance_index::INDEX_AUXILIARY_FILE_NAME);
    let cache = WeakLanceCache::from(
        &dataset
            .session
            .index_cache
            .with_key_prefix("ivf-file")
            .with_key_prefix(&store.store_prefix)
            .with_key_prefix(path.as_ref()),
    );
    storage.load_plane_entry(0, 0, &cache, None).await.unwrap();
    assert_eq!(storage.plane_tier(0, 0, &cache).await, CacheTier::Resident);
    assert_eq!(storage.plane_tier(0, 1, &cache).await, CacheTier::Absent);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let memory = SegmentSearchMemory::for_quantized_batch(search, &index, false);
    let admitted = memory.try_reserve(0).await.unwrap().unwrap();
    dataset.session.set_index_cache_capacity(0).unwrap();
    assert_eq!(storage.plane_tier(0, 0, &cache).await, CacheTier::Absent);

    let load = |reservation| {
        load_shared_quantized_partition(
            index.as_ref(),
            0,
            Arc::new(NoFilter),
            &metrics,
            None,
            reservation,
        )
    };
    let budget = dataset.session.read_budget().unwrap();
    let unpooled = load(None).await.unwrap();
    let loaded_bytes = budget.reserved_bytes();
    assert!(loaded_bytes > 0);
    drop(unpooled);
    let pooled = load(Some(admitted)).await.unwrap();
    assert_eq!(pool.reserved() as u64, loaded_bytes);
    assert_eq!(budget.reserved_bytes(), 0);
    drop(pooled);
    assert_eq!(pool.reserved(), 0);
    assert_released(&dataset);
}

#[rstest]
#[case::native(false, false)]
#[case::planes(true, false)]
#[case::rerank_bypasses_planes(true, true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quantized_batch_rabit_partition_reservations(
    #[values(ResidentColumnsSetting::On, ResidentColumnsSetting::Off)]
    resident: ResidentColumnsSetting,
    #[case] planes: bool,
    #[case] is_reranking: bool,
) {
    let dir = TempStrDir::default();
    write_rabit_indexed(&dir).await;
    let mut session = Session::default()
        .with_index_resident_columns(resident)
        .with_read_memory_limit(64 * 1024 * 1024);
    if planes {
        session = session.with_rabit_scan_factory(Arc::new(PlaneCacheScan));
    }
    let dataset = open_with(&dir, session).await;
    let (index, metrics) = open_budgeted_ivf(&dataset).await;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let memory = SegmentSearchMemory::for_quantized_batch(search, &index, is_reranking);
    let load = |reservation| {
        load_shared_quantized_partition(
            index.as_ref(),
            0,
            Arc::new(NoFilter),
            &metrics,
            is_reranking.then_some(4),
            Some(reservation),
        )
    };

    let cold = memory.try_reserve(0).await.unwrap().unwrap();
    let charge = pool.reserved();
    assert!(charge > 0);
    assert!(memory.try_reserve(0).await.unwrap().is_none());
    let loaded = load(cold).await.unwrap();
    assert_eq!(pool.reserved(), charge);
    drop(loaded);

    let first = memory.try_reserve(0).await.unwrap().unwrap();
    let second = memory.try_reserve(0).await.unwrap().unwrap();
    assert_eq!(pool.reserved(), 0);
    drop(second);

    // Scoring must reuse the pinned inputs even after the cache evicts them.
    dataset.session.set_index_cache_capacity(0).unwrap();
    let io = metrics.io_stats().unwrap();
    let bytes_read = io.snapshot().bytes_read;
    let reloaded = load(first).await.unwrap();
    assert_eq!(pool.reserved(), 0);
    assert_eq!(dataset.session.read_budget().unwrap().reserved_bytes(), 0);
    let query = Query {
        column: "value".into(),
        key: Arc::new(query_vector()),
        k: 4,
        lower_bound: None,
        upper_bound: (!is_reranking).then_some(f32::MAX),
        minimum_nprobes: 1,
        maximum_nprobes: Some(1),
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: None,
        use_index: true,
        query_parallelism: 0,
        dist_q_c: 0.0,
        approx_mode: ApproxMode::Accurate,
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    };
    let actual = reloaded.search(&query).await.unwrap();
    assert_eq!(actual.num_rows(), query.k);
    assert_eq!(io.snapshot().bytes_read, bytes_read);
    drop(reloaded);

    let fresh = load(memory.try_reserve(0).await.unwrap().unwrap())
        .await
        .unwrap();
    assert!(io.snapshot().bytes_read > bytes_read);
    assert_eq!(fresh.search(&query).await.unwrap(), actual);
    drop(fresh);
    assert_eq!(pool.reserved(), 0);
    assert_released(&dataset);
}

/// A cold plane load is charged for every column its cache entries hold.
#[rstest]
#[case::codes(ResidentColumnsSetting::On, EntryColumns::Codes)]
#[case::all(ResidentColumnsSetting::Off, EntryColumns::All)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_quantized_batch_charges_plane_entry_columns(
    #[case] resident: ResidentColumnsSetting,
    #[case] entry_columns: EntryColumns,
) {
    let dir = TempStrDir::default();
    write_rabit_indexed(&dir).await;
    let session = Session::default()
        .with_index_resident_columns(resident)
        .with_rabit_scan_factory(Arc::new(PlaneCacheScan));
    let dataset = open_with(&dir, session).await;
    let (index, _) = open_budgeted_ivf(&dataset).await;
    let storage = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap()
        .storage();
    assert_eq!(storage.entry_columns(), entry_columns);

    // Derive the projection from actual entries so the test can detect a
    // column omitted from the admission estimate.
    let estimate = |partition: usize, columns| async move {
        let rows = storage.partition_row_range(partition);
        assert!(!rows.is_empty());
        let mut bytes = 0;
        let mut held = 0;
        for plane in RABIT_PARTITION_PLANES {
            let entry = storage
                .read_plane_entry_with(partition, plane, columns, None)
                .await
                .unwrap();
            held += entry.get_array_memory_size();
            let schema = entry.schema();
            let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            let projection = lance_file::versions::reader_projection_from_column_names(
                storage.reader().metadata().version(),
                storage.file_schema(),
                &names,
            )
            .unwrap();
            let read = storage
                .reader()
                .estimate_read(&[rows.start as u64..rows.end as u64], Some(projection))
                .await
                .unwrap();
            bytes += read.total_bytes() as usize;
        }
        assert!(bytes >= held);
        bytes
    };
    let first_codes = estimate(0, EntryColumns::Codes).await;
    let codes = first_codes + estimate(1, EntryColumns::Codes).await;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(codes));
    let search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let memory = SegmentSearchMemory::for_quantized_batch(search, &index, false);

    let first = memory.try_reserve(0).await.unwrap().unwrap();
    let expected = match entry_columns {
        EntryColumns::Codes => first_codes,
        EntryColumns::All => estimate(0, entry_columns).await,
    };
    assert_eq!(pool.reserved(), expected);
    // A pool that fits both partitions' codes cannot also fit their other columns.
    let second = memory.try_reserve(1).await.unwrap();
    assert_eq!(second.is_some(), entry_columns == EntryColumns::Codes);
    drop((first, second));
    assert_eq!(pool.reserved(), 0);
}

/// A partition no cache keeps stays charged while the partition search that
/// loaded it holds it to score, and is released when that search drops it,
/// on finishing or on cancellation. One the cache keeps is charged to the
/// cache.
#[rstest]
#[case::kept(true, Some(256 * 1024 * 1024), false)]
#[case::refused(true, Some(0), true)]
#[case::not_written(false, Some(256 * 1024 * 1024), true)]
#[case::kept_below_ram(true, None, true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_uncached_partitions_stay_charged_while_held(
    #[case] write_cache: bool,
    #[case] index_cache_bytes: Option<usize>,
    #[case] held: bool,
    #[values(false, true)] rabit: bool,
) {
    let dir = TempStrDir::default();
    if rabit {
        write_rabit_indexed(&dir).await;
    } else {
        write_indexed(&dir).await;
    }
    // Without a size, the index cache keeps entries below RAM.
    let session = match index_cache_bytes {
        Some(bytes) => Session::new(
            bytes,
            64 * 1024 * 1024,
            Arc::new(lance_io::storage::StorageRegistry::default()),
        )
        .with_read_memory_limit(64 * 1024 * 1024),
        None => below_ram_session(),
    };
    let dataset = open_with(&dir, session).await;
    let search = PartitionReservation::unpooled();
    let partition = with_partition_memory(
        Some(search.clone()),
        load_ivf_partition(&dataset, rabit, write_cache),
    )
    .await;
    drop(partition);
    let budget = dataset.session.read_budget().unwrap();
    assert_eq!(budget.reserved_bytes() > 0, held);
    drop(search);
    assert_released(&dataset);
}

/// A partition already in RAM is read without waiting for the budget, also
/// when the search does not write the cache.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_resident_partition_does_not_wait_for_the_budget() {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let dataset = open(&dir, Some(64 * 1024)).await;
    load_ivf_partition(&dataset, false, true).await;
    let budget = dataset.session.read_budget().unwrap();
    let held = budget
        .reader(QueryId::unique())
        .admission()
        .reserve(budget.limit() + 1)
        .await;
    within(30, load_ivf_partition(&dataset, false, false)).await;
    drop(held);
    assert_released(&dataset);
}

/// A finite task pool and the session's read budget are separate limits,
/// one per query and one shared by all: a cold vector search charges both,
/// and a warm one, whose partitions the cache holds, charges neither.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_vector_search_charges_both_limits() {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let (cold, cold_pool) = vector_search_peaks(&dataset, true).await;
    let (warm, warm_pool) = vector_search_peaks(&dataset, true).await;
    assert!(cold.unwrap() > 0);
    assert!(cold_pool > 0, "an IVF_FLAT partition was admitted unsized");
    assert_eq!((warm, warm_pool), (Some(0), 0));

    let dataset = open(&dir, None).await;
    let (_, cold_pool) = vector_search_peaks(&dataset, true).await;
    let (_, warm_pool) = vector_search_peaks(&dataset, true).await;
    assert!(cold_pool > 0);
    assert_eq!(warm_pool, 0);
}

/// An in-memory cache that reports what it holds as kept below RAM, as a
/// persistent tier does.
#[derive(Debug)]
struct BelowRamCache(MokaCacheBackend);

#[async_trait::async_trait]
impl CacheBackend for BelowRamCache {
    async fn peek_tier(&self, key: &InternalCacheKey) -> CacheTier {
        match self.0.peek_tier(key).await {
            CacheTier::Resident => CacheTier::Local,
            tier => tier,
        }
    }
    async fn get(&self, key: &InternalCacheKey, codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.0.get(key, codec).await
    }
    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        codec: Option<CacheCodec>,
    ) {
        self.0.insert(key, entry, size_bytes, codec).await
    }
    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> lance_core::Result<(CacheEntry, bool)> {
        self.0.get_or_insert(key, loader, codec).await
    }
    async fn clear(&self) {
        self.0.clear().await
    }
    async fn num_entries(&self) -> usize {
        self.0.num_entries().await
    }
    async fn size_bytes(&self) -> usize {
        self.0.size_bytes().await
    }
}

/// A budgeted session whose index cache keeps every entry below RAM.
fn below_ram_session() -> Session {
    Session::with_index_cache_backend(
        Arc::new(BelowRamCache(MokaCacheBackend::with_capacity(
            256 * 1024 * 1024,
        ))),
        256 * 1024 * 1024,
        Arc::new(lance_io::storage::StorageRegistry::default()),
    )
    .with_read_memory_limit(64 * 1024 * 1024)
}

/// Index data kept below RAM is read back into memory, so a search that
/// reads it there reserves as a cold one does.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_index_search_reserves_reads_from_below_ram(
    #[values(IndexSearch::Vector, IndexSearch::BTree)] search: IndexSearch,
) {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let dataset = open_with(&dir, below_ram_session()).await;
    index_search(&dataset, search).await;
    let budget = dataset.session.read_budget().unwrap();
    budget.reset_peak();
    index_search(&dataset, search).await;
    assert!(budget.stats().peak_reserved_bytes > 0);
}

/// A BTree range filter whose pages are below RAM takes them from the cache
/// once they are reserved, without reading the index file again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_btree_pages_below_ram_are_not_read_again() {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let dataset = open_with(&dir, below_ram_session()).await;
    let range_filter = || async {
        let mut scanner = dataset.scan();
        scanner.filter("id >= 100 AND id < 7000").unwrap();
        scanner.with_row_id().project::<&str>(&[]).unwrap();
        scanner.try_into_batch().await.unwrap()
    };
    let expected = range_filter().await;
    let budget = dataset.session.read_budget().unwrap();
    budget.reset_peak();
    let storage = dataset.storage(None).await.unwrap();
    storage.io_stats_incremental();
    assert_eq!(range_filter().await, expected);
    let page_reads = storage
        .io_stats_incremental()
        .requests
        .iter()
        .filter(|request| request.path.filename() == Some("page_data.lance"))
        .count();
    assert_eq!(page_reads, 0);
    assert!(budget.stats().peak_reserved_bytes > 0);
}

/// As for index searches, text searches reserve index data read from below
/// RAM: MinHash band pages, taken from the cache rather than read again, and
/// full-text posting lists.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_text_search_reserves_reads_from_below_ram(
    #[values(TextSearch::MinHashUnmatched, TextSearch::Match)] search: TextSearch,
) {
    let dir = TempStrDir::default();
    write_text_indexed(&dir).await;
    let dataset = open_with(&dir, below_ram_session()).await;
    text_search(&dataset, search).await;
    let budget = dataset.session.read_budget().unwrap();
    budget.reset_peak();
    let storage = dataset.storage(None).await.unwrap();
    storage.io_stats_incremental();
    text_search(&dataset, search).await;
    assert!(budget.stats().peak_reserved_bytes > 0);
    let band_reads = storage
        .io_stats_incremental()
        .requests
        .iter()
        .filter(|request| request.path.filename() == Some("bands.lance"))
        .count();
    assert_eq!(band_reads, 0);
}

/// Under a read budget a search with planned reads does not preload its
/// partitions outside the budget: each loads under its own reservation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_search_with_planned_reads_reserves_each_partition() {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let session = Session::default()
        .with_ivf_request_planner(Some(crate::session::RequestPlannerConfig::default()))
        .with_read_memory_limit(64 * 1024 * 1024);
    let dataset = open_with(&dir, session).await;
    let (cold, _) = vector_search_peaks(&dataset, false).await;
    let (warm, _) = vector_search_peaks(&dataset, false).await;
    assert!(cold.unwrap() > 0);
    assert_eq!(warm, Some(0));
}

/// Concurrent index searches on a budget smaller than one partition all
/// finish with the same results, with and without planned partition reads:
/// each load takes the overdraft in turn.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_index_searches_under_a_tiny_budget_finish(
    #[values(false, true)] planned: bool,
) {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let unbudgeted = open(&dir, None).await;
    let vector = index_search(&unbudgeted, IndexSearch::Vector).await;
    let btree = index_search(&unbudgeted, IndexSearch::BTree).await;
    let mut session = Session::default().with_read_memory_limit(256 * 1024);
    if planned {
        session =
            session.with_ivf_request_planner(Some(crate::session::RequestPlannerConfig::default()));
    }
    let dataset = open_with(&dir, session).await;
    let searches = (0..8).map(|i| {
        let dataset = dataset.clone();
        let search = if i % 2 == 0 {
            IndexSearch::Vector
        } else {
            IndexSearch::BTree
        };
        tokio::spawn(async move { (search, index_search(&dataset, search).await) })
    });
    for result in within(120, futures::future::join_all(searches)).await {
        let (search, batch) = result.unwrap();
        let expected = match search {
            IndexSearch::Vector => &vector,
            _ => &btree,
        };
        assert_eq!(&batch, expected, "{search:?}");
    }
    assert_released(&dataset);
}

/// A range filter on a bitmap index reserves its row sets once, before the
/// cache loads the range, and concurrent range filters on a budget smaller
/// than the range all finish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_bitmap_range_loads_reserve_the_budget() {
    use lance_index::scalar::BuiltinIndexType;
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::Vector, 4, None).await;
    let mut dataset = (*open(&dir, None).await).clone();
    dataset
        .create_index(
            &["id"],
            IndexType::Bitmap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            true,
        )
        .await
        .unwrap();
    let range = |dataset: Arc<Dataset>| async move {
        let mut scanner = dataset.scan();
        scanner.filter("id >= 100 AND id < 200").unwrap();
        scanner.with_row_id().project::<&str>(&[]).unwrap();
        let batches: Vec<RecordBatch> = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        concat_batches(&batches[0].schema(), &batches).unwrap()
    };
    let expected = range(open(&dir, None).await).await;
    assert_eq!(expected.num_rows(), 100);

    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let budget = dataset.session.read_budget().unwrap();
    let mut peaks = Vec::new();
    for _ in 0..2 {
        budget.reset_peak();
        assert_eq!(range(dataset.clone()).await, expected);
        assert_released(&dataset);
        peaks.push(budget.stats().peak_reserved_bytes);
    }
    assert!(peaks[0] > peaks[1], "cold peak {peaks:?} not above warm");

    let dataset = open(&dir, Some(64 * 1024)).await;
    let ranges = (0..8).map(|_| tokio::spawn(range(dataset.clone())));
    for result in within(120, futures::future::join_all(ranges)).await {
        assert_eq!(result.unwrap(), expected);
    }
    assert_released(&dataset);
}

/// Runs `search` while another query holds the overdraft on a full budget:
/// its index load waits, and once that query releases, it returns `expected`.
async fn assert_waits_for_the_budget<F>(
    dataset: &Arc<Dataset>,
    search: impl FnOnce(Arc<Dataset>) -> F,
    expected: &RecordBatch,
) where
    F: std::future::Future<Output = RecordBatch> + Send + 'static,
{
    let budget = dataset.session.read_budget().unwrap();
    let limit = budget.limit();
    let held = budget
        .reader(QueryId::unique())
        .admission()
        .reserve(limit + 1)
        .await;
    held.resize(limit);
    let search = tokio::spawn(search(dataset.clone()));
    within(30, async {
        while budget.waiting_readers() == 0 {
            assert!(
                !search.is_finished(),
                "the search finished without waiting for the budget"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    drop(held);
    let actual = tokio::time::timeout(Duration::from_secs(60), search)
        .await
        .expect("the index load stayed blocked after the budget freed")
        .unwrap();
    assert_eq!(&actual, expected);
    assert_released(dataset);
}

/// A cold index load waits for room, for each kind of index search; a
/// prefiltered search's vector index is warmed first, so only its prefilter
/// loads.
#[rstest]
#[case::vector(IndexSearch::Vector)]
#[case::ordered(IndexSearch::OrderedBTree)]
#[case::all_ids(IndexSearch::BTreeAllIds)]
#[case::prefiltered(IndexSearch::PrefilteredVector)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_index_load_waits_for_the_budget(#[case] search: IndexSearch) {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let expected = index_search(&open(&dir, None).await, search).await;
    let dataset = if matches!(search, IndexSearch::BTreeAllIds) {
        let uncached = Session::new(
            0,
            64 * 1024 * 1024,
            Arc::new(lance_io::storage::StorageRegistry::default()),
        );
        open_with(&dir, uncached.with_read_memory_limit(64 * 1024)).await
    } else {
        open(&dir, Some(64 * 1024)).await
    };
    if matches!(search, IndexSearch::PrefilteredVector) {
        index_search(&dataset, IndexSearch::Vector).await;
    }
    assert_waits_for_the_budget(
        &dataset,
        move |dataset| async move { index_search(&dataset, search).await },
        &expected,
    )
    .await;
}

/// A vector search in a finite task pool still waits for the shared read
/// budget: the pool limits one query, the budget every query of the session.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_pooled_vector_search_waits_for_the_budget() {
    let dir = TempStrDir::default();
    write_indexed(&dir).await;
    let expected = vector_search_in(&open(&dir, None).await, None).await;
    let dataset = open(&dir, Some(64 * 1024)).await;
    assert_waits_for_the_budget(
        &dataset,
        |dataset| async move {
            vector_search_in(&dataset, Some(Arc::new(IvfAdmissionPool::new()))).await
        },
        &expected,
    )
    .await;
}

/// Text searches through the MinHash and full-text indexes of
/// [`write_text_indexed`].
#[derive(Clone, Copy, Debug)]
enum TextSearch {
    MinHash,
    /// A MinHash search for words the column does not have: it looks up band
    /// pages and finds no candidates whose signatures to read.
    MinHashUnmatched,
    /// Loads the terms' posting lists, not their positions.
    Match,
    /// Needs the terms' positions as well.
    Phrase,
}

/// A text dataset at `dir` with a MinHash and a positional full-text index
/// on its `text` column.
async fn write_text_indexed(dir: &str) {
    use lance_index::scalar::BuiltinIndexType;
    use lance_index::scalar::inverted::InvertedIndexParams;
    let text = (0..2000)
        .map(|i| format!("word{} word{} word{}", i % 50, (i + 1) % 50, i % 7))
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_from_iter(vec![(
        "text",
        Arc::new(StringArray::from(text)) as ArrayRef,
    )])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        dir,
        None,
    )
    .await
    .unwrap();
    let minhash = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8, "shingle_size": 1}));
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            Some("text_minhash".into()),
            &minhash,
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".into()),
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();
}

/// The row ids `search` finds for "word1 word2", without reading any column.
async fn text_search(dataset: &Arc<Dataset>, search: TextSearch) -> RecordBatch {
    use lance_index::scalar::FullTextSearchQuery;
    use lance_index::scalar::inverted::query::PhraseQuery;
    use lance_index::scalar::minhash_lsh::MinHashQuery;
    let mut scanner = dataset.scan();
    match search {
        TextSearch::MinHash | TextSearch::MinHashUnmatched => {
            let text = match search {
                TextSearch::MinHash => "word1 word2",
                _ => "absent terms",
            };
            scanner
                .minhash_search(MinHashQuery::new(text, "text"))
                .unwrap()
                .limit(Some(10), None)
                .unwrap();
        }
        TextSearch::Match => {
            scanner
                .full_text_search(FullTextSearchQuery::new("word1 word2".into()))
                .unwrap();
        }
        TextSearch::Phrase => {
            scanner
                .full_text_search(FullTextSearchQuery::new_query(
                    PhraseQuery::new("word1 word2".into()).into(),
                ))
                .unwrap();
        }
    }
    scanner.with_row_id().project::<&str>(&[]).unwrap();
    scanner.try_into_batch().await.unwrap()
}

/// Text searches wait for the budget to read their index data: a MinHash
/// search with its band pages cached reads only signatures, one for absent
/// words reads only band pages, and a phrase search with its postings
/// loaded reads only positions.
#[rstest]
#[case::minhash_signatures(TextSearch::MinHash, Some(TextSearch::MinHash))]
#[case::minhash_bands(TextSearch::MinHashUnmatched, None)]
#[case::phrase(TextSearch::Phrase, Some(TextSearch::Match))]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_text_index_loads_wait_for_the_budget(
    #[case] search: TextSearch,
    #[case] warm: Option<TextSearch>,
) {
    let dir = TempStrDir::default();
    write_text_indexed(&dir).await;
    let expected = text_search(&open(&dir, None).await, search).await;
    let dataset = open(&dir, Some(64 * 1024)).await;
    if let Some(warm) = warm {
        text_search(&dataset, warm).await;
    }
    assert_waits_for_the_budget(
        &dataset,
        move |dataset| async move { text_search(&dataset, search).await },
        &expected,
    )
    .await;
}

/// A read dropped after its first batch releases everything it reserved,
/// including what its spawned unit reads held, even while its plan is kept.
#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_cancelled_budgeted_reads_release(
    #[values(Shape::FixedBinary, Shape::LargeBinary)] shape: Shape,
) {
    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, shape, 4, None).await;
    let dataset = open(&dir, Some(4 * 1024 * 1024)).await;
    let mut scanner = dataset.scan();
    scanner.batch_size(16).project(&["id", "value"]).unwrap();
    let mut stream = scanner.try_into_stream().await.unwrap();
    stream.try_next().await.unwrap().unwrap();
    drop(stream);
    let config = LanceScanConfig {
        batch_size: 16,
        ..Default::default()
    };
    let mut stream = fragment_scan(&dataset, None, config)
        .execute(0, context())
        .unwrap();
    stream.next().await.unwrap().unwrap();
    drop(stream);
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(16);
    options.threading_mode = FilteredReadThreadingMode::OnePartitionMultipleThreads(4);
    let kept = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let mut stream = kept.execute(0, context()).unwrap();
    stream.try_next().await.unwrap().unwrap();
    drop(stream);
    assert_released_eventually(&dataset).await;
    drop(kept);
}

/// A read whose data reads fail releases everything it reserved.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_failed_budgeted_reads_release() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::FixedBinary, 4, None).await;
    // Opens succeed; data reads fail once the read is under way.
    let store = Arc::new(FailingProxyStore::new());
    for method in ["get_opts", "get_ranges"] {
        store.fail_after_n(method, "/data/", 8, "injected read failure");
    }
    let dataset = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_store_params(StorageParams {
            backend_wrappers: vec![store],
            ..Default::default()
        })
        .with_session(Arc::new(
            Session::default().with_read_memory_limit(4 * 1024 * 1024),
        ))
        .load()
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let mut scanner = dataset.scan();
    scanner.batch_size(16).project(&["id", "value"]).unwrap();
    assert!(
        scanner.try_into_batch().await.is_err(),
        "the injected failure must reach the reader"
    );
    let take = dataset
        .take(
            &(0..rows).step_by(7).collect::<Vec<_>>(),
            ProjectionRequest::from_columns(["value"], dataset.schema()),
        )
        .await;
    assert!(take.is_err());
    assert_released_eventually(&dataset).await;
}

/// A scan its consumer has paused does not stop another query whose reads
/// fit, nor a `Dataset::take` while the paused scan holds the overdraft, since
/// a take never waits.
#[rstest]
#[case::reads_that_fit(64 * 1024 * 1024, &READS)]
#[case::take_beside_the_overdraft(1, &[Read::Take])]
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_paused_scan_does_not_block_other_reads(#[case] limit: u64, #[case] reads: &[Read]) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::FixedBinary, 4, None).await;
    let unbudgeted = open(&dir, None).await;
    let dataset = open(&dir, Some(limit)).await;
    let mut scanner = dataset.scan();
    scanner.batch_size(16).project(&["id", "value"]).unwrap();
    let mut paused = scanner.try_into_stream().await.unwrap();
    let mut scanned = paused.try_next().await.unwrap().unwrap().num_rows();
    for &kind in reads {
        let actual = within(120, read(&dataset, kind, 1024, rows)).await;
        assert_eq!(
            actual,
            read(&unbudgeted, kind, 1024, rows).await,
            "{kind:?}"
        );
    }
    while let Some(batch) = paused.try_next().await.unwrap() {
        scanned += batch.num_rows();
    }
    assert_eq!(scanned as u64, rows);
    assert_released(&dataset);
}

/// Partitions admit their units independently: a partition holding a unit
/// it has not emitted never blocks another partition, even while another
/// query fills the budget.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_never_wait_for_each_other() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 8, None).await;
    let expected = read(&open(&dir, None).await, Read::Scan, 1024, rows).await;
    let limit = 16 * 1024;
    let dataset = open(&dir, Some(limit)).await;
    let other_query = dataset
        .session
        .read_budget()
        .unwrap()
        .reader(QueryId::unique())
        .charge(limit);
    // Units of many batches each.
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(256);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let context = context();
    let mut stalled = plan.execute(0, context.clone()).unwrap();
    let mut batches = vec![stalled.try_next().await.unwrap().unwrap()];
    let drained = within(
        30,
        plan.execute(1, context).unwrap().try_collect::<Vec<_>>(),
    )
    .await
    .unwrap();
    batches.extend(drained);
    batches.extend(stalled.try_collect::<Vec<_>>().await.unwrap());
    assert_eq!(by_id(batches).unwrap(), expected);
    drop(other_query);
    assert_released(&dataset);
}

/// Deleted rows, a column added in a second data file per fragment, stable row
/// ids and system columns, with one fragment read ahead at a time.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_reads_of_evolved_datasets() {
    let dir = TempStrDir::default();
    let (generator, rows) = Shape::FixedBinary.generator();
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", generator)
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(4),
            FragmentRowCount::from((rows / 4) as u32),
            Some(WriteParams {
                max_rows_per_file: (rows / 4) as usize,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset.delete("id % 5 = 0").await.unwrap();
    dataset
        .add_columns(
            crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                "extra".to_string(),
                "id * 2".to_string(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();
    let scan = |dataset: Arc<Dataset>| async move {
        let mut scanner = dataset.scan();
        scanner
            .project(&["id", "value", "extra"])
            .unwrap()
            .with_row_id()
            .with_row_address()
            .fragment_readahead(1)
            .filter("id % 3 = 0")
            .unwrap();
        by_id(vec![scanner.try_into_batch().await.unwrap()])
    };
    // A whole-fragment scan that keeps deleted rows, with a null row id.
    let deletions_null = |dataset: Arc<Dataset>| async move {
        let config = LanceScanConfig {
            with_row_id: true,
            with_make_deletions_null: true,
            ..Default::default()
        };
        by_id(collect(&fragment_scan(&dataset, None, config)).await)
    };
    let unbudgeted = open(&dir, None).await;
    let expected = (
        scan(unbudgeted.clone()).await,
        deletions_null(unbudgeted.clone()).await,
        read_all(&unbudgeted, 1024, rows).await,
    );
    for limit in [1, 4 * 1024 * 1024] {
        let dataset = open(&dir, Some(limit)).await;
        let actual = within(300, async {
            (
                scan(dataset.clone()).await,
                deletions_null(dataset.clone()).await,
                read_all(&dataset, 1024, rows).await,
            )
        })
        .await;
        assert_eq!(actual, expected, "limit {limit}");
        assert_released(&dataset);
    }
}

/// A fragment's estimate, which a budgeted read reserves, issues no reads and
/// covers what the read loads, for whole fragments and parts of them. Each
/// file version, column shape and page size is checked against a file's
/// estimate in `lance-file`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_fragment_estimate_covers_bytes_read() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Utf8, 1, None).await;
    let schema = open(&dir, None).await.schema().project(&["value"]).unwrap();
    let unit = rows / 16;
    let cases: Vec<(&str, Vec<Range<u64>>)> = vec![
        ("whole", vec![0..rows]),
        ("first unit", vec![0..unit]),
        ("middle unit", vec![rows / 2..rows / 2 + unit]),
        (
            "scattered",
            (0..rows - 2)
                .step_by((rows / 40).max(3) as usize)
                .map(|row| row..row + 2)
                .collect(),
        ),
    ];
    for (name, ranges) in cases {
        // A fresh session and reader per case, so no case finds metadata or
        // pages another loaded already cached.
        let dataset = open(&dir, None).await;
        let fragment = dataset.get_fragments().remove(0);
        let reader = fragment
            .open(&schema, FragReadConfig::default())
            .await
            .unwrap();
        let (estimate, io) =
            with_io_stats(&dataset, reader.estimate_read(ranges.clone().into())).await;
        let estimate = estimate.unwrap().bytes as f64;
        // Estimates come from metadata the reader already holds.
        assert_eq!(io.read_iops, 0, "{name}: estimating issued reads");
        let (_, io) = with_io_stats(&dataset, async {
            let _: Vec<RecordBatch> = reader
                .read_ranges(ranges.into(), 1024)
                .await
                .unwrap()
                .buffered(4)
                .try_collect()
                .await
                .unwrap();
        })
        .await;
        let read = io.read_bytes as f64;
        assert!(
            read <= 1.5 * estimate,
            "{name}: reads {read} bytes but estimates {estimate}"
        );
        // Stable formats are estimated closely enough not to hold back reads.
        assert!(
            estimate <= 1.5 * read + 4096.0,
            "{name}: estimates {estimate} bytes but reads {read}"
        );
    }
}

/// Writes 800 rows of `id` and 8 KiB blob v2 payloads, 200 rows per fragment.
async fn write_blob_v2_dataset(dir: &str) {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blobs", true),
    ]));
    let batches: Vec<RecordBatch> = (0..4)
        .map(|b| {
            let base = b * 200;
            let ids = Arc::new(Int32Array::from_iter_values(base as i32..base as i32 + 200));
            RecordBatch::try_new(schema.clone(), vec![ids, v2_blob_array(200, base)]).unwrap()
        })
        .collect();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        dir,
        Some(WriteParams {
            max_rows_per_file: 200,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// Blob payloads are loaded after their unit is admitted; a read memory budget
/// must still return every payload, whether units fit, wait or overdraw.
#[rstest]
#[case::every_unit_overdraws(1)]
#[case::units_wait(4 * 1024 * 1024)]
#[case::units_fit(64 * 1024 * 1024)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_read_budget_blob_v2_payloads(#[case] limit: u64) {
    let dir = TempStrDir::default();
    write_blob_v2_dataset(&dir).await;
    /// `(id, payload length, first payload byte)` of every returned row.
    async fn read_payloads(dataset: &Dataset, filter: Option<&str>) -> Vec<(i32, usize, u8)> {
        let mut scan = dataset.scan();
        scan.project(&["id", "blobs"])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .batch_size(32);
        if let Some(filter) = filter {
            scan.filter(filter).unwrap();
        }
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let blobs = batch["blobs"].as_binary::<i64>();
        let mut rows: Vec<_> = ids
            .values()
            .iter()
            .zip(blobs.iter())
            .map(|(id, blob)| (*id, blob.unwrap().len(), blob.unwrap()[0]))
            .collect();
        rows.sort_unstable();
        rows
    }

    let unbudgeted = open(&dir, None).await;
    let budgeted = open(&dir, Some(limit)).await;
    let budget = budgeted.session.read_budget().unwrap();
    for filter in [None, Some("id % 5 = 0")] {
        let expected = read_payloads(&unbudgeted, filter).await;
        assert!(expected.iter().all(|(_, len, _)| *len == 8 * 1024));
        budget.reset_peak();
        assert_eq!(read_payloads(&budgeted, filter).await, expected);
        // Payloads are reserved, not just their descriptors: a batch of 32.
        let peak = budget.stats().peak_reserved_bytes;
        assert!(peak >= 32 * 8 * 1024, "{filter:?}: peak {peak}");
        let concurrent =
            futures::future::join_all((0..8).map(|_| read_payloads(&budgeted, filter))).await;
        assert!(concurrent.iter().all(|rows| *rows == expected));
    }
    assert_released(&budgeted);
}

#[rstest]
#[case::indexed(true)]
#[case::flat(false)]
#[tokio::test]
async fn fullzip_row_index_is_charged_until_decoder_drop(#[case] indexed: bool) {
    let field = Field::new("text", DataType::Utf8, indexed).with_metadata(HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        ),
        (COMPRESSION_META_KEY.into(), "none".into()),
    ]));
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let strings = StringArray::from(vec![
        Some("a"),
        (!indexed).then_some("b"),
        Some("c"),
        Some("d"),
    ]);
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], schema),
        "memory://",
        Some(WriteParams {
            session: Some(Arc::new(Session::default().with_read_memory_limit(1))),
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let reader = dataset
        .get_fragment(0)
        .unwrap()
        .open(dataset.schema(), FragReadConfig::default())
        .await
        .unwrap();
    let budget = dataset.session.read_budget().unwrap();
    let scan = ScanBudget::new(budget.reader(QueryId::unique()), Default::default());
    // Cover even a coalesced read of the whole file so only decoder scratch
    // can grow the reservation. The first batch leaves half the page queued.
    let estimate = ReadEstimate {
        bytes: 1 << 20,
        decoded_bytes: 256,
        unknown_bytes: 0,
    };
    let unit = scan.admission().reserve(4, estimate).await;
    let mut batches = reader
        .with_io_stats(unit.clone())
        .read_ranges(Arc::from([0..4]), 2)
        .await
        .unwrap()
        .buffered(1);
    let first = batches.try_next().await.unwrap().unwrap();
    assert_eq!(
        first["text"].as_string::<i32>(),
        batch.slice(0, 2)["text"].as_string::<i32>()
    );
    let index_bytes = if indexed {
        5 * (3 * size_of::<usize>() + size_of::<u64>()) as u64
    } else {
        0
    };
    assert_eq!(
        budget.reserved_bytes(),
        estimate.total_bytes() + index_bytes
    );
    drop(batches);
    assert_eq!(budget.reserved_bytes(), estimate.total_bytes());
    drop(unit);
    assert_released_eventually(&dataset).await;
}

#[rstest]
#[case::no_read_budget(None)]
#[case::session_read_budget(Some(32 * 1024))]
#[tokio::test]
async fn test_take_respects_session_read_budget_for_fullzip_prefetch(#[case] limit: Option<u64>) {
    const PAGES: usize = 24;
    const PAGE_ROWS: usize = 128;
    const SELECTED_PAGE: usize = 9;
    let field = Field::new("text", DataType::Utf8, false).with_metadata(HashMap::from([
        (
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        ),
        (COMPRESSION_META_KEY.into(), "none".into()),
    ]));
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let strings = StringArray::from_iter_values(
        (0..PAGES * PAGE_ROWS).map(|row| format!("{row:04}-{}", "x".repeat(25 + row % 13))),
    );
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(strings)]).unwrap();
    let batches = (0..PAGES)
        .map(|page| Ok(batch.slice(page * PAGE_ROWS, PAGE_ROWS)))
        .collect::<Vec<_>>();
    let session = limit.map_or_else(Session::default, |limit| {
        Session::default().with_read_memory_limit(limit)
    });
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches, schema),
        "memory://",
        Some(WriteParams {
            session: Some(Arc::new(session)),
            data_storage_version: Some(LanceFileVersion::V2_3),
            file_writer_options: Some(FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
    .with_file_reader_options(Some(FileReaderOptions {
        decoder_config: DecoderConfig {
            cache_repetition_index: true,
            ..Default::default()
        },
        ..Default::default()
    }));
    assert_eq!(dataset.session.read_budget().is_some(), limit.is_some());
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1);
    let fragment = &fragments[0];
    let data_file = &fragment.metadata().files[0];
    let path = dataset.data_dir().join(data_file.path.as_str());
    let store = &dataset.table_state.storage;
    let scan_scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(store));
    let file = scan_scheduler
        .open_file(&path, &data_file.file_size_bytes)
        .await
        .unwrap();
    let metadata = FileReader::read_all_metadata(&file).await.unwrap();
    let pages = &metadata.column_infos[0].page_infos;
    assert_eq!(pages.len(), PAGES);
    let first_index = pages[0].buffer_offsets_and_sizes[1].0;
    let (last_index, last_index_size) = pages[PAGES - 1].buffer_offsets_and_sizes[1];
    let (index_start, index_size) = pages[SELECTED_PAGE].buffer_offsets_and_sizes[1];
    let index_range = if limit.is_some() {
        index_start..index_start + index_size
    } else {
        first_index..last_index + last_index_size
    };
    let row = SELECTED_PAGE * PAGE_ROWS + 1;
    let strings = batch["text"].as_string::<i32>();
    let payload_start = pages[SELECTED_PAGE].buffer_offsets_and_sizes[0].0
        + 4
        + strings.value(row - 1).len() as u64;
    let payload_range = payload_start..payload_start + 4 + strings.value(row).len() as u64;

    // Warm the fragment's metadata cache before counting the take's reads.
    fragment
        .open(dataset.schema(), FragReadConfig::default())
        .await
        .unwrap();
    store.io_stats_incremental();
    let projection = ProjectionRequest::from_columns(["text"], dataset.schema());
    let actual = dataset.take(&[row as u64], projection).await.unwrap();
    let expected = batch.slice(row, 1);
    assert_eq!(
        actual["text"].as_string::<i32>(),
        expected["text"].as_string::<i32>()
    );
    let reads = store
        .io_stats_incremental()
        .requests
        .into_iter()
        .filter(|request| request.path == path)
        .filter_map(|request| request.range)
        .collect::<Vec<_>>();
    assert_eq!(reads, [index_range, payload_range]);
    if let Some(budget) = dataset.session.read_budget() {
        assert!(budget.stats().peak_reserved_bytes > 0);
        assert_released(&dataset);
    }
}

/// A take's blob payloads wait for room before they are read, and a take
/// cancelled while it waits releases what it holds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_read_budget_take_blob_payloads_wait() {
    const LIMIT: u64 = 1024 * 1024;
    let dir = TempStrDir::default();
    write_blob_v2_dataset(&dir).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    // Row addresses in batches of 32, then their payloads through `TakeExec`.
    let take = |dataset: Arc<Dataset>| async move {
        let ids = fragment_scan(
            &dataset,
            Some(&["id"]),
            LanceScanConfig {
                batch_size: 32,
                with_row_address: true,
                ..Default::default()
            },
        );
        let blobs = dataset
            .empty_projection()
            .with_blob_handling(BlobHandling::AllBinary)
            .union_column("blobs", OnMissing::Error)
            .unwrap();
        TakeExec::try_new(dataset.clone(), Arc::new(ids), blobs)
            .unwrap()
            .unwrap()
            .execute(0, context())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
    };
    // Another query holds the overdraft and leaves room for the row addresses
    // and descriptors, but not for a batch's payloads (32 × 8 KiB).
    let budget = dataset.session.read_budget().unwrap();
    let other = budget
        .reader(QueryId::unique())
        .admission()
        .reserve(LIMIT + 1)
        .await;
    other.resize(LIMIT - 128 * 1024);
    let waiting = tokio::spawn(take(dataset.clone()));
    wait_for_waiters(budget, 1).await;
    assert!(!waiting.is_finished(), "payloads were read without room");
    waiting.abort();
    let _ = waiting.await;
    drop(other);
    assert_released_eventually(&dataset).await;

    let rows: usize = take(dataset.clone())
        .await
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    assert_eq!(rows, 800);
    assert_released(&dataset);
}

/// Wide-column late-materialized filtered scan (`OSS-3482` / `ENT-4493` shape):
/// adaptive row-stream batching avoids 3-row micro-batch fragmentation while
/// preserving exact row-by-row output order and bounded peak reservations.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_row_stream_wide_column_adaptive_batching_and_order() {
    const FRAGS: usize = 4;
    const ROWS_PER_FRAG: usize = 256;
    const PAYLOAD_BYTES: usize = 16 * 1024;
    const LIMIT: u64 = 64 * 1024 * 1024;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("bucket", DataType::Int64, false),
        Field::new("payload_0", DataType::Binary, false),
        Field::new("payload_1", DataType::Binary, false),
        Field::new("payload_2", DataType::Binary, false),
        Field::new("payload_3", DataType::Binary, false),
    ]));
    for f in 0..FRAGS {
        let start = (f * ROWS_PER_FRAG) as i64;
        let ids: Vec<i64> = (start..start + ROWS_PER_FRAG as i64).collect();
        let buckets: Vec<i64> = ids.iter().map(|id| id % 10).collect();
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(Int64Array::from(buckets)),
        ];
        for c in 0..4u8 {
            let vals: Vec<Vec<u8>> = ids
                .iter()
                .map(|id| vec![(*id as u8).wrapping_add(c); PAYLOAD_BYTES])
                .collect();
            let refs: Vec<&[u8]> = vals.iter().map(Vec::as_slice).collect();
            cols.push(Arc::new(BinaryArray::from(refs)));
        }
        let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let params = WriteParams {
            mode: if f == 0 {
                crate::dataset::WriteMode::Overwrite
            } else {
                crate::dataset::WriteMode::Append
            },
            max_rows_per_file: ROWS_PER_FRAG,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        Dataset::write(reader, &dir, Some(params)).await.unwrap();
    }

    let unbudgeted = open(&dir, None).await;
    let budgeted = open(&dir, Some(LIMIT)).await;

    let collect_ids = |batches: &[RecordBatch]| -> Vec<i64> {
        batches
            .iter()
            .flat_map(|b| {
                b["id"]
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    };

    let mut ref_scan = unbudgeted.scan();
    ref_scan.filter("bucket < 8").unwrap().batch_size(512);
    let ref_batches: Vec<RecordBatch> = ref_scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let mut cand_scan = budgeted.scan();
    cand_scan.filter("bucket < 8").unwrap().batch_size(512);
    let cand_batches: Vec<RecordBatch> = cand_scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let ref_ids = collect_ids(&ref_batches);
    let cand_ids = collect_ids(&cand_batches);
    assert_eq!(
        cand_ids, ref_ids,
        "ordered RowStreamRead changed row order or membership"
    );
    assert_eq!(cand_ids.len(), 820);
    // Previously fragmented into ~274 micro-batches of 3 rows; adaptive sizing
    // should emit far fewer batches (~30-60).
    assert!(
        cand_batches.len() < 100,
        "expected adaptive batching to avoid 3-row micro-batches, got {} batches",
        cand_batches.len()
    );
    let peak = budgeted
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(peak <= LIMIT, "peak {peak} exceeded limit {LIMIT}");
    assert_released(&budgeted);
}

/// R1: Concurrent scans of highly compressible wide text stay bounded on both
/// `FilteredReadExec` and `LanceScanExec` with the conservative probe cap.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_compressible_wide_probe_cap_filtered_and_lance_scan() {
    const LIMIT: u64 = 16 * 1024 * 1024;
    const ROWS_PER_FRAG: usize = 512;
    const FRAGS: usize = 2;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    for f in 0..FRAGS {
        let start = (f * ROWS_PER_FRAG) as i32;
        let ids: Vec<i32> = (start..start + ROWS_PER_FRAG as i32).collect();
        // ~64 KiB repetitive text per row (highly compressible on disk).
        let vals: Vec<String> = ids
            .iter()
            .map(|id| format!("{id:08}").repeat(8192))
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(arrow_array::StringArray::from(vals)),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let params = WriteParams {
            mode: if f == 0 {
                crate::dataset::WriteMode::Overwrite
            } else {
                crate::dataset::WriteMode::Append
            },
            max_rows_per_file: ROWS_PER_FRAG,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        Dataset::write(reader, &dir, Some(params)).await.unwrap();
    }

    let budgeted = open(&dir, Some(LIMIT)).await;
    let budget = budgeted.session.read_budget().unwrap();

    // Concurrent FilteredReadExec scans.
    budget.reset_peak();
    let futs = (0..4).map(|_| {
        let ds = budgeted.clone();
        async move {
            let plan = FilteredReadExec::try_new(
                ds.clone(),
                FilteredReadOptions::basic_full_read(&ds).with_batch_size(256),
                None,
            )
            .unwrap();
            collect(&plan).await
        }
    });
    let results = within(300, futures::future::join_all(futs)).await;
    for batches in results {
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, FRAGS * ROWS_PER_FRAG);
    }
    assert_released(&budgeted);

    // Concurrent LanceScanExec scans.
    budget.reset_peak();
    let futs = (0..4).map(|_| {
        let ds = budgeted.clone();
        async move {
            let plan = fragment_scan(
                &ds,
                None,
                LanceScanConfig {
                    batch_size: 256,
                    ..Default::default()
                },
            );
            collect(&plan).await
        }
    });
    let results = within(300, futures::future::join_all(futs)).await;
    for batches in results {
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, FRAGS * ROWS_PER_FRAG);
    }
    assert_released(&budgeted);
}

/// R2: Same-fragment dense-front + sparse-tail MiniBlock batch and stable row
/// IDs iteratively split oversized slices before admission and preserve exact
/// output order.
#[rstest]
#[case::physical_ids(false)]
#[case::stable_row_ids(true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_dense_to_sparse_miniblock_iterative_split(
    #[case] enable_stable_row_ids: bool,
) {
    const ROWS: usize = 2048;
    const LIMIT: u64 = 16 * 1024 * 1024; // unit_bytes = 1 MiB
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let ids: Vec<i32> = (0..ROWS as i32).collect();
    let texts: Vec<String> = ids
        .iter()
        .map(|i| format!("row_{i:06}_").repeat(32))
        .collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(arrow_array::StringArray::from(texts)),
        ],
    )
    .unwrap();
    let params = WriteParams {
        max_rows_per_file: ROWS,
        enable_stable_row_ids,
        data_storage_version: Some(LanceFileVersion::V2_1),
        file_writer_options: Some(FileWriterOptions {
            max_page_bytes: Some(32 * 1024),
            data_cache_bytes: Some(32 * 1024),
            ..Default::default()
        }),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dir,
        Some(params),
    )
    .await
    .unwrap();

    let dataset = open(&dir, Some(LIMIT)).await;
    // Dense front (0..32) + sparse tail spread across the entire fragment.
    let mut keys: Vec<u64> = (0..32).collect();
    keys.extend((64..ROWS as u64).step_by(64));
    let expected_ids: Vec<i32> = keys.iter().map(|&k| k as i32).collect();

    let batches = read_row_ids(&dataset, keys).await;
    let got_ids: Vec<i32> = batches
        .iter()
        .flat_map(|b| b["id"].as_primitive::<Int32Type>().values().iter().copied())
        .collect();
    assert_eq!(got_ids, expected_ids);
    assert_released(&dataset);
}

/// R2 + Gate-2 Item 2: Repeated 512 KiB Binary key on a payload-only projection
/// (no extra columns in `new_fields_schema`) isolates Binary offset accounting:
/// `8 × 512 KiB = 4 MiB` exact, so `(8 + 1) × 4 B = 36 B` offsets force every
/// gather batch to `<= 7` wide rows and every gather entry to `<= 4 MiB` on
/// both ordered and unordered `RowStreamRead` paths.
#[rstest]
#[case::ordered(false)]
#[case::unordered(true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_repeated_wide_key_chunked_gather_bounds(#[case] unordered: bool) {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB
    const UNIT_BYTES: u64 = 4 * 1024 * 1024;
    const WIDE_BYTES: usize = 512 * 1024;
    const REPEATS: usize = 64;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "payload",
        DataType::Binary,
        false,
    )]));
    // Rows 0..64 are narrow (16 B); row 64 is highly compressible 512 KiB Binary.
    let mut vals: Vec<Vec<u8>> = (0..64).map(|i| vec![i as u8; 16]).collect();
    vals.push(vec![0xAB; WIDE_BYTES]);
    let refs: Vec<&[u8]> = vals.iter().map(Vec::as_slice).collect();
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(BinaryArray::from(refs))]).unwrap();
    let params = WriteParams {
        max_rows_per_file: 65,
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dir,
        Some(params),
    )
    .await
    .unwrap();

    let dataset = open(&dir, Some(LIMIT)).await;
    // Batch 0: narrow keys only (teaches tiny decoded_per_row).
    let b0 = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from((0..16u64).collect::<Vec<_>>())) as ArrayRef,
    )])
    .unwrap();
    // Batch 1: 63 narrow 1× keys + 1 wide 512 KiB key repeated 64× (32 MiB output!).
    let mut b1_keys: Vec<u64> = (1..64u64).collect();
    b1_keys.extend(std::iter::repeat_n(64u64, REPEATS));
    let b1 =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(b1_keys)) as ArrayRef)])
            .unwrap();

    let input_schema = b1.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![b0, b1]], input_schema, None).unwrap();
    let gather_probe = Arc::new(GatherProbe::default());
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(512)
        .with_gather_probe(gather_probe.clone());
    options.unordered_row_stream = unordered;
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let batches = within(300, collect(&plan)).await;

    let calls = gather_probe.snapshot();
    assert!(
        calls.len() >= 9,
        "expected >= 9 chunked gather calls for 64×512 KiB Binary (max 7 wide rows/gather), got {}",
        calls.len()
    );
    for rec in &calls {
        assert!(
            rec.estimated_alloc_bytes <= UNIT_BYTES,
            "gather estimated allocation {} exceeded unit_bytes {UNIT_BYTES} (rows={})",
            rec.estimated_alloc_bytes,
            rec.rows
        );
        assert!(
            rec.actual_bytes <= UNIT_BYTES,
            "gather actual output {} exceeded unit_bytes {UNIT_BYTES} (rows={})",
            rec.actual_bytes,
            rec.rows
        );
    }

    // Verify exact row count, max 7 wide rows per batch, and payload contents.
    let mut wide_count = 0usize;
    let mut narrow_count = 0usize;
    let mut total_rows = 0usize;
    for batch in &batches {
        total_rows += batch.num_rows();
        let payloads = batch["payload"].as_binary::<i32>();
        let mut batch_wide = 0usize;
        for i in 0..batch.num_rows() {
            let v = payloads.value(i);
            if v.len() == WIDE_BYTES {
                assert!(v.iter().all(|&b| b == 0xAB));
                wide_count += 1;
                batch_wide += 1;
            } else {
                assert_eq!(v.len(), 16);
                narrow_count += 1;
            }
        }
        assert!(
            batch_wide <= 7,
            "Binary offset boundary violated: {batch_wide} wide 512 KiB rows in one gather batch"
        );
    }
    assert_eq!(wide_count, REPEATS);
    assert_eq!(narrow_count, 16 + 63);
    assert_eq!(total_rows, 16 + 63 + REPEATS);
    let peak = dataset
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(
        peak < (REPEATS * WIDE_BYTES) as u64 / 2,
        "peak {peak} was not bounded by chunked gather"
    );
    assert_released(&dataset);
}

fn total_array_buffer_capacity(data: &arrow::array::ArrayData) -> usize {
    let own: usize = data.buffers().iter().map(|b| b.capacity()).sum();
    let null: usize = data.nulls().map_or(0, |n| n.buffer().capacity());
    let children: usize = data
        .child_data()
        .iter()
        .map(total_array_buffer_capacity)
        .sum();
    own + null + children
}

/// R2 + Gate-2 Item 1: Skewed `List<UInt8>` (1 empty list + 1 × 2 MiB list)
/// taking empty 64× + wide 1× accounts for Arrow `take_list`'s `MutableArrayData`
/// preallocation (`child_len / source_rows * chunk_rows`) so actual child buffer
/// capacity stays `<= unit_bytes` (not 65 MiB).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_skewed_list_take_capacity_bounded() {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB
    const UNIT_BYTES: usize = 4 * 1024 * 1024;
    const WIDE_LIST_LEN: usize = 2 * 1024 * 1024;

    let dir = TempStrDir::default();
    let item_field = Arc::new(Field::new("item", DataType::UInt8, false));
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("bytes_list", DataType::List(item_field.clone()), false),
    ]));
    let values = Arc::new(UInt8Array::from(vec![7u8; WIDE_LIST_LEN])) as ArrayRef;
    let offsets = OffsetBuffer::new(vec![0i32, 0i32, WIDE_LIST_LEN as i32].into());
    let list_array = ListArray::new(item_field, offsets, values, None);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1])), Arc::new(list_array)],
    )
    .unwrap();
    let params = WriteParams {
        max_rows_per_file: 2,
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &dir,
        Some(params),
    )
    .await
    .unwrap();

    let dataset = open(&dir, Some(LIMIT)).await;
    let mut keys = vec![0u64; 64];
    keys.push(1u64);
    let input_batch =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(keys)) as ArrayRef)])
            .unwrap();
    let input_schema = input_batch.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let batches = within(300, collect(&plan)).await;

    let mut empty_count = 0usize;
    let mut wide_count = 0usize;
    for batch in &batches {
        let list = batch["bytes_list"].as_list::<i32>();
        let child_data = list.values().to_data();
        let child_cap = child_data.buffers()[0].capacity();
        assert!(
            child_cap <= UNIT_BYTES,
            "Arrow take_list over-allocated child buffer capacity {child_cap} > {UNIT_BYTES} (rows={})",
            batch.num_rows()
        );
        for i in 0..batch.num_rows() {
            let len = list.value_length(i) as usize;
            if len == 0 {
                empty_count += 1;
            } else {
                assert_eq!(len, WIDE_LIST_LEN);
                wide_count += 1;
            }
        }
    }
    assert_eq!(empty_count, 64);
    assert_eq!(wide_count, 1);
    assert_released(&dataset);
}

/// R2 + Gate-2 Finding 1:
/// 1. `List<UInt8>` with 384 KiB + 512 KiB source rows taking `[0, 1×7]` must
///    account for Arrow `MutableBuffer::reserve` capacity doubling (3.5 MiB ->
///    7 MiB if all 8 rows enter one chunk) so actual child buffer capacity stays
///    `<= unit_bytes` (4 MiB).
/// 2. `Map<Utf8, Binary>` with skewed empty + 512 KiB entry repeated 16× takes
///    via Arrow's `take_list` on `map.entries()` and must keep actual Map +
///    entries buffer capacity `<= unit_bytes` (4 MiB).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_list_growth_doubling_and_map_take_capacity_bounded() {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB
    const UNIT_BYTES: usize = 4 * 1024 * 1024;

    // --- Case 1: List<UInt8> growth doubling (384 KiB + 512 KiB × 7) ---
    {
        const SMALL_LEN: usize = 384 * 1024;
        const LARGE_LEN: usize = 512 * 1024;

        let dir = TempStrDir::default();
        let item_field = Arc::new(Field::new("item", DataType::UInt8, false));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "bytes_list",
            DataType::List(item_field.clone()),
            false,
        )]));
        let mut raw = vec![0x11u8; SMALL_LEN];
        raw.extend(std::iter::repeat_n(0x22u8, LARGE_LEN));
        let values = Arc::new(UInt8Array::from(raw)) as ArrayRef;
        let offsets =
            OffsetBuffer::new(vec![0i32, SMALL_LEN as i32, (SMALL_LEN + LARGE_LEN) as i32].into());
        let list_array = ListArray::new(item_field, offsets, values, None);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(params),
        )
        .await
        .unwrap();

        let dataset = open(&dir, Some(LIMIT)).await;
        let keys = vec![0u64, 1, 1, 1, 1, 1, 1, 1];
        let input_batch =
            RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(keys)) as ArrayRef)])
                .unwrap();
        let input_schema = input_batch.schema();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(300, collect(&plan)).await;

        assert!(
            batches.len() >= 2,
            "expected List doubling estimator to split 384 KiB + 7×512 KiB into >= 2 chunks"
        );
        let mut lens = Vec::new();
        for batch in &batches {
            let list = batch["bytes_list"].as_list::<i32>();
            let child_cap = list.values().to_data().buffers()[0].capacity();
            let total_cap = total_array_buffer_capacity(&list.to_data());
            assert!(
                child_cap <= UNIT_BYTES && total_cap <= UNIT_BYTES,
                "List child/total buffer capacity ({child_cap} / {total_cap}) exceeded {UNIT_BYTES} (rows={})",
                batch.num_rows()
            );
            for i in 0..batch.num_rows() {
                let slice = list.value(i);
                let u8s = slice.as_primitive::<arrow_array::types::UInt8Type>();
                lens.push(u8s.len());
                let expected_byte = if u8s.len() == SMALL_LEN { 0x11 } else { 0x22 };
                assert!(u8s.values().iter().all(|&b| b == expected_byte));
            }
        }
        assert_eq!(
            lens,
            vec![
                SMALL_LEN, LARGE_LEN, LARGE_LEN, LARGE_LEN, LARGE_LEN, LARGE_LEN, LARGE_LEN,
                LARGE_LEN,
            ]
        );
        assert_released(&dataset);
    }

    // --- Case 2: Map<Utf8, Binary> skewed repeated large entry ---
    {
        const MAP_VAL_BYTES: usize = 512 * 1024;
        const REPEATS: usize = 16;

        let dir = TempStrDir::default();
        let key_field = Arc::new(Field::new("key", DataType::Utf8, false));
        let val_field = Arc::new(Field::new("value", DataType::Binary, false));
        let entries_fields = Fields::from(vec![key_field.clone(), val_field.clone()]);
        let entries_field = Arc::new(Field::new(
            "entries",
            DataType::Struct(entries_fields.clone()),
            false,
        ));
        let map_type = DataType::Map(entries_field.clone(), false);
        let schema = Arc::new(ArrowSchema::new(vec![Field::new("m", map_type, false)]));

        let keys_arr = Arc::new(StringArray::from(vec!["big"])) as ArrayRef;
        let big_payload = vec![0x5Au8; MAP_VAL_BYTES];
        let vals_arr = Arc::new(BinaryArray::from(vec![big_payload.as_slice()])) as ArrayRef;
        let entries_struct = StructArray::new(entries_fields, vec![keys_arr, vals_arr], None);
        // Row 0: empty map; Row 1: 1 entry ("big" -> 512 KiB Binary).
        let map_offsets = OffsetBuffer::new(vec![0i32, 0i32, 1i32].into());
        let map_array = MapArray::new(entries_field, map_offsets, entries_struct, None, false);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(map_array)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(params),
        )
        .await
        .unwrap();

        let dataset = open(&dir, Some(LIMIT)).await;
        let mut keys = vec![0u64];
        keys.extend(std::iter::repeat_n(1u64, REPEATS));
        let input_batch =
            RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(keys)) as ArrayRef)])
                .unwrap();
        let input_schema = input_batch.schema();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(300, collect(&plan)).await;

        assert!(
            batches.len() >= 4,
            "expected Map chunked gather to split 16×512 KiB entries into >= 4 chunks, got {}",
            batches.len()
        );
        let mut empty_maps = 0usize;
        let mut big_maps = 0usize;
        for batch in &batches {
            let map = batch["m"].as_map();
            let total_cap = total_array_buffer_capacity(&map.to_data());
            assert!(
                total_cap <= UNIT_BYTES,
                "Map take buffer capacity {total_cap} exceeded {UNIT_BYTES} (rows={})",
                batch.num_rows()
            );
            for i in 0..batch.num_rows() {
                let entry = map.value(i);
                if entry.len() == 0 {
                    empty_maps += 1;
                } else {
                    assert_eq!(entry.len(), 1);
                    let ks = entry.column(0).as_string::<i32>();
                    let vs = entry.column(1).as_binary::<i32>();
                    assert_eq!(ks.value(0), "big");
                    assert_eq!(vs.value(0).len(), MAP_VAL_BYTES);
                    assert!(vs.value(0).iter().all(|&b| b == 0x5A));
                    big_maps += 1;
                }
            }
        }
        assert_eq!(empty_maps, 1);
        assert_eq!(big_maps, REPEATS);
        assert_released(&dataset);
    }
}

/// Gate-2 Round 2 regression:
/// 1. Nested `List<List<FixedSizeList<Float32, 768>>>` (1 row with 64 inner
///    lists and 1 total vector, repeated 32×): Arrow `MutableArrayData::new`
///    propagates initial capacity `64 × chunk_rows` down into the
///    `FixedSizeList` builder (`64 × 32 × 768 × 4 B = 6 MiB` if unchunked).
///    Actual total Arrow buffer capacity per chunk must stay `<= unit_bytes` (4 MiB).
/// 2. `List<Binary>` (1 row with 4,096 valid empty binaries, repeated 224×):
///    Arrow `new_buffers` preallocates `1 B/slot` in the Binary values buffer
///    alongside `4 B/slot` offsets (`> 4.375 MiB` if unchunked). Actual total
///    Arrow buffer capacity per chunk must stay `<= unit_bytes` (4 MiB).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_nested_list_and_list_of_empty_binary_capacity_bounded() {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB
    const UNIT_BYTES: usize = 4 * 1024 * 1024;

    // --- Case 1: List<List<FixedSizeList<Float32, 768>>> ---
    {
        const INNER_LISTS: usize = 64;
        const DIM: i32 = 768;
        const REPEATS: usize = 32;

        let dir = TempStrDir::default();
        let f32_field = Arc::new(Field::new("item", DataType::Float32, false));
        let fsl_field = Arc::new(Field::new(
            "item",
            DataType::FixedSizeList(f32_field.clone(), DIM),
            false,
        ));
        let inner_list_field =
            Arc::new(Field::new("item", DataType::List(fsl_field.clone()), false));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "nested",
            DataType::List(inner_list_field.clone()),
            false,
        )]));

        let f32_vals = Arc::new(Float32Array::from(vec![1.5f32; DIM as usize])) as ArrayRef;
        let fsl = Arc::new(FixedSizeListArray::new(f32_field, DIM, f32_vals, None)) as ArrayRef;
        // 63 empty inner lists + 1 inner list holding the single 768-d vector.
        let mut inner_offsets = vec![0i32; INNER_LISTS];
        inner_offsets.push(1i32);
        let inner_list = Arc::new(ListArray::new(
            fsl_field,
            OffsetBuffer::new(inner_offsets.into()),
            fsl,
            None,
        )) as ArrayRef;
        let outer_list = ListArray::new(
            inner_list_field,
            OffsetBuffer::new(vec![0i32, INNER_LISTS as i32].into()),
            inner_list,
            None,
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(outer_list)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(params),
        )
        .await
        .unwrap();

        let dataset = open(&dir, Some(LIMIT)).await;
        let input_batch = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(vec![0u64; REPEATS])) as ArrayRef,
        )])
        .unwrap();
        let input_schema = input_batch.schema();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(300, collect(&plan)).await;

        assert!(
            batches.len() >= 2,
            "expected nested List<List<FixedSizeList<Float32, 768>>> to split 32 repeats into >= 2 chunks"
        );
        let mut total_rows = 0usize;
        for batch in &batches {
            let col = batch["nested"].as_list::<i32>();
            let total_cap = total_array_buffer_capacity(&col.to_data());
            assert!(
                total_cap <= UNIT_BYTES,
                "nested list take buffer capacity {total_cap} exceeded {UNIT_BYTES} (rows={})",
                batch.num_rows()
            );
            for i in 0..batch.num_rows() {
                let inner = col.value(i);
                let inner_list = inner.as_list::<i32>();
                assert_eq!(inner_list.len(), INNER_LISTS);
                assert_eq!(inner_list.value_length(0), 0);
                assert_eq!(inner_list.value_length(INNER_LISTS - 1), 1);
                total_rows += 1;
            }
        }
        assert_eq!(total_rows, REPEATS);
        assert_released(&dataset);
    }

    // --- Case 2: List<Binary> with 4,096 valid empty binary entries × 224 ---
    {
        const ELEMS: usize = 4096;
        const REPEATS: usize = 224;

        let dir = TempStrDir::default();
        let bin_field = Arc::new(Field::new("item", DataType::Binary, false));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "bins",
            DataType::List(bin_field.clone()),
            false,
        )]));
        let empty_bins = Arc::new(BinaryArray::from(vec![b"".as_slice(); ELEMS])) as ArrayRef;
        let list_array = ListArray::new(
            bin_field,
            OffsetBuffer::new(vec![0i32, ELEMS as i32].into()),
            empty_bins,
            None,
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(params),
        )
        .await
        .unwrap();

        let dataset = open(&dir, Some(LIMIT)).await;
        let input_batch = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(vec![0u64; REPEATS])) as ArrayRef,
        )])
        .unwrap();
        let input_schema = input_batch.schema();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(300, collect(&plan)).await;

        assert!(
            batches.len() >= 2,
            "expected List<Binary> (4096 empty × 224) to split into >= 2 chunks"
        );
        let mut total_rows = 0usize;
        for batch in &batches {
            let col = batch["bins"].as_list::<i32>();
            let total_cap = total_array_buffer_capacity(&col.to_data());
            assert!(
                total_cap <= UNIT_BYTES,
                "List<Binary> take buffer capacity {total_cap} exceeded {UNIT_BYTES} (rows={})",
                batch.num_rows()
            );
            for i in 0..batch.num_rows() {
                assert_eq!(col.value_length(i) as usize, ELEMS);
                total_rows += 1;
            }
        }
        assert_eq!(total_rows, REPEATS);
        assert_released(&dataset);
    }

    // --- Case 3: List<Binary> with 4,095 valid empty binaries × 193 (offset +4B reserve doubling) ---
    {
        const ELEMS: usize = 4095;
        const REPEATS: usize = 193;

        let dir = TempStrDir::default();
        let bin_field = Arc::new(Field::new("item", DataType::Binary, false));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "bins",
            DataType::List(bin_field.clone()),
            false,
        )]));
        let empty_bins = Arc::new(BinaryArray::from(vec![b"".as_slice(); ELEMS])) as ArrayRef;
        let list_array = ListArray::new(
            bin_field,
            OffsetBuffer::new(vec![0i32, ELEMS as i32].into()),
            empty_bins,
            None,
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 1,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(params),
        )
        .await
        .unwrap();

        let dataset = open(&dir, Some(LIMIT)).await;
        let input_batch = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(vec![0u64; REPEATS])) as ArrayRef,
        )])
        .unwrap();
        let input_schema = input_batch.schema();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(300, collect(&plan)).await;

        assert!(
            batches.len() >= 2,
            "expected List<Binary> (4095 empty × 193) to split before offset +4B reserve doubling"
        );
        let mut total_rows = 0usize;
        for batch in &batches {
            let col = batch["bins"].as_list::<i32>();
            let total_cap = total_array_buffer_capacity(&col.to_data());
            assert!(
                total_cap <= UNIT_BYTES,
                "List<Binary> 4095×193 take buffer capacity {total_cap} exceeded {UNIT_BYTES} (rows={})",
                batch.num_rows()
            );
            for i in 0..batch.num_rows() {
                assert_eq!(col.value_length(i) as usize, ELEMS);
                total_rows += 1;
            }
        }
        assert_eq!(total_rows, REPEATS);
        assert_released(&dataset);
    }

    // --- Case 4: List<Boolean> with nullable children (65,535 & 65,536 alternating 120× each) ---
    {
        const LEN0: usize = 65_535;
        const LEN1: usize = 65_536;
        const PAIRS: usize = 120;

        let dir = TempStrDir::default();
        let bool_field = Arc::new(Field::new("item", DataType::Boolean, true));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "bools",
            DataType::List(bool_field.clone()),
            false,
        )]));
        let mut bool_vals = Vec::with_capacity(LEN0 + LEN1);
        bool_vals.push(None);
        bool_vals.extend(std::iter::repeat_n(Some(true), LEN0 - 1));
        bool_vals.push(None);
        bool_vals.extend(std::iter::repeat_n(Some(false), LEN1 - 1));
        let child = Arc::new(BooleanArray::from(bool_vals)) as ArrayRef;
        let list_array = ListArray::new(
            bool_field,
            OffsetBuffer::new(vec![0i32, LEN0 as i32, (LEN0 + LEN1) as i32].into()),
            child,
            None,
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(list_array)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(params),
        )
        .await
        .unwrap();

        let dataset = open(&dir, Some(LIMIT)).await;
        let mut keys = Vec::with_capacity(PAIRS * 2);
        for _ in 0..PAIRS {
            keys.push(0u64);
            keys.push(1u64);
        }
        let input_batch =
            RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(keys)) as ArrayRef)])
                .unwrap();
        let input_schema = input_batch.schema();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
        let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(300, collect(&plan)).await;

        assert!(
            batches.len() >= 2,
            "expected List<Boolean> (65535/65536 × 120) to split before unrounded validity bitmap doubling"
        );
        let mut total_rows = 0usize;
        let mut len0_count = 0usize;
        let mut len1_count = 0usize;
        for batch in &batches {
            let col = batch["bools"].as_list::<i32>();
            let total_cap = total_array_buffer_capacity(&col.to_data());
            assert!(
                total_cap <= UNIT_BYTES,
                "List<Boolean> validity take buffer capacity {total_cap} exceeded {UNIT_BYTES} (rows={})",
                batch.num_rows()
            );
            for i in 0..batch.num_rows() {
                let slice = col.value(i);
                assert_eq!(slice.null_count(), 1);
                if slice.len() == LEN0 {
                    len0_count += 1;
                } else {
                    assert_eq!(slice.len(), LEN1);
                    len1_count += 1;
                }
                total_rows += 1;
            }
        }
        assert_eq!(len0_count, PAIRS);
        assert_eq!(len1_count, PAIRS);
        assert_eq!(total_rows, PAIRS * 2);
        assert_released(&dataset);
    }
}

/// R2 + Gate-2 Item 3: Pausing consumer polling after Chunk 0 does NOT start
/// Chunk 1's gather, retains the unique decoded `read_data` reservation while
/// paused, and resumes Chunk 1 of the exact same gather once polled again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_chunked_gather_lazy_poll_boundary() {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB
    const WIDE_BYTES: usize = 1024 * 1024;
    const REPEATS: usize = 20;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Binary, false),
    ]));
    // Rows 0..16 are narrow (16 B); row 16 is highly compressible 1 MiB Binary
    // so after narrow batch 0, batch 1 exercises Layer 2's lazy chunked gather.
    let ids: Vec<i32> = (0..17).collect();
    let mut vals: Vec<Vec<u8>> = (0..16).map(|i| vec![i as u8; 16]).collect();
    vals.push(vec![0xCD; WIDE_BYTES]);
    let refs: Vec<&[u8]> = vals.iter().map(Vec::as_slice).collect();
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(BinaryArray::from(refs)),
        ],
    )
    .unwrap();
    let params = WriteParams {
        max_rows_per_file: 17,
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(data)], schema),
        &dir,
        Some(params),
    )
    .await
    .unwrap();

    let dataset = open(&dir, Some(LIMIT)).await;
    let budget = dataset.session.read_budget().unwrap();

    let b0 = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from((0..16u64).collect::<Vec<_>>())) as ArrayRef,
    )])
    .unwrap();
    let b1 = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from(vec![16u64; REPEATS])) as ArrayRef,
    )])
    .unwrap();
    let input_schema = b1.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![b0, b1]], input_schema, None).unwrap();
    let gather_probe = Arc::new(GatherProbe::default());
    let options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(512)
        .with_gather_probe(gather_probe.clone());
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let mut stream = plan.execute(0, context()).unwrap();

    // Drain narrow Batch 0 and yield Chunk 0 of Batch 1 (then drop Chunk 0).
    let mut total_rows = 0usize;
    while gather_probe.snapshot().is_empty() {
        let batch = within(30, stream.try_next()).await.unwrap().unwrap();
        total_rows += batch.num_rows();
    }
    let after_chunk0 = gather_probe.snapshot();
    assert_eq!(after_chunk0.len(), 1);
    assert_eq!(after_chunk0[0].chunk_index, 0);

    // Pause polling: Chunk 1 must NOT be gathered until polled again, while
    // unique `read_data` (>= 1 MiB) remains actively reserved for Chunk 1.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        gather_probe.snapshot().len(),
        1,
        "chunk 1 started gathering while consumer paused polling"
    );
    let held_while_paused = budget.reserved_bytes();
    assert!(
        held_while_paused >= WIDE_BYTES as u64 && held_while_paused <= 2 * WIDE_BYTES as u64,
        "paused reservation {held_while_paused} must reflect retained unique read_data (>= {WIDE_BYTES}) without chunk 1"
    );

    // Poll Chunk 1 and verify it belongs to the exact same gather_id with chunk_index == 1.
    let chunk1 = within(30, stream.try_next()).await.unwrap().unwrap();
    total_rows += chunk1.num_rows();
    drop(chunk1);
    let after_chunk1 = gather_probe.snapshot();
    assert_eq!(after_chunk1.len(), 2);
    assert_eq!(
        after_chunk1[1].gather_id, after_chunk0[0].gather_id,
        "chunk 1 must come from the same prepared batch gather"
    );
    assert_eq!(after_chunk1[1].chunk_index, 1);

    while let Some(batch) = within(30, stream.try_next()).await.unwrap() {
        total_rows += batch.num_rows();
    }
    assert_eq!(total_rows, 16 + REPEATS);
    assert_released(&dataset);
}

/// Gate-2 Finding 2: When Fragment 0 is tiny (so `initial_fragment_estimate`
/// does not cut the probe) and all selected keys hit a later highly-compressed
/// Fragment 1 whose raw estimate lies between `unit_bytes / 16` and
/// `unit_bytes`, the first unmeasured batch must still be cut to
/// `<= PROBE_UNIT_ROWS` (128) rather than decoding all 512 rows (~64 MiB) at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_probe_cap_on_later_compressed_fragment() {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB
    const WIDE_BYTES: usize = 128 * 1024; // 512 rows = 64 MiB decoded
    const FRAG1_ROWS: usize = 512;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Binary, false),
    ]));

    // Fragment 0: 8 tiny 16 B rows (initial_fragment_estimate is tiny -> does not cut).
    let frag0_ids: Vec<i32> = (0..8).collect();
    let frag0_vals: Vec<Vec<u8>> = (0..8).map(|i| vec![i as u8; 16]).collect();
    let frag0_refs: Vec<&[u8]> = frag0_vals.iter().map(Vec::as_slice).collect();
    let frag0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(frag0_ids)),
            Arc::new(BinaryArray::from(frag0_refs)),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(frag0)], schema.clone()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 512,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Fragment 1: 512 rows × 128 KiB with 2 KiB pseudo-random prefix + 126 KiB
    // zeros so compressed size is ~1 MiB (between unit_bytes/16 = 256 KiB and
    // unit_bytes = 4 MiB), while 512 decoded rows = 64 MiB.
    let mut rng = rand::rngs::StdRng::seed_from_u64(4493);
    let frag1_ids: Vec<i32> = (1000..(1000 + FRAG1_ROWS as i32)).collect();
    let frag1_vals: Vec<Vec<u8>> = (0..FRAG1_ROWS)
        .map(|_| {
            let mut buf = vec![0u8; WIDE_BYTES];
            rng.fill_bytes(&mut buf[..2048]);
            buf
        })
        .collect();
    let frag1_refs: Vec<&[u8]> = frag1_vals.iter().map(Vec::as_slice).collect();
    let frag1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(frag1_ids)),
            Arc::new(BinaryArray::from(frag1_refs)),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(frag1)], schema),
        &dir,
        Some(WriteParams {
            mode: crate::dataset::WriteMode::Append,
            max_rows_per_file: 512,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = open(&dir, Some(LIMIT)).await;
    assert_eq!(dataset.get_fragments().len(), 2);
    let frag1_id = dataset.get_fragments()[1].id() as u64;
    let keys: Vec<u64> = (0..FRAG1_ROWS as u64)
        .map(|off| (frag1_id << 32) | off)
        .collect();
    let input_batch =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(keys)) as ArrayRef)])
            .unwrap();
    let input_schema = input_batch.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let batches = within(300, collect(&plan)).await;

    assert!(
        !batches.is_empty() && batches[0].num_rows() <= 128,
        "first unmeasured probe on later compressed fragment decoded {} rows (> PROBE_UNIT_ROWS 128)",
        batches.first().map_or(0, RecordBatch::num_rows)
    );
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, FRAG1_ROWS);
    let peak = dataset
        .session
        .read_budget()
        .unwrap()
        .stats()
        .peak_reserved_bytes;
    assert!(
        peak < 32 * 1024 * 1024,
        "peak {peak} indicates unmeasured 512-row (64 MiB) burst was not capped to PROBE_UNIT_ROWS"
    );
    assert_released(&dataset);
}

/// R3: On `unordered_row_stream`, 4 consecutive oversized 1-row batches with a
/// slow consumer admit at most 1 oversized overdraft in flight at a time (no 4×
/// simultaneous overdraft spike) and all 4 eventually complete.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_unordered_oversized_batches_single_overdraft() {
    const PAYLOAD: usize = 2 * 1024 * 1024; // 2 MiB raw + 2 MiB decoded = 4 MiB > 1 MiB limit
    const LIMIT: u64 = 1024 * 1024;
    let dir = TempStrDir::default();
    write_payloads(&dir, 4, PAYLOAD).await;
    let dataset = open(&dir, Some(LIMIT)).await;
    let budget = dataset.session.read_budget().unwrap();

    let inputs: Vec<RecordBatch> = (0..4u64)
        .map(|row| {
            RecordBatch::try_from_iter([(
                ROW_ID,
                Arc::new(UInt64Array::from(vec![row])) as ArrayRef,
            )])
            .unwrap()
        })
        .collect();
    let input =
        MemorySourceConfig::try_new_exec(std::slice::from_ref(&inputs), inputs[0].schema(), None)
            .unwrap();
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(1);
    options.unordered_row_stream = true;
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let mut stream = plan.execute(0, context()).unwrap();

    let mut total_rows = 0usize;
    while let Some(batch) = within(30, stream.try_next()).await.unwrap() {
        total_rows += batch.num_rows();
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(total_rows, 4);
    let peak = budget.stats().peak_reserved_bytes;
    // 1 oversized batch ≈ 2×PAYLOAD (raw+decoded). 4 simultaneous overdrafts
    // would exceed 6×PAYLOAD.
    assert!(
        peak < 4 * PAYLOAD as u64,
        "unordered oversized batches overdrew concurrently: peak={peak}"
    );
    assert_released(&dataset);
}

/// R3: Parent StartGate probe ownership closes cleanly across unordered unique
/// keys, unordered repeated keys, all-stale Batch 0, cancellation mid-probe,
/// and injected storage errors.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_probe_lifecycle_stale_cancel_and_error() {
    const PAYLOAD: usize = 64 * 1024;
    const LIMIT: u64 = 16 * 1024 * 1024;
    let dir = TempStrDir::default();
    write_payloads(&dir, 16, PAYLOAD).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    // 1. All-stale Batch 0 followed by valid Batch 1 on both ordered and unordered.
    for unordered in [false, true] {
        let stale = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(vec![999_999u64, 999_998u64])) as ArrayRef,
        )])
        .unwrap();
        let valid = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(vec![0u64, 1u64, 2u64, 3u64])) as ArrayRef,
        )])
        .unwrap();
        let input =
            MemorySourceConfig::try_new_exec(&[vec![stale, valid.clone()]], valid.schema(), None)
                .unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(4);
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let batches = within(30, collect(&plan)).await;
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 4, "unordered={unordered}");
        assert_released(&dataset);
    }

    // 2. Cancellation after receiving first batch leaves zero reservations/waiters.
    let valid = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from((0..16u64).collect::<Vec<_>>())) as ArrayRef,
    )])
    .unwrap();
    let input =
        MemorySourceConfig::try_new_exec(&[vec![valid.clone()]], valid.schema(), None).unwrap();
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(2);
    options.unordered_row_stream = true;
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let mut stream = plan.execute(0, context()).unwrap();
    let _ = within(30, stream.try_next()).await.unwrap();
    drop(stream);
    assert_released_eventually(&dataset).await;

    // 3. Injected storage I/O error on Batch 0 propagates cleanly with zero leaks.
    let failing = Arc::new(FailingProxyStore::new());
    let session = Arc::new(Session::default().with_read_memory_limit(LIMIT));
    let failing_ds = Arc::new(
        DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
            .with_session(session)
            .with_store_params(StorageParams {
                backend_wrappers: vec![failing.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    // Open fragment metadata first so Batch 0's data read fails after admission.
    let _ = failing_ds.get_fragments()[0]
        .open(failing_ds.schema(), FragReadConfig::default())
        .await
        .unwrap();
    for method in ["get_opts", "get_ranges"] {
        failing.fail_after_n(method, "/data/", 0, "injected read failure");
    }
    let input =
        MemorySourceConfig::try_new_exec(&[vec![valid.clone()]], valid.schema(), None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&failing_ds).with_batch_size(4);
    let plan = FilteredReadExec::try_new(failing_ds.clone(), options, Some(input)).unwrap();
    let err = within(
        30,
        plan.execute(0, context()).unwrap().try_collect::<Vec<_>>(),
    )
    .await;
    assert!(err.is_err(), "expected injected storage error to propagate");
    assert_released_eventually(&failing_ds).await;
}

/// Derives a child `TaskContext` from `parent` by cloning its `SessionConfig`
/// and overriding `batch_size`, mirroring operators such as Sophon's
/// `ExecutionBatchSize`.
fn derive_task_context_with_batch_size(parent: &Arc<TaskContext>, rows: usize) -> Arc<TaskContext> {
    let config = parent.session_config().clone().with_batch_size(rows);
    Arc::new(TaskContext::new(
        parent.task_id(),
        parent.session_id(),
        config,
        parent.scalar_functions().clone(),
        parent.higher_order_functions().clone(),
        parent.aggregate_functions().clone(),
        parent.window_functions().clone(),
        parent.runtime_env(),
    ))
}

/// Derives a child `TaskContext` from a separate base `SessionConfig` template
/// while forwarding any `QueryId` extension (or propagating `QueryId::of(parent)`
/// when `parent` is unstamped), mirroring template-based routed context builders.
fn derive_task_context_from_template(
    parent: &Arc<TaskContext>,
    propagate_unstamped: bool,
) -> Arc<TaskContext> {
    let mut config = datafusion::prelude::SessionConfig::new().with_batch_size(32);
    if let Some(query_id) = parent.session_config().get_extension::<QueryId>() {
        config.set_extension(query_id);
    } else if propagate_unstamped {
        config.set_extension(Arc::new(QueryId::of(parent)));
    }
    Arc::new(TaskContext::new(
        parent.task_id(),
        parent.session_id(),
        config,
        parent.scalar_functions().clone(),
        parent.higher_order_functions().clone(),
        parent.aggregate_functions().clone(),
        parent.window_functions().clone(),
        parent.runtime_env(),
    ))
}

#[test]
fn test_query_id_for_context_inheritance_and_fallback() {
    use crate::io::exec::utils::query_id_for_context;
    use datafusion::prelude::SessionConfig;

    // 1. Stamped root: cloned SessionConfig, nested derivation, and template forwarding all inherit.
    let explicit = QueryId::unique();
    let root = Arc::new(
        TaskContext::default()
            .with_session_config(SessionConfig::new().with_extension(Arc::new(explicit.clone()))),
    );
    let derived = derive_task_context_with_batch_size(&root, 17);
    let nested = derive_task_context_with_batch_size(&derived, 9);
    let templated = derive_task_context_from_template(&nested, false);
    assert_eq!(query_id_for_context(&root), explicit);
    assert_eq!(query_id_for_context(&derived), explicit);
    assert_eq!(query_id_for_context(&nested), explicit);
    assert_eq!(query_id_for_context(&templated), explicit);

    // 2. Legacy unset fallback: unstamped context resolves to QueryId::of(&ctx).
    let unstamped_root = Arc::new(TaskContext::default());
    assert_eq!(
        query_id_for_context(&unstamped_root),
        QueryId::of(&unstamped_root)
    );
    // Deriving without propagating QueryId preserves distinct fallback identity.
    let unstamped_derived = derive_task_context_with_batch_size(&unstamped_root, 17);
    assert_eq!(
        query_id_for_context(&unstamped_derived),
        QueryId::of(&unstamped_derived)
    );
    assert_ne!(
        query_id_for_context(&unstamped_derived),
        query_id_for_context(&unstamped_root)
    );
    // Deriving with unstamped-root propagation matches root and survives nested derivation.
    let propagated = derive_task_context_from_template(&unstamped_root, true);
    let propagated_nested = derive_task_context_with_batch_size(&propagated, 7);
    assert_eq!(
        query_id_for_context(&propagated),
        QueryId::of(&unstamped_root)
    );
    assert_eq!(
        query_id_for_context(&propagated_nested),
        QueryId::of(&unstamped_root)
    );

    // 3. Independent roots (stamped, default, and cached SessionContext) never share identity.
    let other_stamped = Arc::new(
        TaskContext::default()
            .with_session_config(SessionConfig::new().with_extension(Arc::new(QueryId::unique()))),
    );
    assert_ne!(
        query_id_for_context(&root),
        query_id_for_context(&other_stamped)
    );
    assert_ne!(
        query_id_for_context(&unstamped_root),
        query_id_for_context(&Arc::new(TaskContext::default()))
    );
    let exec_opts = lance_datafusion::exec::LanceExecutionOptions::default();
    let cached_session = lance_datafusion::exec::get_session_context(&exec_opts);
    let cached_a = lance_datafusion::exec::get_task_context(&cached_session, &exec_opts).unwrap();
    let cached_b = lance_datafusion::exec::get_task_context(&cached_session, &exec_opts).unwrap();
    assert_ne!(
        query_id_for_context(&cached_a),
        query_id_for_context(&cached_b)
    );
}

/// Every budgeted DataFusion reader surface (`FilteredReadExec` scan,
/// `FilteredReadExec` row stream, `LanceScanExec`, `TakeExec`, and index reads
/// via `IndexMetrics::with_read_budget` / `OrderedIndexScanExec`) shares the
/// root query's forced overdraft when executed under a derived `TaskContext`.
#[rstest]
#[case::stamped_cloned(true, false)]
#[case::stamped_nested_and_templated(true, true)]
#[case::unstamped_root_propagated(false, true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_derived_task_context_shares_overdraft_across_all_budgeted_readers(
    #[case] stamped_root: bool,
    #[case] use_template_forward: bool,
) {
    use datafusion::prelude::SessionConfig;

    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    // Create a BTree scalar index on `id` so index-backed budgeted paths
    // (`IndexMetrics::with_read_budget` and `OrderedIndexScanExec`) are covered.
    let mut unbudgeted = (*open(&dir, None).await).clone();
    unbudgeted
        .create_index(
            &["id"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let unbudgeted = Arc::new(unbudgeted);

    // Limit = 1 forces every unit through the budget's single overdraft.
    let dataset = open_with(&dir, Session::default().with_read_memory_limit(1)).await;
    let budget = dataset.session.read_budget().unwrap().clone();

    let (root_ctx, root_query_id) = if stamped_root {
        let qid = QueryId::unique();
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_extension(Arc::new(qid.clone()))),
        );
        (ctx, qid)
    } else {
        let ctx = Arc::new(TaskContext::default());
        let qid = QueryId::of(&ctx);
        (ctx, qid)
    };

    let derived_ctx = if use_template_forward {
        let mid = derive_task_context_from_template(&root_ctx, !stamped_root);
        derive_task_context_with_batch_size(&mid, 64)
    } else {
        derive_task_context_with_batch_size(&root_ctx, 64)
    };
    assert!(!Arc::ptr_eq(&root_ctx, &derived_ctx));

    // Hold the budget's sole overdraft under the root query identity so any
    // reader resolving a different QueryId would deadlock waiting for overdraft.
    let upstream_overdraft = budget
        .reader(root_query_id.clone())
        .admission()
        .reserve(1024)
        .await;

    // 1. FilteredReadExec::execute (plain scan)
    let expected_full = read(&unbudgeted, Read::Scan, 1024, rows).await;
    let filtered_plan = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::basic_full_read(&dataset).with_batch_size(256),
        None,
    )
    .unwrap();
    let filtered_batches: Vec<RecordBatch> = within(
        30,
        filtered_plan
            .execute(0, derived_ctx.clone())
            .unwrap()
            .try_collect(),
    )
    .await
    .unwrap();
    assert_eq!(by_id(filtered_batches).unwrap(), expected_full);

    // 2. FilteredReadExec::execute_row_stream
    let keys = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from(vec![0u64, 1, 2, 3])) as ArrayRef,
    )])
    .unwrap();
    let keys_schema = keys.schema();
    let row_stream_input =
        MemorySourceConfig::try_new_exec(&[vec![keys]], keys_schema, None).unwrap();
    let row_stream_plan = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::basic_full_read(&dataset).with_batch_size(4),
        Some(row_stream_input),
    )
    .unwrap();
    let row_stream_batches: Vec<RecordBatch> = within(
        30,
        row_stream_plan
            .execute(0, derived_ctx.clone())
            .unwrap()
            .try_collect(),
    )
    .await
    .unwrap();
    let row_stream_rows: usize = row_stream_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(row_stream_rows, 4);

    // 3. LanceScanExec::execute
    let scan_plan = fragment_scan(
        &dataset,
        Some(&["id", "value"]),
        LanceScanConfig {
            batch_size: 256,
            ..Default::default()
        },
    );
    let scan_batches: Vec<RecordBatch> = within(
        30,
        scan_plan
            .execute(0, derived_ctx.clone())
            .unwrap()
            .try_collect(),
    )
    .await
    .unwrap();
    assert_eq!(by_id(scan_batches).unwrap(), expected_full);

    // 4. TakeExec::execute (upstream scan + downstream take both under derived context)
    let take_plan = take_exec(&dataset, &dataset, 256);
    let take_batches: Vec<RecordBatch> = within(
        30,
        take_plan
            .execute(0, derived_ctx.clone())
            .unwrap()
            .try_collect(),
    )
    .await
    .unwrap();
    let take_projected: Vec<RecordBatch> = take_batches
        .into_iter()
        .map(|batch| {
            let schema = batch.schema();
            batch
                .project(&[
                    schema.index_of("id").unwrap(),
                    schema.index_of("value").unwrap(),
                ])
                .unwrap()
        })
        .collect();
    assert_eq!(by_id(take_projected).unwrap(), expected_full);

    // 5. IndexMetrics::with_read_budget + OrderedIndexScanExec (BTree ordered scan)
    let mut ordered_scanner = dataset.scan();
    ordered_scanner
        .project(&["id"])
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first(
            "id".to_string(),
        )]))
        .unwrap()
        .limit(Some(64), None)
        .unwrap();
    let ordered_plan = ordered_scanner.create_plan().await.unwrap();
    let ordered_batches: Vec<RecordBatch> = within(
        30,
        datafusion::physical_plan::collect(ordered_plan, derived_ctx.clone()),
    )
    .await
    .unwrap();
    let ordered_rows: usize = ordered_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(ordered_rows, 64);

    // Filtered BTree scalar-index query (IndexMetrics::with_read_budget)
    let mut filter_scanner = dataset.scan();
    filter_scanner
        .project(&["id"])
        .unwrap()
        .filter("id >= 10 AND id < 20")
        .unwrap();
    let filter_plan = filter_scanner.create_plan().await.unwrap();
    let filter_batches: Vec<RecordBatch> = within(
        30,
        datafusion::physical_plan::collect(filter_plan, derived_ctx.clone()),
    )
    .await
    .unwrap();
    let filter_rows: usize = filter_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(filter_rows, 10);

    drop(upstream_overdraft);
    assert_released(&dataset);
}

/// `ReadMemoryBudget::wait_for_overdraft` wakes on the root query identity when
/// a reader running under a derived `TaskContext` acquires the overdraft, and
/// observes release once that stream is dropped.
#[rstest]
#[case::stamped_root(true)]
#[case::unstamped_root_propagated(false)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_derived_task_context_overdraft_observed_by_wait_for_overdraft(
    #[case] stamped_root: bool,
) {
    use datafusion::prelude::SessionConfig;

    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::VarBinary, 2, None).await;
    let dataset = open(&dir, Some(1)).await;
    let budget = dataset.session.read_budget().unwrap().clone();

    let (root_ctx, observed_query_id) = if stamped_root {
        let qid = QueryId::unique();
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_extension(Arc::new(qid.clone()))),
        );
        (ctx, qid)
    } else {
        let ctx = Arc::new(TaskContext::default());
        let qid = QueryId::of(&ctx);
        (ctx, qid)
    };
    let derived_ctx = if stamped_root {
        derive_task_context_with_batch_size(&root_ctx, 16)
    } else {
        derive_task_context_from_template(&root_ctx, true)
    };

    let wait_budget = budget.clone();
    let wait_qid = observed_query_id.clone();
    let overdraft_task =
        tokio::spawn(async move { wait_budget.wait_for_overdraft(&wait_qid).await });

    let plan = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::basic_full_read(&dataset).with_batch_size(16),
        None,
    )
    .unwrap();
    let mut stream = plan.execute(0, derived_ctx).unwrap();
    let first_batch = within(30, stream.try_next()).await.unwrap();
    assert!(first_batch.is_some());

    let hold = within(30, overdraft_task).await.unwrap();
    drop(stream);
    within(30, hold.released()).await;
    assert!(!hold.is_held());
    assert_released_eventually(&dataset).await;
}

/// Independent and concurrent root contexts (stamped with distinct `QueryId`s,
/// unstamped `TaskContext::default()`, or created via `get_task_context` on a
/// cached `SessionContext`) never share an overdraft.
#[rstest]
#[case::distinct_stamped_roots(true)]
#[case::cached_session_unstamped_roots(false)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_independent_roots_do_not_share_query_id_overdraft(#[case] stamped: bool) {
    use datafusion::prelude::SessionConfig;

    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let dataset = open(&dir, Some(1)).await;
    let budget = dataset.session.read_budget().unwrap().clone();

    let (root_a, root_b, qid_a) = if stamped {
        let qid_a = QueryId::unique();
        let qid_b = QueryId::unique();
        let a = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_extension(Arc::new(qid_a.clone()))),
        );
        let b = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_extension(Arc::new(qid_b))),
        );
        (a, b, qid_a)
    } else {
        let opts = lance_datafusion::exec::LanceExecutionOptions::default();
        let session = lance_datafusion::exec::get_session_context(&opts);
        let a = lance_datafusion::exec::get_task_context(&session, &opts).unwrap();
        let b = lance_datafusion::exec::get_task_context(&session, &opts).unwrap();
        let qid_a = QueryId::of(&a);
        (a, b, qid_a)
    };
    let derived_b = if stamped {
        derive_task_context_with_batch_size(&root_b, 32)
    } else {
        root_b.clone()
    };

    // Query A holds the sole overdraft.
    let held_by_a = budget.reader(qid_a).admission().reserve(1024).await;
    let plan_b = FilteredReadExec::try_new(
        dataset.clone(),
        FilteredReadOptions::basic_full_read(&dataset).with_batch_size(64),
        None,
    )
    .unwrap();
    let task_b = tokio::spawn(async move {
        plan_b
            .execute(0, derived_b)
            .unwrap()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap()
    });

    wait_for_waiters(&budget, 1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !task_b.is_finished(),
        "independent root B bypassed root A's overdraft"
    );

    drop(held_by_a);
    drop(root_a);
    let batches = within(30, task_b).await.unwrap();
    assert!(!batches.is_empty());
    assert_released(&dataset);
}

/// Waits under a bounded timeout for both budget counters (`reserved_bytes`,
/// `waiting_readers`) and both `Weak<TaskContext>` strong counts to drop to 0,
/// accounting for asynchronous Tokio task abort cleanup after cancellation or
/// storage failure.
async fn assert_contexts_and_budget_released_eventually(
    dataset: &Dataset,
    root_weak: &std::sync::Weak<TaskContext>,
    derived_weak: &std::sync::Weak<TaskContext>,
    phase: &str,
) {
    let budget = dataset.session.read_budget().unwrap();
    for _ in 0..1000 {
        if budget.reserved_bytes() == 0
            && budget.waiting_readers() == 0
            && derived_weak.strong_count() == 0
            && root_weak.strong_count() == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        budget.reserved_bytes(),
        0,
        "read budget retained reserved bytes on {phase}"
    );
    assert_eq!(
        budget.waiting_readers(),
        0,
        "read budget left waiting readers on {phase}"
    );
    assert_eq!(
        derived_weak.strong_count(),
        0,
        "derived TaskContext leaked on {phase}"
    );
    assert_eq!(
        root_weak.strong_count(),
        0,
        "root TaskContext leaked on {phase}"
    );
}

/// Inherited `QueryId` introduces no `Arc` reference cycle / `TaskContext` leak
/// (on normal completion or early cancellation) and causes zero extra storage
/// requests.
#[rstest]
#[case::stamped_root(true)]
#[case::unstamped_root_propagated(false)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_inherited_query_id_no_leak_and_no_extra_io(#[case] stamped_root: bool) {
    use datafusion::prelude::SessionConfig;

    let dir = TempStrDir::default();
    write(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let baseline_ds = open(&dir, Some(16 * 1024 * 1024)).await;
    let dataset = open(&dir, Some(16 * 1024 * 1024)).await;

    let build_plan = |ds: &Arc<Dataset>| {
        FilteredReadExec::try_new(
            ds.clone(),
            FilteredReadOptions::basic_full_read(ds).with_batch_size(1024),
            None,
        )
        .unwrap()
    };

    // Baseline cold storage request count without QueryId extension.
    let (baseline_batches, baseline_io) = with_io_stats(&baseline_ds, async {
        build_plan(&baseline_ds)
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap()
    })
    .await;

    // 1. Normal completion under derived context: identical cold IO and zero context retention.
    let (root_weak, derived_weak, derived_batches, derived_io) = {
        let root = if stamped_root {
            Arc::new(TaskContext::default().with_session_config(
                SessionConfig::new().with_extension(Arc::new(QueryId::unique())),
            ))
        } else {
            Arc::new(TaskContext::default())
        };
        let derived = if stamped_root {
            derive_task_context_with_batch_size(&root, 512)
        } else {
            derive_task_context_from_template(&root, true)
        };
        let root_weak = Arc::downgrade(&root);
        let derived_weak = Arc::downgrade(&derived);
        let (batches, io) = with_io_stats(&dataset, async {
            build_plan(&dataset)
                .execute(0, derived.clone())
                .unwrap()
                .try_collect::<Vec<RecordBatch>>()
                .await
                .unwrap()
        })
        .await;
        (root_weak, derived_weak, batches, io)
    };
    assert_eq!(
        by_id(derived_batches).unwrap(),
        by_id(baseline_batches).unwrap()
    );
    assert_eq!(derived_io.read_iops, baseline_io.read_iops);
    assert_eq!(derived_io.read_bytes, baseline_io.read_bytes);
    assert_contexts_and_budget_released_eventually(
        &dataset,
        &root_weak,
        &derived_weak,
        "normal completion",
    )
    .await;

    // 2. Early cancellation mid-stream also releases contexts and budget cleanly.
    let (cancel_root_weak, cancel_derived_weak) = {
        let root = if stamped_root {
            Arc::new(TaskContext::default().with_session_config(
                SessionConfig::new().with_extension(Arc::new(QueryId::unique())),
            ))
        } else {
            Arc::new(TaskContext::default())
        };
        let derived = if stamped_root {
            derive_task_context_with_batch_size(&root, 32)
        } else {
            derive_task_context_from_template(&root, true)
        };
        let root_weak = Arc::downgrade(&root);
        let derived_weak = Arc::downgrade(&derived);
        let mut stream = build_plan(&dataset).execute(0, derived.clone()).unwrap();
        let _ = within(30, stream.try_next()).await.unwrap();
        drop(stream);
        (root_weak, derived_weak)
    };
    assert_contexts_and_budget_released_eventually(
        &dataset,
        &cancel_root_weak,
        &cancel_derived_weak,
        "cancellation",
    )
    .await;

    // 3. Injected storage I/O error also releases derived/root contexts and budget cleanly.
    let failing = Arc::new(FailingProxyStore::new());
    let failing_ds = Arc::new(
        DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
            .with_session(Arc::new(
                Session::default().with_read_memory_limit(16 * 1024 * 1024),
            ))
            .with_store_params(StorageParams {
                backend_wrappers: vec![failing.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let _ = failing_ds.get_fragments()[0]
        .open(failing_ds.schema(), FragReadConfig::default())
        .await
        .unwrap();
    for method in ["get_opts", "get_ranges"] {
        failing.fail_after_n(method, "/data/", 0, "injected read failure");
    }
    let (err_root_weak, err_derived_weak) = {
        let root = if stamped_root {
            Arc::new(TaskContext::default().with_session_config(
                SessionConfig::new().with_extension(Arc::new(QueryId::unique())),
            ))
        } else {
            Arc::new(TaskContext::default())
        };
        let derived = if stamped_root {
            derive_task_context_with_batch_size(&root, 32)
        } else {
            derive_task_context_from_template(&root, true)
        };
        let root_weak = Arc::downgrade(&root);
        let derived_weak = Arc::downgrade(&derived);
        let failing_plan = FilteredReadExec::try_new(
            failing_ds.clone(),
            FilteredReadOptions::basic_full_read(&failing_ds).with_batch_size(32),
            None,
        )
        .unwrap();
        let err = within(
            30,
            failing_plan
                .execute(0, derived)
                .unwrap()
                .try_collect::<Vec<RecordBatch>>(),
        )
        .await;
        assert!(err.is_err(), "expected injected storage error to propagate");
        (root_weak, derived_weak)
    };
    assert_contexts_and_budget_released_eventually(
        &failing_ds,
        &err_root_weak,
        &err_derived_weak,
        "storage error",
    )
    .await;
}

/// A fragment's small numeric page should not be fetched once per wide-column unit.
#[rstest]
#[tokio::test]
async fn narrow_page_shared_by_budgeted_units(
    #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
) {
    let dir = TempStrDir::default();
    let batch = gen_batch()
        .col("state", array::rand::<Float32Type>())
        .col("image", array::rand_fixedbin(ByteCount::from(16384), true))
        .into_batch_rows(512.into())
        .unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(version),
            max_rows_per_file: 256,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ds = open(&dir, Some(8 << 20)).await;
    assert_eq!(ds.fragments().len(), 2);
    let sizes = assert_narrow_pages_read_once(&ds, batch, 16).await;
    assert_eq!(sizes.len(), 2);
}

/// A page can exceed the cloud seek gap and a column can span multiple pages.
#[tokio::test]
async fn budgeted_scan_reuses_large_date_pages() {
    let dir = TempStrDir::default();
    let batch = gen_batch()
        .col("day", array::rand::<arrow_array::types::Date32Type>())
        .col("payload", array::rand_fsb(96))
        .into_batch_rows(65_536.into())
        .unwrap();
    let chunks = [Ok(batch.slice(0, 32_768)), Ok(batch.slice(32_768, 32_768))];
    Dataset::write(
        RecordBatchIterator::new(chunks, batch.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            max_rows_per_group: 32_768,
            file_writer_options: Some(FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ds = open(&dir, Some(48 << 20)).await;
    assert_eq!(ds.fragments().len(), 1);
    let sizes = assert_narrow_pages_read_once(&ds, batch, 1024).await;
    assert_eq!(sizes.len(), 2);
    assert!(sizes.iter().all(|&len| len > 64 * 1024), "{sizes:?}");
}

/// Long runs make the decoded column much larger than its resident page.
#[tokio::test]
async fn compressed_narrow_page_charges_only_aligned_buffers_between_units() {
    const ROWS: usize = 65_536;
    let dir = TempStrDir::default();
    let tasks = (0..ROWS).map(|row| (row / 1024) as i32).collect();
    let batch = gen_batch()
        .col("task_index", array::cycle::<Int32Type>(tasks))
        .col("payload", array::rand_fsb(96))
        .into_batch_rows((ROWS as u64).into())
        .unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let ds = open(&dir, Some(32 << 20)).await;
    let pages = narrow_pages(&ds).await;
    assert_eq!(pages.len(), 1);
    let encoded: u64 = pages[0].buffers.iter().map(|(_, size)| size).sum();
    let reserved: u64 = pages[0]
        .buffers
        .iter()
        .map(|(_, size)| size.next_multiple_of(DEFAULT_PAGE_BUFFER_ALIGNMENT))
        .sum();
    let decoded = (ROWS * size_of::<i32>()) as u64;
    assert!(
        encoded > 0 && encoded * 16 <= decoded,
        "{encoded} vs {decoded}"
    );

    let budget = ds.session.read_budget().unwrap();
    let scan = ScanBudget::new(budget.reader(QueryId::unique()), Default::default());
    let mut reader = ds
        .get_fragment(0)
        .unwrap()
        .open(ds.schema(), FragReadConfig::default())
        .await
        .unwrap();
    let ranges = [0..ROWS as u64];
    reader.observe_widths_for_full_read(&ranges);
    let units = plan_units(&reader, &ranges, 1024, &scan).await.unwrap();
    assert!(units.len() > 1);

    // Drain one unit at a time so no read-ahead obscures the page charge.
    let (_, io) = with_io_stats(&ds, async {
        let mut offset = 0;
        for mut unit in units {
            let reservation = scan.admission().reserve_unit(&mut unit).await;
            let mut batches = reader
                .with_io_stats(reservation.clone())
                .read_ranges(unit.ranges.into(), 1024)
                .await
                .unwrap()
                .buffered(1);
            let mut last_output = None;
            while let Some(actual) = batches.try_next().await.unwrap() {
                reservation.observe_decoded(&actual);
                let bytes = actual.get_array_memory_size() as u64;
                assert!(budget.reserved_bytes() >= reserved + bytes);
                assert_eq!(actual, batch.slice(offset, actual.num_rows()));
                offset += actual.num_rows();
                last_output = Some((actual, reservation.charge_output(bytes)));
            }
            drop(batches);
            drop(reservation);
            let (output, charge) = last_output.unwrap();
            assert_eq!(
                budget.reserved_bytes(),
                reserved + output.get_array_memory_size() as u64
            );
            drop((output, charge));
            assert_eq!(budget.reserved_bytes(), reserved);
        }
        assert_eq!(offset, ROWS);
    })
    .await;
    pages[0].assert_read_once(&io);
    assert!(budget.stats().peak_reserved_bytes <= budget.limit());
    drop(reader);
    assert_released_eventually(&ds).await;
}

struct NarrowPage {
    path: lance_io::storage::Path,
    buffers: Arc<[(u64, u64)]>,
}

impl NarrowPage {
    // Distinct units can request disjoint slices of the same buffer.
    fn assert_read_once(&self, io: &IoStats) {
        for &(offset, size) in self.buffers.iter().filter(|(_, size)| *size > 0) {
            let page = offset..offset + size;
            let overlapping = io
                .requests
                .iter()
                .filter(|req| {
                    req.path == self.path
                        && req
                            .range
                            .as_ref()
                            .is_some_and(|r| r.start < page.end && r.end > page.start)
                })
                .count();
            assert_eq!(overlapping, 1, "{} {page:?} {io:?}", self.path);
        }
    }
}

async fn narrow_pages(ds: &Dataset) -> Vec<NarrowPage> {
    let store = &ds.table_state.storage;
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(store));
    let mut pages = Vec::new();
    for fragment in ds.fragments().iter() {
        let data = &fragment.files[0];
        let path = ds.data_dir().join(data.path.as_str());
        let file = scheduler
            .open_file(&path, &data.file_size_bytes)
            .await
            .unwrap();
        let metadata = FileReader::read_all_metadata(&file).await.unwrap();
        for page in metadata.column_infos[0].page_infos.iter() {
            pages.push(NarrowPage {
                path: path.clone(),
                buffers: page.buffer_offsets_and_sizes.clone(),
            });
        }
    }
    pages
}

async fn assert_narrow_pages_read_once(
    ds: &Dataset,
    batch: RecordBatch,
    batch_size: usize,
) -> Vec<u64> {
    let pages = narrow_pages(ds).await;
    let (actual, io) = with_io_stats(ds, ds.scan().batch_size(batch_size).try_into_batch()).await;
    assert_eq!(actual.unwrap(), batch);
    for page in &pages {
        page.assert_read_once(&io);
    }
    assert_released_eventually(ds).await;
    pages
        .into_iter()
        .map(|page| page.buffers.iter().map(|(_, size)| *size).max().unwrap())
        .collect()
}

/// Test object-store wrapper that holds non-HEAD reads matching `path_substr`
/// until [`Self::release`] is called.
#[derive(Debug)]
struct GatingStoreWrapper {
    path_substr: String,
    released: Arc<std::sync::atomic::AtomicBool>,
    release: Arc<tokio::sync::Notify>,
    entered_count: Arc<std::sync::atomic::AtomicUsize>,
    entered: Arc<tokio::sync::Notify>,
}

impl GatingStoreWrapper {
    fn new(path_substr: impl Into<String>) -> Self {
        Self {
            path_substr: path_substr.into(),
            released: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            release: Arc::new(tokio::sync::Notify::new()),
            entered_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            entered: Arc::new(tokio::sync::Notify::new()),
        }
    }

    fn release(&self) {
        self.released
            .store(true, std::sync::atomic::Ordering::Release);
        self.release.notify_waiters();
    }

    async fn wait_entered(&self) {
        within(15, async {
            loop {
                let notified = self.entered.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self
                    .entered_count
                    .load(std::sync::atomic::Ordering::Acquire)
                    > 0
                {
                    return;
                }
                notified.await;
            }
        })
        .await;
    }
}

#[derive(Debug)]
struct GatingBackend {
    inner: Arc<dyn lance_io::storage::StorageBackend>,
    path_substr: String,
    released: Arc<std::sync::atomic::AtomicBool>,
    release: Arc<tokio::sync::Notify>,
    entered_count: Arc<std::sync::atomic::AtomicUsize>,
    entered: Arc<tokio::sync::Notify>,
}

impl GatingBackend {
    async fn wait_if_gated(&self, location: &lance_io::storage::Path) {
        if !location.as_ref().contains(&self.path_substr) {
            return;
        }
        self.entered_count
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.entered.notify_waiters();
        loop {
            let notified = self.release.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.released.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }
}

impl std::fmt::Display for GatingBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GatingBackend({})", self.inner)
    }
}

#[async_trait::async_trait]
impl lance_io::storage::StorageBackend for GatingBackend {
    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: lance_io::storage::PaginatedListOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn put_opts(
        &self,
        location: &lance_io::storage::Path,
        bytes: lance_io::storage::PutPayload,
        opts: lance_io::storage::PutOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PutResult> {
        self.inner.put_opts(location, bytes, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &lance_io::storage::Path,
        opts: lance_io::storage::PutMultipartOptions,
    ) -> lance_io::storage::Result<Box<dyn lance_io::storage::backend::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &lance_io::storage::Path,
        options: lance_io::storage::GetOptions,
    ) -> lance_io::storage::Result<lance_io::storage::GetResult> {
        if !options.head {
            self.wait_if_gated(location).await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &lance_io::storage::Path,
        ranges: &[Range<u64>],
    ) -> lance_io::storage::Result<Vec<bytes::Bytes>> {
        self.wait_if_gated(location).await;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::Path>>
    {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&lance_io::storage::Path>,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ObjectMeta>>
    {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&lance_io::storage::Path>,
        offset: &lance_io::storage::Path,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ObjectMeta>>
    {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&lance_io::storage::Path>,
    ) -> lance_io::storage::Result<lance_io::storage::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &lance_io::storage::Path,
        to: &lance_io::storage::Path,
        opts: lance_io::storage::CopyOptions,
    ) -> lance_io::storage::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }

    async fn rename_opts(
        &self,
        from: &lance_io::storage::Path,
        to: &lance_io::storage::Path,
        opts: lance_io::storage::RenameOptions,
    ) -> lance_io::storage::Result<()> {
        self.inner.rename_opts(from, to, opts).await
    }
}

impl lance_io::storage::BackendWrapper for GatingStoreWrapper {
    fn wrap(
        &self,
        _storage_prefix: &str,
        original: Arc<dyn lance_io::storage::StorageBackend>,
    ) -> Arc<dyn lance_io::storage::StorageBackend> {
        Arc::new(GatingBackend {
            inner: original,
            path_substr: self.path_substr.clone(),
            released: self.released.clone(),
            release: self.release.clone(),
            entered_count: self.entered_count.clone(),
            entered: self.entered.clone(),
        })
    }
}

struct FlagWaker {
    woken: std::sync::atomic::AtomicBool,
    notify: tokio::sync::Notify,
}

impl FlagWaker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            woken: std::sync::atomic::AtomicBool::new(false),
            notify: tokio::sync::Notify::new(),
        })
    }

    fn is_woken(&self) -> bool {
        self.woken.load(std::sync::atomic::Ordering::Acquire)
    }

    async fn wait_woken(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_woken() {
                return;
            }
            notified.await;
        }
    }
}

impl futures::task::ArcWake for FlagWaker {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        arc_self
            .woken
            .store(true, std::sync::atomic::Ordering::Release);
        arc_self.notify.notify_waiters();
    }
}

async fn open_with_wrapper(
    dir: &str,
    limit: u64,
    wrapper: Arc<dyn lance_io::storage::BackendWrapper>,
) -> Arc<Dataset> {
    let dataset = DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
        .with_store_params(StorageParams {
            backend_wrappers: vec![wrapper],
            ..Default::default()
        })
        .with_session(Arc::new(Session::default().with_read_memory_limit(limit)))
        .load()
        .await
        .unwrap();
    Arc::new(dataset)
}

async fn write_blob_v2_dataset_sized(
    dir: &str,
    fragments: usize,
    rows_per_fragment: usize,
    payload_bytes: usize,
) {
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        blob_field("blobs", true),
    ]));
    let batches: Vec<RecordBatch> = (0..fragments)
        .map(|f| {
            let base = f * rows_per_fragment;
            let ids = Arc::new(Int32Array::from_iter_values(
                base as i32..(base + rows_per_fragment) as i32,
            ));
            let mut builder = crate::blob::BlobArrayBuilder::new(rows_per_fragment);
            for r in 0..rows_per_fragment {
                let fill = ((base + r) % 251) as u8;
                builder.push_bytes(vec![fill; payload_bytes]).unwrap();
            }
            RecordBatch::try_new(schema.clone(), vec![ids, builder.finish().unwrap()]).unwrap()
        })
        .collect();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        dir,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// Polling cloned receivers via `Stream::poll_next` broadcasts wakeups so a
/// waiter suspended before a sibling never swallows the wakeup for Unit A.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_suspended_waiter_broadcast_wakeup() {
    let dir = TempStrDir::default();
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(2),
            FragmentRowCount::from(1024),
            Some(WriteParams {
                max_rows_per_file: 1024,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let unbudgeted = open(&dir, None).await;
    let expected = by_id(vec![unbudgeted.scan().try_into_batch().await.unwrap()]).unwrap();
    let frag0_path = unbudgeted.fragments()[0].files[0].path.clone();

    let gate = Arc::new(GatingStoreWrapper::new(frag0_path));
    let dataset = open_with_wrapper(&dir, 64 * 1024 * 1024, gate.clone()).await;
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(1024)
        .with_fragment_readahead(1);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let mut p0 = plan.execute(0, ctx.clone()).unwrap();
    let mut p1 = plan.execute(1, ctx).unwrap();

    // Register Partition 0 first, then Partition 1, while Unit A is gated.
    let mut p0_fut = Box::pin(p0.try_next());
    let mut p1_fut = Box::pin(p1.try_next());
    let w0 = FlagWaker::new();
    let w1 = FlagWaker::new();
    let waker0 = futures::task::waker_ref(&w0);
    let waker1 = futures::task::waker_ref(&w1);
    let mut cx0 = std::task::Context::from_waker(&waker0);
    let mut cx1 = std::task::Context::from_waker(&waker1);
    assert!(p0_fut.as_mut().poll(&mut cx0).is_pending());
    assert!(p1_fut.as_mut().poll(&mut cx1).is_pending());

    gate.wait_entered().await;
    gate.release();

    // Verify Partition 1's own waker is notified via broadcast wakeup BEFORE
    // repolling Partition 1 (while Partition 0 stays suspended throughout).
    within(15, w1.wait_woken()).await;
    assert!(
        w1.is_woken(),
        "Partition 1's waker must be broadcast-notified despite Partition 0 registering first"
    );

    // Never repoll Partition 0; Partition 1 must wake and drain both units.
    let mut batches = Vec::new();
    let first = within(15, p1_fut).await.unwrap().unwrap();
    batches.push(first);
    batches.extend(within(15, p1.try_collect::<Vec<_>>()).await.unwrap());
    assert_eq!(by_id(batches).unwrap(), expected);

    drop(p0_fut);
    drop(p0);
    assert_released_eventually(&dataset).await;
}

/// Suspending Partition 0 mid-`Poll::Pending` (including on unknown-width
/// compressed columns that trigger a `StartGate` probe under a 1-unit tight
/// budget) never deadlocks Partition 1.
#[rstest]
#[case::known_width_normal_decode(false)]
#[case::unknown_width_start_gate_probe(true)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_mid_poll_suspension_liveness(#[case] compressed_unknown: bool) {
    let dir = TempStrDir::default();
    if compressed_unknown {
        let field = Field::new("value", DataType::Utf8, false).with_metadata(HashMap::from([(
            COMPRESSION_META_KEY.into(),
            "zstd".into(),
        )]));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            field,
        ]));
        let batches: Vec<RecordBatch> = (0..4)
            .map(|f| {
                let base = f * 256;
                let ids = Arc::new(Int32Array::from_iter_values(base..base + 256));
                let vals = Arc::new(StringArray::from(
                    (0..256)
                        .map(|i| format!("row-{}-{}", base + i, "x".repeat(512)))
                        .collect::<Vec<_>>(),
                ));
                RecordBatch::try_new(schema.clone(), vec![ids, vals]).unwrap()
            })
            .collect();
        Dataset::write(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            &dir,
            Some(WriteParams {
                max_rows_per_file: 256,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    } else {
        write(&dir, LanceFileVersion::V2_2, Shape::Int, 4, None).await;
    }

    let unbudgeted = open(&dir, None).await;
    let expected = by_id(vec![unbudgeted.scan().try_into_batch().await.unwrap()]).unwrap();
    let frag0_path = unbudgeted.fragments()[0].files[0].path.clone();

    let limit = 16 * 1024;
    let gate = Arc::new(GatingStoreWrapper::new(frag0_path));
    let dataset = open_with_wrapper(&dir, limit, gate.clone()).await;
    let other_query = dataset
        .session
        .read_budget()
        .unwrap()
        .reader(QueryId::unique())
        .charge(limit);

    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(64);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let mut p0 = plan.execute(0, ctx.clone()).unwrap();
    let p1 = plan.execute(1, ctx).unwrap();

    // Suspend Partition 0 while Fragment 0 is still gated (`Poll::Pending`),
    // then unblock storage and never repoll Partition 0.
    let mut p0_fut = Box::pin(p0.try_next());
    let w0 = FlagWaker::new();
    let waker0 = futures::task::waker_ref(&w0);
    let mut cx0 = std::task::Context::from_waker(&waker0);
    assert!(p0_fut.as_mut().poll(&mut cx0).is_pending());
    gate.release();

    let drained = within(30, p1.try_collect::<Vec<_>>()).await.unwrap();
    assert_eq!(by_id(drained).unwrap(), expected);

    drop(p0_fut);
    drop(p0);
    drop(other_query);
    assert_released_eventually(&dataset).await;
}

/// Under a tight read budget on Blob v2 (`materialization_readahead_bytes = None`),
/// all units share one scan-wide `payload_reader` so stalled partitions never
/// amplify payload overdrafts across `P` units.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_partitions_blob_v2_stalled_overdraft_bounded() {
    let dir = TempStrDir::default();
    const FRAGS: usize = 8;
    const ROWS_PER_FRAG: usize = 16;
    const PAYLOAD_BYTES: usize = 128 * 1024;
    const BATCH_SIZE: u32 = 8; // 1 MiB per materialized payload batch
    write_blob_v2_dataset_sized(&dir, FRAGS, ROWS_PER_FRAG, PAYLOAD_BYTES).await;

    let unbudgeted = open(&dir, None).await;
    let mut scan = unbudgeted.scan();
    scan.project(&["id", "blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .batch_size(BATCH_SIZE as usize);
    let expected = by_id(vec![scan.try_into_batch().await.unwrap()]).unwrap();

    // Limit smaller than one 1 MiB payload batch so every payload batch overdraws.
    let limit = 256 * 1024;
    let gate = Arc::new(GatingStoreWrapper::new("/data/"));
    let dataset = open_with_wrapper(&dir, limit, gate.clone()).await;
    let projection = dataset
        .empty_projection()
        .union_columns(["id", "blobs"], OnMissing::Error)
        .unwrap()
        .with_blob_handling(BlobHandling::AllBinary);
    let mut options = FilteredReadOptions::new(projection).with_batch_size(BATCH_SIZE);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(8);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let mut partitions: Vec<_> = (0..8)
        .map(|p| plan.execute(p, ctx.clone()).unwrap())
        .collect();

    // Start the scan without popping any batch, then release storage and let
    // the producer run while all 8 consumers remain stalled.
    let mut p0_fut = Box::pin(partitions[0].try_next());
    let w0 = FlagWaker::new();
    let waker0 = futures::task::waker_ref(&w0);
    let mut cx0 = std::task::Context::from_waker(&waker0);
    assert!(p0_fut.as_mut().poll(&mut cx0).is_pending());
    gate.release();

    let budget = dataset.session.read_budget().unwrap();
    let one_payload_batch = BATCH_SIZE as u64 * PAYLOAD_BYTES as u64;
    within(15, async {
        while budget.stats().peak_reserved_bytes < one_payload_batch {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    tokio::time::sleep(Duration::from_millis(150)).await;

    let stalled_peak = budget.stats().peak_reserved_bytes;
    // Per-unit payload_readers would overdraw ~8 MiB across 8 units; a single
    // shared payload_reader caps stalled overdraft strictly below two oversized
    // payload batches (~1 MiB payload + descriptor/unit overhead).
    assert!(
        stalled_peak < 2 * one_payload_batch,
        "stalled Blob v2 peak_reserved_bytes {stalled_peak} indicates multi-unit payload overdraft amplification"
    );

    let mut all_batches = Vec::new();
    if let Some(b) = within(30, p0_fut).await.unwrap() {
        all_batches.push(b);
    }
    let rest = within(
        30,
        futures::future::try_join_all(partitions.into_iter().map(|p| p.try_collect::<Vec<_>>())),
    )
    .await
    .unwrap();
    all_batches.extend(rest.into_iter().flatten());
    assert_eq!(by_id(all_batches).unwrap(), expected);
    assert_released_eventually(&dataset).await;
}

/// When Blob v2 `materialization_readahead_bytes` (1-batch admission) combines
/// with `batch_size_bytes` splitting, a consumer pausing after 1 split chunk
/// never starves a sibling draining the remaining chunks and subsequent batches.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_blob_v2_materialization_split_liveness() {
    let dir = TempStrDir::default();
    write_blob_v2_dataset_sized(&dir, 4, 64, 8 * 1024).await;

    let unbudgeted = open(&dir, None).await;
    let mut scan = unbudgeted.scan();
    scan.project(&["id", "blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .batch_size(32);
    let expected = by_id(vec![scan.try_into_batch().await.unwrap()]).unwrap();

    let dataset = open(&dir, Some(4 * 1024 * 1024)).await;
    let projection = dataset
        .empty_projection()
        .union_columns(["id", "blobs"], OnMissing::Error)
        .unwrap()
        .with_blob_handling(BlobHandling::AllBinary);
    let mut options = FilteredReadOptions::new(projection)
        .with_batch_size(32)
        .with_materialization_readahead_bytes(256 * 1024)
        .with_file_reader_options(FileReaderOptions {
            batch_size_bytes: Some(64 * 1024),
            ..Default::default()
        });
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let mut p0 = plan.execute(0, ctx.clone()).unwrap();
    let p1 = plan.execute(1, ctx).unwrap();

    // Partition 0 takes one split chunk and pauses; Partition 1 must drain all
    // remaining chunks and unblock subsequent materialization admissions.
    let mut batches = vec![within(15, p0.try_next()).await.unwrap().unwrap()];
    assert!(batches[0].num_rows() < 32, "expected split chunk");
    batches.extend(within(30, p1.try_collect::<Vec<_>>()).await.unwrap());
    batches.extend(within(15, p0.try_collect::<Vec<_>>()).await.unwrap());

    assert_eq!(by_id(batches).unwrap(), expected);
    assert_released_eventually(&dataset).await;
}

/// Live-unit credits stay strictly bounded by `initial_units` while all
/// consumers are stalled before popping their first batch, independently of
/// physical storage GET counts.
#[rstest]
#[case::readahead_above_partitions(4, 16, 4)]
#[case::readahead_one(4, 1, 1)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_live_unit_credit_high_water_mark(
    #[case] partitions: usize,
    #[case] readahead: usize,
    #[case] expected_initial_cap: usize,
) {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 20, None).await;
    let expected = read(&open(&dir, None).await, Read::Scan, 1024, rows).await;

    let gate = Arc::new(GatingStoreWrapper::new("/data/"));
    let dataset = open_with_wrapper(&dir, 64 * 1024 * 1024, gate.clone()).await;
    // One output batch per fragment (3276 <= 4096) so all `expected_initial_cap`
    // admitted units fit in the 4-entry `ready_batches` queue without blocking
    // `ready_tx.send` before reaching the cap.
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(4096)
        .with_fragment_readahead(readahead);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(partitions);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let mut streams: Vec<_> = (0..partitions)
        .map(|p| plan.execute(p, ctx.clone()).unwrap())
        .collect();

    let mut p0_fut = Box::pin(streams[0].try_next());
    let w0 = FlagWaker::new();
    let waker0 = futures::task::waker_ref(&w0);
    let mut cx0 = std::task::Context::from_waker(&waker0);
    assert!(p0_fut.as_mut().poll(&mut cx0).is_pending());
    gate.release();

    within(15, async {
        while plan.peak_live_units().await.unwrap_or(0) < expected_initial_cap {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    let peak_live = plan
        .peak_live_units()
        .await
        .expect("budgeted multipart scan must expose peak_live_units");
    assert!(
        peak_live <= expected_initial_cap,
        "stalled consumers admitted {peak_live} live units > initial_units={expected_initial_cap}"
    );
    assert_eq!(peak_live, expected_initial_cap);

    let mut all = Vec::new();
    if let Some(first) = within(30, p0_fut).await.unwrap() {
        all.push(first);
    }
    let rest = within(
        30,
        futures::future::try_join_all(streams.into_iter().map(|s| s.try_collect::<Vec<_>>())),
    )
    .await
    .unwrap();
    all.extend(rest.into_iter().flatten());
    assert_eq!(by_id(all).unwrap(), expected);
    assert_released_eventually(&dataset).await;
}

/// A delayed Fragment 0 data read must not head-of-line block batches from
/// Fragments 1..3 from reaching active partitions.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_delayed_first_fragment_no_hol_block() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::Int, 4, None).await;
    let unbudgeted = open(&dir, None).await;
    let expected = read(&unbudgeted, Read::Scan, 1024, rows).await;
    let frag0_path = unbudgeted.fragments()[0].files[0].path.clone();

    let gate = Arc::new(GatingStoreWrapper::new(frag0_path));
    let dataset = open_with_wrapper(&dir, 64 * 1024 * 1024, gate.clone()).await;
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(1024)
        .with_fragment_readahead(4);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let mut streams: Vec<_> = (0..4)
        .map(|p| plan.execute(p, ctx.clone()).unwrap())
        .collect();

    // Ensure Fragment 0's read has actually entered the gate, then verify
    // Partition 0 still receives a batch from Fragments 1..3 while Fragment 0
    // remains blocked.
    let first_fut = streams[0].try_next();
    let ((), first) = within(15, async { tokio::join!(gate.wait_entered(), first_fut) }).await;
    let first = first.unwrap().unwrap();
    assert!(first.num_rows() > 0);

    gate.release();
    let mut all = vec![first];
    let rest = within(
        30,
        futures::future::try_join_all(streams.into_iter().map(|s| s.try_collect::<Vec<_>>())),
    )
    .await
    .unwrap();
    all.extend(rest.into_iter().flatten());
    assert_eq!(by_id(all).unwrap(), expected);
    assert_released_eventually(&dataset).await;
}

/// Regression test for OSS-3712: under a 60 GiB read memory limit on a
/// 15-fragment narrow table with 30 partitions, all 30 partitions participate
/// instead of only the first 4 taking every fragment.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_partitions_fairness_30_partitions_15_fragments() {
    let dir = TempStrDir::default();
    const FRAGMENTS: u32 = 15;
    const ROWS_PER_FRAG: u32 = 4096;
    const PARTITIONS: usize = 30;
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("value", array::step::<Int32Type>())
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(FRAGMENTS),
            FragmentRowCount::from(ROWS_PER_FRAG),
            Some(WriteParams {
                max_rows_per_file: ROWS_PER_FRAG as usize,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let unbudgeted = open(&dir, None).await;
    let expected = by_id(vec![unbudgeted.scan().try_into_batch().await.unwrap()]).unwrap();
    let dataset = open(&dir, Some(60 * 1024 * 1024 * 1024)).await;

    // (a) Synchronized initial demand: all 30 partitions start together and
    // must all receive decoded batches.
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(256);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(PARTITIONS);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let ctx = context();
    let barrier = Arc::new(tokio::sync::Barrier::new(PARTITIONS));
    let per_partition = within(
        30,
        futures::future::try_join_all((0..PARTITIONS).map(|p| {
            let mut stream = plan.execute(p, ctx.clone()).unwrap();
            let barrier = barrier.clone();
            async move {
                barrier.wait().await;
                let mut batches = Vec::new();
                while let Some(batch) = stream.try_next().await? {
                    batches.push(batch);
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                Ok::<_, datafusion::error::DataFusionError>(batches)
            }
        })),
    )
    .await
    .unwrap();
    let active_partitions = per_partition
        .iter()
        .filter(|batches| batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0)
        .count();
    assert_eq!(
        active_partitions, PARTITIONS,
        "expected all {PARTITIONS} partitions active on 15-fragment scan under 60 GiB limit"
    );
    let all: Vec<_> = per_partition.into_iter().flatten().collect();
    assert_eq!(by_id(all).unwrap(), expected);
    assert_released_eventually(&dataset).await;

    // (b) Unthrottled run: exact row equality and non-zero shared decode_time.
    let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(256);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(PARTITIONS);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
    let fast = within(
        30,
        futures::future::try_join_all((0..PARTITIONS).map(|p| {
            plan.execute(p, ctx.clone())
                .unwrap()
                .try_collect::<Vec<_>>()
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        by_id(fast.into_iter().flatten().collect()).unwrap(),
        expected
    );
    let decode_time = plan
        .metrics()
        .unwrap()
        .sum_by_name("decode_time")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        decode_time > 0,
        "shared decode_time metric must be recorded"
    );
    assert_released_eventually(&dataset).await;
}

/// Dropping all partition streams while the plan stays alive cancels the
/// producer and releases all reservations; and a 30-partition scan under a
/// tight memory budget keeps `peak_reserved_bytes` bounded without 30x
/// overdraft amplification.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_partitions_cancel_with_retained_plan_and_tight_memory_30p() {
    let dir = TempStrDir::default();
    let rows = write(&dir, LanceFileVersion::V2_2, Shape::FixedBinary, 16, None).await;
    let expected = read(&open(&dir, None).await, Read::Scan, 1024, rows).await;

    // (a) Cancel all 4 partition streams while retaining `plan`.
    let cancel_ds = open(&dir, Some(1024 * 1024)).await;
    let mut options = FilteredReadOptions::basic_full_read(&cancel_ds).with_batch_size(128);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
    let plan = FilteredReadExec::try_new(cancel_ds.clone(), options, None).unwrap();
    let ctx = context();
    let mut streams: Vec<_> = (0..4)
        .map(|p| plan.execute(p, ctx.clone()).unwrap())
        .collect();
    let first = within(15, streams[0].try_next()).await.unwrap().unwrap();
    assert!(first.num_rows() > 0);
    drop(streams);
    assert_released_eventually(&cancel_ds).await;
    drop(plan);

    // (b) 30 partitions under a tight 16 MiB budget stay memory-bounded.
    let limit = 16 * 1024 * 1024;
    let tight_ds = open(&dir, Some(limit)).await;
    let budget = tight_ds.session.read_budget().unwrap();
    budget.reset_peak();
    let mut options = FilteredReadOptions::basic_full_read(&tight_ds).with_batch_size(256);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(30);
    let plan = FilteredReadExec::try_new(tight_ds.clone(), options, None).unwrap();
    let partitions = within(
        60,
        futures::future::try_join_all((0..30).map(|p| {
            plan.execute(p, ctx.clone())
                .unwrap()
                .try_collect::<Vec<_>>()
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        by_id(partitions.into_iter().flatten().collect()).unwrap(),
        expected
    );
    let peak = budget.stats().peak_reserved_bytes;
    assert!(
        peak <= limit + 2 * DEFAULT_MIN_UNIT_BYTES,
        "tight-memory 30p peak_reserved_bytes {peak} exceeded bound {}",
        limit + 2 * DEFAULT_MIN_UNIT_BYTES
    );
    assert_released_eventually(&tight_ds).await;
}

/// Regression test for Blob v2 paired FIFO ticket ordering across a
/// multi-fragment, multi-partition scan with 1-batch
/// `materialization_readahead_bytes` and a tight session `read_memory_limit`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_budgeted_partitions_blob_v2_one_batch_materialization_no_deadlock() {
    let dir = TempStrDir::default();
    const FRAGS: usize = 8;
    const ROWS_PER_FRAG: usize = 16;
    const PAYLOAD_BYTES: usize = 64 * 1024;
    const BATCH_SIZE: u32 = 8; // 512 KiB per materialized batch
    const ONE_BATCH_BYTES: u64 = (BATCH_SIZE as u64) * (PAYLOAD_BYTES as u64);
    write_blob_v2_dataset_sized(&dir, FRAGS, ROWS_PER_FRAG, PAYLOAD_BYTES).await;

    let unbudgeted = open(&dir, None).await;
    let mut scan = unbudgeted.scan();
    scan.project(&["id", "blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .batch_size(BATCH_SIZE as usize);
    let expected = by_id(vec![scan.try_into_batch().await.unwrap()]).unwrap();

    for _round in 0..4 {
        let gate = Arc::new(GatingStoreWrapper::new("/data/"));
        let dataset = open_with_wrapper(&dir, ONE_BATCH_BYTES, gate.clone()).await;
        let projection = dataset
            .empty_projection()
            .union_columns(["id", "blobs"], OnMissing::Error)
            .unwrap()
            .with_blob_handling(BlobHandling::AllBinary);
        let mut options = FilteredReadOptions::new(projection)
            .with_batch_size(BATCH_SIZE)
            .with_fragment_readahead(FRAGS)
            .with_materialization_readahead_bytes(ONE_BATCH_BYTES);
        options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let ctx = context();
        let mut streams: Vec<_> = (0..4)
            .map(|p| plan.execute(p, ctx.clone()).unwrap())
            .collect();
        // Start polling before releasing the storage gate so fragments hit
        // storage concurrently under 1-batch materialization capacity.
        let mut p0_fut = Box::pin(streams[0].try_next());
        let w0 = FlagWaker::new();
        let waker0 = futures::task::waker_ref(&w0);
        let mut cx0 = std::task::Context::from_waker(&waker0);
        assert!(p0_fut.as_mut().poll(&mut cx0).is_pending());
        within(15, gate.wait_entered()).await;
        gate.release();

        let mut all = Vec::new();
        if let Some(first) = within(30, p0_fut).await.unwrap() {
            all.push(first);
        }
        let drained = within(
            30,
            futures::future::try_join_all(streams.into_iter().map(|s| s.try_collect::<Vec<_>>())),
        )
        .await
        .unwrap();
        all.extend(drained.into_iter().flatten());
        assert_eq!(by_id(all).unwrap(), expected);
        assert_released_eventually(&dataset).await;
    }
}

/// Regression test for Blob v2 producer liveness with `P = 2`,
/// `fragment_readahead = 1` (`initial_units = 1`, `ramp_target = 0`), and
/// multi-batch units: transitioning `ready_tasks` from full (`>= P`) back to
/// available (`< P`) while the sole live unit still has pending batches must
/// always wake the producer instead of parking exclusively on
/// `producer_wakeup`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_blob_v2_readahead_one_multi_batch_liveness() {
    let dir = TempStrDir::default();
    const FRAGS: usize = 3;
    const ROWS_PER_FRAG: usize = 32;
    const PAYLOAD_BYTES: usize = 32 * 1024;
    const BATCH_SIZE: u32 = 4; // 8 batches per fragment/unit
    const ONE_BATCH_BYTES: u64 = (BATCH_SIZE as u64) * (PAYLOAD_BYTES as u64);
    write_blob_v2_dataset_sized(&dir, FRAGS, ROWS_PER_FRAG, PAYLOAD_BYTES).await;

    let unbudgeted = open(&dir, None).await;
    let mut scan = unbudgeted.scan();
    scan.project(&["id", "blobs"])
        .unwrap()
        .blob_handling(BlobHandling::AllBinary)
        .batch_size(BATCH_SIZE as usize);
    let expected = by_id(vec![scan.try_into_batch().await.unwrap()]).unwrap();

    for _round in 0..6 {
        let dataset = open(&dir, Some(ONE_BATCH_BYTES)).await;
        let projection = dataset
            .empty_projection()
            .union_columns(["id", "blobs"], OnMissing::Error)
            .unwrap()
            .with_blob_handling(BlobHandling::AllBinary);
        let mut options = FilteredReadOptions::new(projection)
            .with_batch_size(BATCH_SIZE)
            .with_fragment_readahead(1)
            .with_materialization_readahead_bytes(ONE_BATCH_BYTES);
        options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
        let plan = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let ctx = context();
        let mut p0 = plan.execute(0, ctx.clone()).unwrap();
        let mut p1 = plan.execute(1, ctx).unwrap();

        let mut all = Vec::new();
        // Take one batch on Partition 0 and pause it while Partition 1 drains
        // with backpressure, forcing repeated full -> available `ready_tasks`
        // transitions under `fragment_readahead = 1` (`ramp_target = 0`).
        if let Some(first) = within(15, p0.try_next()).await.unwrap() {
            all.push(first);
        }
        while let Some(batch) = within(15, p1.try_next()).await.unwrap() {
            all.push(batch);
            tokio::task::yield_now().await;
        }
        all.extend(within(15, p0.try_collect::<Vec<_>>()).await.unwrap());
        assert_eq!(by_id(all).unwrap(), expected);
        assert_eq!(plan.peak_live_units().await, Some(1));
        assert_released_eventually(&dataset).await;
    }
}

/// Regression test for constrained explicit `io_buffer_size` with a session
/// read budget and more admitted units than decode workers (`M > P`): when
/// lower-priority fragments open and enter the pool ahead of Fragment 0,
/// Fragment 0's highest-priority scheduled response fills the constrained I/O
/// buffer and blocks lower-priority reads until Fragment 0 is polled. Decode
/// workers must never park behind lower-priority streams and starve Fragment 0.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_budgeted_partitions_constrained_io_buffer_reordered_readiness() {
    let dir = TempStrDir::default();
    const FRAGS: usize = 6;
    const ROWS_PER_FRAG: usize = 256;
    const PAYLOAD_BYTES: usize = 4 * 1024; // ~1 MiB per fragment
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Binary, false),
    ]));
    let batches: Vec<RecordBatch> = (0..FRAGS)
        .map(|f| {
            let base = f * ROWS_PER_FRAG;
            let ids = Arc::new(Int32Array::from_iter_values(
                base as i32..(base + ROWS_PER_FRAG) as i32,
            ));
            let vals: Vec<Vec<u8>> = (0..ROWS_PER_FRAG)
                .map(|r| vec![((base + r) % 251) as u8; PAYLOAD_BYTES])
                .collect();
            let refs: Vec<&[u8]> = vals.iter().map(Vec::as_slice).collect();
            RecordBatch::try_new(schema.clone(), vec![ids, Arc::new(BinaryArray::from(refs))])
                .unwrap()
        })
        .collect();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAG,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let unbudgeted = open(&dir, None).await;
    let expected = by_id(vec![unbudgeted.scan().try_into_batch().await.unwrap()]).unwrap();
    let frag0_path = unbudgeted.fragments()[0].files[0].path.clone();

    // (a) Deliberately gate Fragment 0 until `peak_live_units > P = 2` so
    // lower-priority streams are deterministically admitted ahead of Fragment 0
    // while Fragment 0 holds highest ScanScheduler priority (0). Use an
    // explicit 1.5 MiB I/O buffer (~1.5 fragments): large enough for Fragment 1
    // (~1 MiB) to deliver and ramp `current_unit_cap` past `P = 2` while
    // Fragment 0's footer read is gated (`min_in_flight = 0`), yet small enough
    // that one in-flight ~1 MiB fragment blocks lower-priority reads on
    // `bytes_avail`.
    let gate = Arc::new(GatingStoreWrapper::new(frag0_path));
    let dataset = open_with_wrapper(&dir, 64 * 1024 * 1024, gate.clone()).await;
    let mut options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(32)
        .with_fragment_readahead(FRAGS)
        .with_io_buffer_size(1536 * 1024);
    options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
    let plan = Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap());
    let ctx = context();
    let streams: Vec<_> = (0..2)
        .map(|p| plan.execute(p, ctx.clone()).unwrap())
        .collect();

    let drain_fut = within(
        30,
        futures::future::try_join_all(streams.into_iter().map(|s| s.try_collect::<Vec<_>>())),
    );
    let release_fut = async {
        within(15, gate.wait_entered()).await;
        within(15, async {
            while plan.peak_live_units().await.unwrap_or(0) <= 2 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        gate.release();
    };

    let (drained, ()) = futures::future::join(drain_fut, release_fut).await;
    let drained = drained.unwrap();
    assert!(
        plan.peak_live_units().await.unwrap_or(0) > 2,
        "test must admit more live units than decode workers (P = 2)"
    );
    assert_eq!(
        by_id(drained.into_iter().flatten().collect()).unwrap(),
        expected
    );
    assert_released_eventually(&dataset).await;

    // (b) Repeat unthrottled under an even tighter 128 KiB I/O buffer with
    // P = 2 and M = 6 admitted units.
    for _round in 0..3 {
        let ds = open(&dir, Some(64 * 1024 * 1024)).await;
        let mut opts = FilteredReadOptions::basic_full_read(&ds)
            .with_batch_size(64)
            .with_fragment_readahead(FRAGS)
            .with_io_buffer_size(128 * 1024);
        opts.threading_mode = FilteredReadThreadingMode::MultiplePartitions(2);
        let plan = FilteredReadExec::try_new(ds.clone(), opts, None).unwrap();
        let streams: Vec<_> = (0..2)
            .map(|p| plan.execute(p, ctx.clone()).unwrap())
            .collect();
        let drained = within(
            30,
            futures::future::try_join_all(streams.into_iter().map(|s| s.try_collect::<Vec<_>>())),
        )
        .await
        .unwrap();
        assert_eq!(
            by_id(drained.into_iter().flatten().collect()).unwrap(),
            expected
        );
        assert_released_eventually(&ds).await;
    }
}

/// Fixed-width non-blob row-stream reads must NEVER open an untouched
/// Fragment 0 for initial batch-size estimation (both `<= 128` and `> 128`
/// rows, ordered and unordered), while preserving exact parity when Fragment 0
/// is targeted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_fixed_width_skips_untouched_fragment_zero() {
    let dir = TempStrDir::default();
    const FRAGS: u32 = 4;
    const ROWS_PER_FRAG: u32 = 512;
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vec", array::rand_vec::<Float32Type>(128.into()))
        .into_dataset_with_params(
            &dir,
            FragmentCount::from(FRAGS),
            FragmentRowCount::from(ROWS_PER_FRAG),
            Some(WriteParams {
                max_rows_per_file: ROWS_PER_FRAG as usize,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    // Fragment 0 owner case (positive control): exact parity, released
    // reservations, and `IoStats.requests` explicitly observes Fragment 0.
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let frag0_file = dataset.fragments()[0].files[0].path.clone();
    let frag2_file = dataset.fragments()[2].files[0].path.clone();
    let frag2_id = dataset.fragments()[2].id as u64;
    let keys: Vec<u64> = (0..160u64).collect();
    let batch =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(keys)) as ArrayRef)])
            .unwrap();
    let schema = batch.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let (out, frag0_io) = with_io_stats(&dataset, within(30, collect(&plan))).await;
    assert!(
        frag0_io
            .requests
            .iter()
            .any(|req| req.path.filename() == Some(frag0_file.as_str())),
        "positive control failed: reading Fragment 0 must record requests for {frag0_file}, got {:?}",
        frag0_io.requests
    );
    let got_ids: Vec<i32> = out
        .iter()
        .flat_map(|b| {
            b.column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(got_ids, (0..160i32).collect::<Vec<_>>());
    assert_released(&dataset);
    drop(dataset);

    // Keep Fragment 0 present on disk (do NOT delete it, because
    // `initial_fragment_estimate` swallows open errors) and assert via
    // `IoStats.requests` that reading Fragment 2 issues ZERO requests to
    // Fragment 0 while recording real reads on Fragment 2.
    for (count, unordered) in [(64u64, false), (256u64, false), (256u64, true)] {
        let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
        let keys: Vec<u64> = (0..count).map(|off| (frag2_id << 32) | off).collect();
        let batch = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(keys.clone())) as ArrayRef,
        )])
        .unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let (out, io_stats) = with_io_stats(&dataset, within(30, collect(&plan))).await;

        assert!(
            io_stats
                .requests
                .iter()
                .any(|req| req.path.filename() == Some(frag2_file.as_str())),
            "count={count} unordered={unordered}: expected IoStats.requests touching Fragment 2 ({frag2_file}), got {:?}",
            io_stats.requests
        );
        assert!(
            !io_stats
                .requests
                .iter()
                .any(|req| req.path.filename() == Some(frag0_file.as_str())),
            "count={count} unordered={unordered}: untouched Fragment 0 ({frag0_file}) was read! requests={:?}",
            io_stats.requests
        );
        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, count as usize);
        let expected_ids: Vec<i32> = (0..count as i32)
            .map(|off| (2 * ROWS_PER_FRAG as i32) + off)
            .collect();
        let mut got_ids: Vec<i32> = out
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        if unordered {
            got_ids.sort_unstable();
        }
        assert_eq!(got_ids, expected_ids);
        assert_released(&dataset);
    }
}

/// Empty and provably all-dead (all-null or nonexistent-fragment) row-stream
/// inputs must exit immediately with ZERO storage reads (`read_iops == 0`) for
/// both fixed-width and variable-width projections.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_empty_input_zero_storage_reads() {
    for shape in [Shape::Int, Shape::Utf8] {
        let dir = TempStrDir::default();
        write_small(&dir, LanceFileVersion::V2_2, shape, 3, None).await;
        let dataset = open(&dir, Some(64 * 1024 * 1024)).await;

        let nullable_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            ROW_ID,
            DataType::UInt64,
            true,
        )]));
        let empty_batch = RecordBatch::new_empty(nullable_schema.clone());
        let all_null_batch = RecordBatch::try_new(
            nullable_schema.clone(),
            vec![Arc::new(UInt64Array::from(vec![None; 64])) as ArrayRef],
        )
        .unwrap();
        let all_stale_batch = RecordBatch::try_new(
            nullable_schema.clone(),
            vec![Arc::new(UInt64Array::from(
                (0..64u64)
                    .map(|off| Some((99u64 << 32) | off))
                    .collect::<Vec<_>>(),
            )) as ArrayRef],
        )
        .unwrap();
        for (label, batches) in [
            ("zero_batches", vec![]),
            ("empty_batch", vec![empty_batch]),
            ("all_null_batch", vec![all_null_batch]),
            ("all_stale_nonexistent_frag", vec![all_stale_batch]),
        ] {
            let input = MemorySourceConfig::try_new_exec(&[batches], nullable_schema.clone(), None)
                .unwrap();
            let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let (out, io_stats) = with_io_stats(&dataset, within(30, collect(&plan))).await;
            assert_eq!(
                io_stats.read_iops, 0,
                "shape={shape:?} case={label}: dead/empty input issued storage reads: {io_stats:?}"
            );
            assert_eq!(
                io_stats.read_bytes, 0,
                "shape={shape:?} case={label}: dead/empty input read bytes: {io_stats:?}"
            );
            assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
            assert_released(&dataset);
        }
    }
}

/// Helper to build a carried `BinaryArray` input batch with `(ROW_ID, tag, carried)`.
fn make_wide_binary_input_batch(
    keys: &[Option<u64>],
    tags: &[i32],
    bytes_per_row: usize,
) -> RecordBatch {
    let key_arr = Arc::new(UInt64Array::from(keys.to_vec())) as ArrayRef;
    let tag_arr = Arc::new(Int32Array::from(tags.to_vec())) as ArrayRef;
    let mut builder = arrow_array::builder::BinaryBuilder::with_capacity(
        tags.len(),
        tags.len().saturating_mul(bytes_per_row),
    );
    let mut row_buf = vec![0u8; bytes_per_row];
    for &t in tags {
        row_buf.fill((t.unsigned_abs() % 251) as u8);
        if bytes_per_row >= 4 {
            row_buf[..4].copy_from_slice(&t.to_le_bytes());
        }
        builder.append_value(&row_buf);
    }
    let carried_arr = Arc::new(builder.finish()) as ArrayRef;
    RecordBatch::try_from_iter([
        (ROW_ID, key_arr),
        ("tag", tag_arr),
        ("carried_bin", carried_arr),
    ])
    .unwrap()
}

/// Helper to build a carried `List<UInt8>` input batch with `(ROW_ID, tag, carried_list)`.
fn make_wide_list_input_batch(
    keys: &[Option<u64>],
    tags: &[i32],
    bytes_per_row: usize,
) -> RecordBatch {
    let key_arr = Arc::new(UInt64Array::from(keys.to_vec())) as ArrayRef;
    let tag_arr = Arc::new(Int32Array::from(tags.to_vec())) as ArrayRef;
    let mut flat = Vec::with_capacity(tags.len() * bytes_per_row);
    let mut offsets = Vec::with_capacity(tags.len() + 1);
    offsets.push(0i32);
    for &t in tags {
        let fill = (t.unsigned_abs() % 251) as u8;
        let start = flat.len();
        flat.resize(start + bytes_per_row, fill);
        if bytes_per_row >= 4 {
            flat[start..start + 4].copy_from_slice(&t.to_le_bytes());
        }
        offsets.push(flat.len() as i32);
    }
    let values = Arc::new(UInt8Array::from(flat)) as ArrayRef;
    let list_arr = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::UInt8, false)),
        OffsetBuffer::new(offsets.into()),
        values,
        None,
    )) as ArrayRef;
    RecordBatch::try_from_iter([
        (ROW_ID, key_arr),
        ("tag", tag_arr),
        ("carried_list", list_arr),
    ])
    .unwrap()
}

/// Verifies zero-overshoot `take_pending`, ordered zero-copy wide carried
/// slicing before BOTH unique-key and repeated-key filtering, and unordered
/// zero-copy wide carried slicing across uneven batch shapes (`1x8`,
/// `0.5 MiB x 16`, `6+6`, `1+64`, `1 MiB + 256 MiB`) on both fixed-width and
/// variable-width projections.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_wide_carried_uneven_batches_bounded() {
    const LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB -> max_coalesce = 512 KiB
    const MIB: usize = 1024 * 1024;

    for shape in [Shape::Int, Shape::Utf8] {
        let dir = TempStrDir::default();
        write_small(&dir, LanceFileVersion::V2_2, shape, 2, None).await;
        let dataset = open(&dir, Some(LIMIT)).await;

        // Construct one case at a time so total resident test memory stays
        // strictly bounded when executed under `MemoryMax=512M, MemorySwapMax=0`.
        let case_names = [
            "1x8_4mib",
            "0.5mib_x16",
            "6_plus_6",
            "1_plus_64",
            "sub_threshold_256kib_plus_256mib",
            "wide_unique_stale_null",
            "wide_repeated_stale_null",
            "contiguous_256mib_split_16mib",
        ];

        for name in case_names {
            let input_batches: Vec<RecordBatch> = match name {
                "1x8_4mib" => (0..8u64)
                    .map(|i| make_wide_binary_input_batch(&[Some(i)], &[i as i32], 4 * MIB))
                    .collect(),
                "0.5mib_x16" => (0..16u64)
                    .map(|i| make_wide_binary_input_batch(&[Some(i)], &[i as i32], 512 * 1024))
                    .collect(),
                "6_plus_6" => vec![
                    make_wide_binary_input_batch(
                        &(0..6u64).map(Some).collect::<Vec<_>>(),
                        &(0..6i32).collect::<Vec<_>>(),
                        4 * MIB,
                    ),
                    make_wide_binary_input_batch(
                        &(6..12u64).map(Some).collect::<Vec<_>>(),
                        &(6..12i32).collect::<Vec<_>>(),
                        4 * MIB,
                    ),
                ],
                "1_plus_64" => vec![
                    make_wide_binary_input_batch(&[Some(0)], &[0], 4 * MIB),
                    make_wide_binary_input_batch(
                        &(1..65u64).rev().map(Some).collect::<Vec<_>>(),
                        &(1..65i32).rev().collect::<Vec<_>>(),
                        4 * MIB,
                    ),
                ],
                "sub_threshold_256kib_plus_256mib" => {
                    // First batch is genuinely below `max_coalesce_bytes = 512 KiB`
                    // (4 rows * 64 KiB = ~256 KiB including Arrow buffers),
                    // followed by an oversized 64 * 4 MiB = 256 MiB batch that
                    // must NOT be concatenated into the sub-threshold first batch.
                    let first = make_wide_binary_input_batch(
                        &(0..4u64).map(Some).collect::<Vec<_>>(),
                        &(0..4i32).collect::<Vec<_>>(),
                        64 * 1024,
                    );
                    assert!(
                        first.get_array_memory_size() < 512 * 1024,
                        "first batch must be genuinely below 512 KiB max_coalesce_bytes, got {}",
                        first.get_array_memory_size()
                    );
                    let second = make_wide_binary_input_batch(
                        &(4..68u64).rev().map(Some).collect::<Vec<_>>(),
                        &(4..68i32).rev().collect::<Vec<_>>(),
                        4 * MIB,
                    );
                    vec![first, second]
                }
                "wide_unique_stale_null" => vec![make_wide_binary_input_batch(
                    &[
                        Some(999_999),
                        Some(10),
                        Some(11),
                        None,
                        Some(5),
                        Some(999_998),
                        Some(2),
                        Some(3),
                    ],
                    &[100, 10, 11, 101, 5, 102, 2, 3],
                    2 * MIB,
                )],
                "wide_repeated_stale_null" => vec![make_wide_binary_input_batch(
                    &[
                        Some(999_999),
                        Some(7),
                        Some(7),
                        None,
                        Some(4),
                        Some(999_998),
                        Some(7),
                        Some(4),
                    ],
                    &[200, 70, 71, 201, 40, 202, 72, 41],
                    2 * MIB,
                )],
                "contiguous_256mib_split_16mib" => vec![make_wide_binary_input_batch(
                    &(0..64u64).map(Some).collect::<Vec<_>>(),
                    &(0..64i32).collect::<Vec<_>>(),
                    4 * MIB,
                )],
                _ => unreachable!(),
            };
            let schema = input_batches[0].schema();
            // Compute expected (tag, id, first-4-bytes-of-carried) in input order.
            let mut expected_ordered: Vec<(i32, i32)> = Vec::new();
            for b in &input_batches {
                let ks = b
                    .column_by_name(ROW_ID)
                    .unwrap()
                    .as_primitive::<arrow_array::types::UInt64Type>();
                let ts = b.column_by_name("tag").unwrap().as_primitive::<Int32Type>();
                for row in 0..b.num_rows() {
                    if !ks.is_null(row) {
                        let k = ks.value(row);
                        if k < 999_000 {
                            expected_ordered.push((ts.value(row), k as i32));
                        }
                    }
                }
            }

            for unordered in [false, true] {
                let input = MemorySourceConfig::try_new_exec(
                    std::slice::from_ref(&input_batches),
                    schema.clone(),
                    None,
                )
                .unwrap();
                let mut options =
                    FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
                options.unordered_row_stream = unordered;
                if name == "contiguous_256mib_split_16mib" {
                    options =
                        options.with_file_reader_options(lance_file::reader::FileReaderOptions {
                            batch_size_bytes: Some((16 * MIB) as u64),
                            ..Default::default()
                        });
                }
                let plan =
                    FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
                let mut stream = plan.execute(0, context()).unwrap();
                let mut got: Vec<(i32, i32)> = Vec::new();
                let mut batch_row_counts: Vec<usize> = Vec::new();
                while let Some(b) = within(120, stream.try_next()).await.unwrap() {
                    batch_row_counts.push(b.num_rows());
                    if name == "contiguous_256mib_split_16mib" {
                        // Each lazily emitted split chunk must stay <= 2 * batch_size_bytes (32 MiB)
                        // (plus minor non-payload column overhead) rather than emitting all 256 MiB.
                        assert!(
                            b.num_rows() <= 8,
                            "shape={shape:?} unordered={unordered}: split chunk had {} rows (> 8)",
                            b.num_rows()
                        );
                    }
                    let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                    let tags = b.column_by_name("tag").unwrap().as_primitive::<Int32Type>();
                    let carried = b.column_by_name("carried_bin").unwrap().as_binary::<i32>();
                    for row in 0..b.num_rows() {
                        let t = tags.value(row);
                        let id = ids.value(row);
                        let prefix =
                            i32::from_le_bytes(carried.value(row)[..4].try_into().unwrap());
                        assert_eq!(
                            prefix, t,
                            "shape={shape:?} case={name} unordered={unordered}: carried payload misaligned"
                        );
                        got.push((t, id));
                    }
                }
                if name == "sub_threshold_256kib_plus_256mib" && !unordered {
                    assert_eq!(
                        batch_row_counts.first().copied(),
                        Some(4),
                        "shape={shape:?}: sub-threshold 4-row batch must emit separately without concatenating oversized 256 MiB batch (got {batch_row_counts:?})"
                    );
                }
                if unordered {
                    let mut exp_sorted = expected_ordered.clone();
                    exp_sorted.sort_unstable();
                    got.sort_unstable();
                    assert_eq!(
                        got, exp_sorted,
                        "shape={shape:?} case={name} unordered=true parity mismatch"
                    );
                } else {
                    assert_eq!(
                        got, expected_ordered,
                        "shape={shape:?} case={name} unordered=false order/parity mismatch"
                    );
                }
                assert_released(&dataset);
            }
        }
    }
}

/// Gate-1 r6 Mandatory Verification Item #3: Permuted 64-row carried
/// `List<UInt8>` (4 MiB/row = 256 MiB total in one decoded part) must execute
/// without duplicating the 256 MiB carried list in BOTH ordered and unordered
/// modes and BOTH fixed-width and variable-width projections, with exact
/// row-by-row parity and zero leaked reservations (runnable directly inside a
/// `MemoryMax=512M, MemorySwapMax=0` cgroup v2 scope).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_permuted_256mib_list_tight_memory() {
    const TIGHT_LIMIT: u64 = 64 * 1024 * 1024; // unit_bytes = 4 MiB -> max_coalesce = 512 KiB
    const AMPLE_LIMIT: u64 = 4 * 1024 * 1024 * 1024; // unit_bytes = 256 MiB -> max_coalesce = 32 MiB
    const ROWS: usize = 64;
    const ROW_BYTES: usize = 4 * 1024 * 1024; // 256 MiB total carried List<UInt8>

    // Non-monotonic permutation so every adjacent pair is non-contiguous (worst
    // case for `contiguous_ascending_runs` and `take_record_batch` copy check).
    let perm_keys: Vec<Option<u64>> = (0..ROWS as u64)
        .map(|i| Some((i * 17 + 13) % (ROWS as u64)))
        .collect();
    let perm_tags: Vec<i32> = (0..ROWS as i32).map(|i| 1000 + i).collect();

    for shape in [Shape::Int, Shape::Utf8] {
        let dir = TempStrDir::default();
        write_small(&dir, LanceFileVersion::V2_2, shape, 2, None).await;

        let expected_ordered: Vec<(i32, i32)> = perm_keys
            .iter()
            .zip(perm_tags.iter())
            .map(|(k, &t)| (t, k.unwrap() as i32))
            .collect();

        for limit in [TIGHT_LIMIT, AMPLE_LIMIT] {
            let dataset = open(&dir, Some(limit)).await;
            for unordered in [false, true] {
                let batch = make_wide_list_input_batch(&perm_keys, &perm_tags, ROW_BYTES);
                let schema = batch.schema();
                let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
                let mut options =
                    FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
                options.unordered_row_stream = unordered;
                let plan =
                    FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
                let out = within(120, collect(&plan)).await;

                let mut got: Vec<(i32, i32)> = Vec::with_capacity(ROWS);
                for b in &out {
                    let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                    let tags = b.column_by_name("tag").unwrap().as_primitive::<Int32Type>();
                    let list_col = b.column_by_name("carried_list").unwrap().as_list::<i32>();
                    for row in 0..b.num_rows() {
                        let t = tags.value(row);
                        let id = ids.value(row);
                        let slice_arr = list_col.value(row);
                        let bytes = slice_arr
                            .as_primitive::<arrow_array::types::UInt8Type>()
                            .values();
                        assert_eq!(bytes.len(), ROW_BYTES);
                        let prefix = i32::from_le_bytes(bytes[..4].try_into().unwrap());
                        assert_eq!(
                            prefix, t,
                            "shape={shape:?} limit={limit} unordered={unordered}: List<UInt8> payload misaligned"
                        );
                        assert_eq!(bytes[ROW_BYTES - 1], (t.unsigned_abs() % 251) as u8);
                        got.push((t, id));
                    }
                }
                if unordered {
                    let mut exp_sorted = expected_ordered.clone();
                    exp_sorted.sort_unstable();
                    got.sort_unstable();
                    assert_eq!(got, exp_sorted);
                } else {
                    assert_eq!(got, expected_ordered);
                }
                assert_released(&dataset);
            }
        }
    }
}

/// Skewed repeated keys (1 hot key repeated 128x + 32 unique keys) preserve
/// exact multiplicity, order, bounded peak read-budget memory, bounded
/// preparation/storage I/O count (no per-duplicate re-preparation), and zero
/// leaked reservations across fixed-width and variable-width projections and
/// both ordered/unordered modes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_skewed_repeated_keys_preparation_and_budget() {
    const LIMIT: u64 = 16 * 1024 * 1024;
    for shape in [Shape::Int, Shape::Utf8] {
        let dir = TempStrDir::default();
        write_small(&dir, LanceFileVersion::V2_2, shape, 2, None).await;

        let mut keys: Vec<u64> = vec![3; 128];
        keys.extend(0..32u64);
        let expected_ordered: Vec<i32> = keys.iter().map(|&k| k as i32).collect();

        for unordered in [false, true] {
            let dataset = open(&dir, Some(LIMIT)).await;
            let batch = RecordBatch::try_from_iter([(
                ROW_ID,
                Arc::new(UInt64Array::from(keys.clone())) as ArrayRef,
            )])
            .unwrap();
            let schema = batch.schema();
            let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
            let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(64);
            options.unordered_row_stream = unordered;
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let (out, io_stats) = with_io_stats(&dataset, within(30, collect(&plan))).await;

            // Bounded preparation/storage I/O count: 160 keys in a single
            // fragment (128 duplicates of key 3 + 32 unique keys) must stay
            // well below 1 I/O per duplicate key.
            assert!(
                io_stats.read_iops > 0 && io_stats.read_iops <= 16,
                "shape={shape:?} unordered={unordered}: unexpected repeated-key IOPS {}",
                io_stats.read_iops
            );
            // Bounded peak read-budget memory well below LIMIT.
            let peak = dataset
                .session
                .read_budget()
                .unwrap()
                .stats()
                .peak_reserved_bytes;
            assert!(
                peak > 0 && peak <= LIMIT / 2,
                "shape={shape:?} unordered={unordered}: peak reserved bytes {peak} exceeded LIMIT/2 ({})",
                LIMIT / 2
            );
            let mut got: Vec<i32> = out
                .iter()
                .flat_map(|b| {
                    b.column_by_name("id")
                        .unwrap()
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            if unordered {
                let mut exp = expected_ordered.clone();
                exp.sort_unstable();
                got.sort_unstable();
                assert_eq!(got, exp);
            } else {
                assert_eq!(got, expected_ordered);
            }
            assert_released(&dataset);
        }
    }
}

/// All-stale Batch 0 followed by a compressed variable-width live Batch 1 on
/// Fragment 1 must still cap the unmeasured probe, complete cleanly in both
/// ordered and unordered modes, and release all reservations on cancel.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_all_stale_first_batch_followed_by_compressed_live() {
    const LIMIT: u64 = 64 * 1024 * 1024;
    const WIDE_BYTES: usize = 128 * 1024;
    const FRAG1_ROWS: usize = 512;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Binary, false),
    ]));
    let frag0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((0..8i32).collect::<Vec<_>>())),
            Arc::new(BinaryArray::from(vec![b"tiny".as_slice(); 8])),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(frag0)], schema.clone()),
        &dir,
        Some(WriteParams {
            max_rows_per_file: 512,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut rng = rand::rngs::StdRng::seed_from_u64(3040);
    let frag1_vals: Vec<Vec<u8>> = (0..FRAG1_ROWS)
        .map(|_| {
            let mut buf = vec![0u8; WIDE_BYTES];
            rng.fill_bytes(&mut buf[..2048]);
            buf
        })
        .collect();
    let frag1_refs: Vec<&[u8]> = frag1_vals.iter().map(Vec::as_slice).collect();
    let frag1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(
                (1000..(1000 + FRAG1_ROWS as i32)).collect::<Vec<_>>(),
            )),
            Arc::new(BinaryArray::from(frag1_refs)),
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(frag1)], schema),
        &dir,
        Some(WriteParams {
            mode: crate::dataset::WriteMode::Append,
            max_rows_per_file: 512,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let stale_batch = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from(
            (0..FRAG1_ROWS as u64)
                .map(|off| (99u64 << 32) | off)
                .collect::<Vec<_>>(),
        )) as ArrayRef,
    )])
    .unwrap();

    for unordered in [false, true] {
        let dataset = open(&dir, Some(LIMIT)).await;
        let frag1_id = dataset.get_fragments()[1].id() as u64;
        let live_keys: Vec<u64> = (0..FRAG1_ROWS as u64)
            .map(|off| (frag1_id << 32) | off)
            .collect();
        let live_batch = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(live_keys)) as ArrayRef,
        )])
        .unwrap();

        let input = MemorySourceConfig::try_new_exec(
            &[vec![stale_batch.clone(), live_batch]],
            stale_batch.schema(),
            None,
        )
        .unwrap();
        let mut options =
            FilteredReadOptions::basic_full_read(&dataset).with_batch_size(FRAG1_ROWS as u32);
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(120, collect(&plan)).await;
        let non_empty: Vec<&RecordBatch> = out.iter().filter(|b| b.num_rows() > 0).collect();
        assert!(
            !non_empty.is_empty() && non_empty[0].num_rows() <= 128,
            "unordered={unordered}: first live batch after full stale batch decoded {} rows (> PROBE_UNIT_ROWS 128)",
            non_empty.first().map_or(0, |b| b.num_rows())
        );
        let total: usize = non_empty.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, FRAG1_ROWS, "unordered={unordered}");
        let peak = dataset
            .session
            .read_budget()
            .unwrap()
            .stats()
            .peak_reserved_bytes;
        assert!(
            peak < 32 * 1024 * 1024,
            "unordered={unordered}: peak {peak} indicates unmeasured 512-row (64 MiB) burst was not capped to PROBE_UNIT_ROWS"
        );
        assert_released(&dataset);
    }

    // Cancel after first live batch.
    let dataset = open(&dir, Some(LIMIT)).await;
    let frag1_id = dataset.get_fragments()[1].id() as u64;
    let live_keys: Vec<u64> = (0..FRAG1_ROWS as u64)
        .map(|off| (frag1_id << 32) | off)
        .collect();
    let live_batch =
        RecordBatch::try_from_iter([(ROW_ID, Arc::new(UInt64Array::from(live_keys)) as ArrayRef)])
            .unwrap();
    let input = MemorySourceConfig::try_new_exec(
        &[vec![stale_batch, live_batch.clone()]],
        live_batch.schema(),
        None,
    )
    .unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(64);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let mut stream = plan.execute(0, context()).unwrap();
    let first = within(30, stream.try_next()).await.unwrap();
    assert!(first.is_some());
    drop(stream);
    assert_released_eventually(&dataset).await;
}

/// On an SRID-enabled compacted table where `_rowid != _rowaddr`, large
/// variable-width row-stream reads keyed by `ROW_ID` must NOT shift `_rowid`
/// via `RowAddress::from(key).fragment_id()` during `initial_fragment_estimate`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_srid_on_large_varwidth_does_not_shift_rowid() {
    let dir = TempStrDir::default();
    const ROWS_PER_FRAG: usize = 200;
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    for f in 0..3usize {
        let base = (f * ROWS_PER_FRAG) as i32;
        let ids = Arc::new(Int32Array::from_iter_values(
            base..(base + ROWS_PER_FRAG as i32),
        ));
        let texts = Arc::new(StringArray::from(
            (0..ROWS_PER_FRAG)
                .map(|r| format!("srid-row-{}-{}", base + r as i32, "z".repeat(64)))
                .collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, texts]).unwrap();
        let mode = if f == 0 {
            crate::dataset::WriteMode::Create
        } else {
            crate::dataset::WriteMode::Append
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &dir,
            Some(WriteParams {
                mode,
                max_rows_per_file: ROWS_PER_FRAG,
                enable_stable_row_ids: true,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }

    // Delete part of fragment 0 and compact so physical fragment IDs diverge
    // from logical `_rowid` values (e.g., `_rowid` remains 0..599 while
    // fragment IDs become >= 3).
    let mut ds = Dataset::open(&dir).await.unwrap();
    ds.delete("id < 100").await.unwrap();
    compact_files(&mut ds, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(ds.manifest.uses_stable_row_ids());

    // Fetch > 128 actual `_rowid` values from the compacted table.
    let mut scan = ds.scan();
    scan.project(&["id"]).unwrap().with_row_id();
    let all_rows = scan.try_into_batch().await.unwrap();
    let all_row_ids = all_rows
        .column_by_name(ROW_ID)
        .unwrap()
        .as_primitive::<arrow_array::types::UInt64Type>();
    let all_ids = all_rows
        .column_by_name("id")
        .unwrap()
        .as_primitive::<Int32Type>();
    assert!(all_row_ids.len() > 128);
    let selected_row_ids: Vec<u64> = all_row_ids.values()[..256].to_vec();
    let expected_ids: Vec<i32> = all_ids.values()[..256].to_vec();

    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    // After compaction, fragment 0 no longer exists while every SRID key has
    // `(key >> 32) == 0`; erroneously shifting `_rowid` as a physical
    // `RowAddress` would map every key to missing fragment 0 (`ProvablyDead`).
    assert!(
        !dataset.fragments().iter().any(|f| f.id == 0),
        "compacted SRID dataset unexpectedly retained fragment 0"
    );
    assert!(
        selected_row_ids.iter().all(|&k| (k >> 32) == 0),
        "expected logical SRID keys with upper 32 bits == 0"
    );

    let input_batch = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from(selected_row_ids)) as ArrayRef,
    )])
    .unwrap();
    let input_schema = input_batch.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![input_batch]], input_schema, None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let (out, io_stats) = with_io_stats(&dataset, within(30, collect(&plan))).await;
    assert!(
        io_stats.read_iops > 0 && io_stats.read_bytes > 0,
        "expected live compacted fragment storage reads on SRID table, got {io_stats:?}"
    );
    assert!(
        dataset
            .session
            .read_budget()
            .unwrap()
            .stats()
            .peak_reserved_bytes
            > 0
    );
    let got_ids: Vec<i32> = out
        .iter()
        .flat_map(|b| {
            b.column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(got_ids, expected_ids);
    assert_released(&dataset);
}

/// Legacy manifests where `Fragment.physical_rows` is `None` (unknown) must
/// NEVER be classified as `ProvablyDead` or drop valid rows on variable-width
/// row-stream reads in either ordered or unordered mode.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_unknown_physical_rows_preserves_valid_rows() {
    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Utf8, 2, None).await;
    let base_dataset = open(&dir, Some(64 * 1024 * 1024)).await;

    let mut legacy_dataset = (*base_dataset).clone();
    let mut manifest = legacy_dataset.manifest.as_ref().clone();
    let mut fragments = manifest.fragments.as_ref().clone();
    assert_eq!(fragments.len(), 2);
    for frag in &mut fragments {
        frag.physical_rows = None;
    }
    manifest.fragments = Arc::new(fragments);
    legacy_dataset.manifest = Arc::new(manifest);
    let dataset = Arc::new(legacy_dataset);

    let frag0_rows = base_dataset.get_fragments()[0]
        .physical_rows()
        .await
        .unwrap() as i32;
    let frag1_id = dataset.get_fragments()[1].id() as u64;
    let keys: Vec<u64> = (0..160u64).map(|off| (frag1_id << 32) | off).collect();
    let expected_ids: Vec<i32> = (frag0_rows..frag0_rows + 160).collect();

    for unordered in [false, true] {
        let batch = RecordBatch::try_from_iter([(
            ROW_ID,
            Arc::new(UInt64Array::from(keys.clone())) as ArrayRef,
        )])
        .unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset).with_batch_size(512);
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(30, collect(&plan)).await;
        let mut got_ids: Vec<i32> = out
            .iter()
            .flat_map(|b| {
                b.column_by_name("id")
                    .unwrap()
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        if unordered {
            got_ids.sort_unstable();
        }
        assert_eq!(
            got_ids, expected_ids,
            "unordered={unordered}: unknown physical_rows fragment lost valid rows"
        );
        assert_released(&dataset);
    }
}

/// Skewed carried payloads (512 contiguous live keys: 32 leading 8 MiB rows +
/// 480 tiny 64 B rows = ~256 MiB) with `batch_size_bytes = 16 MiB` must bound
/// each deep-copied window BEFORE copying for BOTH flat `Binary` and nested
/// `Struct<List<UInt8>>` in ordered and unordered modes (runnable directly
/// under `MemoryMax=512M, MemorySwapMax=0`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_skewed_carried_split_512m_cgroup() {
    const LIMIT: u64 = 64 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    const TOTAL_ROWS: usize = 512;
    const LEADING_HUGE: usize = 32;
    const HUGE_BYTES: usize = 8 * MIB;
    const TINY_BYTES: usize = 64;
    const SPLIT_BUDGET: u64 = (16 * MIB) as u64;
    const MAX_CHUNK_BYTES: usize = (SPLIT_BUDGET * 2) as usize;

    let dir = TempStrDir::default();
    let ds_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let ds_batch = RecordBatch::try_new(
        ds_schema.clone(),
        vec![Arc::new(Int32Array::from(
            (0..TOTAL_ROWS as i32).collect::<Vec<_>>(),
        ))],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(ds_batch)], ds_schema),
        &dir,
        Some(WriteParams {
            max_rows_per_file: TOTAL_ROWS,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dataset = open(&dir, Some(LIMIT)).await;

    let keys: Vec<u64> = (0..TOTAL_ROWS as u64).collect();
    let tags: Vec<i32> = (0..TOTAL_ROWS as i32).map(|i| 5000 + i).collect();
    let expected_ordered: Vec<(i32, i32)> =
        tags.iter().copied().zip(0..TOTAL_ROWS as i32).collect();

    for kind in ["skewed_binary", "skewed_struct_list"] {
        for unordered in [false, true] {
            let batch = if kind == "skewed_binary" {
                let mut builder = arrow_array::builder::BinaryBuilder::with_capacity(
                    TOTAL_ROWS,
                    LEADING_HUGE * HUGE_BYTES + (TOTAL_ROWS - LEADING_HUGE) * TINY_BYTES,
                );
                let mut huge_buf = vec![0u8; HUGE_BYTES];
                let mut tiny_buf = vec![0u8; TINY_BYTES];
                for (row, &t) in tags.iter().enumerate() {
                    let fill = (t.unsigned_abs() % 251) as u8;
                    if row < LEADING_HUGE {
                        huge_buf.fill(fill);
                        huge_buf[..4].copy_from_slice(&t.to_le_bytes());
                        builder.append_value(&huge_buf);
                    } else {
                        tiny_buf.fill(fill);
                        tiny_buf[..4].copy_from_slice(&t.to_le_bytes());
                        builder.append_value(&tiny_buf);
                    }
                }
                RecordBatch::try_from_iter([
                    (
                        ROW_ID,
                        Arc::new(UInt64Array::from(keys.clone())) as ArrayRef,
                    ),
                    ("tag", Arc::new(Int32Array::from(tags.clone())) as ArrayRef),
                    ("carried", Arc::new(builder.finish()) as ArrayRef),
                ])
                .unwrap()
            } else {
                let total_bytes =
                    LEADING_HUGE * HUGE_BYTES + (TOTAL_ROWS - LEADING_HUGE) * TINY_BYTES;
                let mut flat = Vec::with_capacity(total_bytes);
                let mut offsets = Vec::with_capacity(TOTAL_ROWS + 1);
                offsets.push(0i32);
                for (row, &t) in tags.iter().enumerate() {
                    let fill = (t.unsigned_abs() % 251) as u8;
                    let len = if row < LEADING_HUGE {
                        HUGE_BYTES
                    } else {
                        TINY_BYTES
                    };
                    let start = flat.len();
                    flat.resize(start + len, fill);
                    flat[start..start + 4].copy_from_slice(&t.to_le_bytes());
                    offsets.push(flat.len() as i32);
                }
                let list_field = Arc::new(Field::new(
                    "bytes",
                    DataType::List(Arc::new(Field::new("item", DataType::UInt8, false))),
                    false,
                ));
                let list_arr = Arc::new(ListArray::new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    OffsetBuffer::new(offsets.into()),
                    Arc::new(UInt8Array::from(flat)) as ArrayRef,
                    None,
                )) as ArrayRef;
                let struct_arr =
                    Arc::new(arrow_array::StructArray::from(vec![(list_field, list_arr)]))
                        as ArrayRef;
                RecordBatch::try_from_iter([
                    (
                        ROW_ID,
                        Arc::new(UInt64Array::from(keys.clone())) as ArrayRef,
                    ),
                    ("tag", Arc::new(Int32Array::from(tags.clone())) as ArrayRef),
                    ("carried", struct_arr),
                ])
                .unwrap()
            };

            let schema = batch.schema();
            let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
            let mut options = FilteredReadOptions::basic_full_read(&dataset)
                .with_batch_size(TOTAL_ROWS as u32)
                .with_file_reader_options(lance_file::reader::FileReaderOptions {
                    batch_size_bytes: Some(SPLIT_BUDGET),
                    ..Default::default()
                });
            options.unordered_row_stream = unordered;
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let mut stream = plan.execute(0, context()).unwrap();
            let mut got: Vec<(i32, i32)> = Vec::with_capacity(TOTAL_ROWS);
            let mut chunk_count = 0usize;
            while let Some(b) = within(120, stream.try_next()).await.unwrap() {
                chunk_count += 1;
                assert!(
                    b.get_array_memory_size() <= MAX_CHUNK_BYTES,
                    "kind={kind} unordered={unordered}: chunk exceeded 32 MiB budget: {} bytes ({} rows)",
                    b.get_array_memory_size(),
                    b.num_rows()
                );
                let ids = b.column_by_name("id").unwrap().as_primitive::<Int32Type>();
                let out_tags = b.column_by_name("tag").unwrap().as_primitive::<Int32Type>();
                for row in 0..b.num_rows() {
                    let id = ids.value(row);
                    let t = out_tags.value(row);
                    let expected_len = if (id as usize) < LEADING_HUGE {
                        HUGE_BYTES
                    } else {
                        TINY_BYTES
                    };
                    let bytes: &[u8] = if kind == "skewed_binary" {
                        b.column_by_name("carried")
                            .unwrap()
                            .as_binary::<i32>()
                            .value(row)
                    } else {
                        let st = b.column_by_name("carried").unwrap().as_struct();
                        let list = st.column(0).as_list::<i32>();
                        let vals = list.value(row);
                        let slice = vals
                            .as_primitive::<arrow_array::types::UInt8Type>()
                            .values();
                        assert_eq!(slice.len(), expected_len);
                        let prefix = i32::from_le_bytes(slice[..4].try_into().unwrap());
                        assert_eq!(prefix, t);
                        assert_eq!(slice[expected_len - 1], (t.unsigned_abs() % 251) as u8);
                        got.push((t, id));
                        continue;
                    };
                    assert_eq!(bytes.len(), expected_len);
                    let prefix = i32::from_le_bytes(bytes[..4].try_into().unwrap());
                    assert_eq!(prefix, t);
                    assert_eq!(bytes[expected_len - 1], (t.unsigned_abs() % 251) as u8);
                    got.push((t, id));
                }
            }
            assert!(
                chunk_count >= 9,
                "kind={kind} unordered={unordered}: expected >= 9 chunks for 256 MiB / 32 MiB split, got {chunk_count}"
            );
            if unordered {
                let mut exp_sorted = expected_ordered.clone();
                exp_sorted.sort_unstable();
                got.sort_unstable();
                assert_eq!(got, exp_sorted);
            } else {
                assert_eq!(got, expected_ordered);
            }
            assert_released(&dataset);
        }
    }
}

/// An indivisible single-row batch carrying a 256 MiB `Binary` payload with
/// `batch_size_bytes = 16 MiB` must pass through without deep-copying (avoiding
/// a 512 MiB duplication OOM under `MemoryMax=512M, MemorySwapMax=0`) across
/// both ordered and unordered modes while preserving payload parity and
/// releasing all read-budget reservations.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_indivisible_256mib_single_row_512m_cgroup() {
    const LIMIT: u64 = 64 * 1024 * 1024;
    const ROW_BYTES: usize = 256 * 1024 * 1024;
    const BATCH_BYTES: u64 = 16 * 1024 * 1024;

    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    for unordered in [false, true] {
        let key_arr = Arc::new(UInt64Array::from(vec![Some(7u64)])) as ArrayRef;
        let tag_arr = Arc::new(Int32Array::from(vec![42i32])) as ArrayRef;
        let mut payload = vec![0x5Au8; ROW_BYTES];
        payload[..4].copy_from_slice(&42i32.to_le_bytes());
        payload[ROW_BYTES - 1] = 0xA5;
        let bin_arr = Arc::new(BinaryArray::new(
            OffsetBuffer::new(vec![0i32, ROW_BYTES as i32].into()),
            arrow_buffer::Buffer::from_vec(payload),
            None,
        )) as ArrayRef;

        let batch = RecordBatch::try_from_iter([
            (ROW_ID, key_arr),
            ("tag", tag_arr),
            ("carried_bin", bin_arr),
        ])
        .unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(64)
            .with_file_reader_options(lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(BATCH_BYTES),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(120, collect(&plan)).await;

        assert_eq!(out.len(), 1, "unordered={unordered}");
        assert_eq!(out[0].num_rows(), 1, "unordered={unordered}");
        assert_eq!(
            out[0]
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            7
        );
        assert_eq!(
            out[0]
                .column_by_name("tag")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            42
        );
        let bytes = out[0]
            .column_by_name("carried_bin")
            .unwrap()
            .as_binary::<i32>()
            .value(0);
        assert_eq!(bytes.len(), ROW_BYTES);
        assert_eq!(i32::from_le_bytes(bytes[..4].try_into().unwrap()), 42);
        assert_eq!(bytes[ROW_BYTES - 1], 0xA5);
        drop(out);
        assert_released(&dataset);
    }
}

/// Shared dictionary values (e.g., a single 256 MiB dictionary entry referenced
/// by multiple live rows) MUST NOT be deep-copied by `split_materialized_batch_stream`
/// under `batch_size_bytes = 16 MiB` and `MemoryMax=512M, MemorySwapMax=0`:
/// - Pure shared-dict batch (2 rows sharing 256 MiB value) passes through with
///   zero copy and identical dictionary value buffer pointer.
/// - Mixed batch (64 rows sharing 256 MiB dict value + 64 MiB skewed Binary)
///   lazily splits the Binary column while keeping the 256 MiB dictionary
///   value buffer pointer shared across every emitted chunk.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_shared_dict_256mib_512m_cgroup() {
    use arrow_array::DictionaryArray;

    const LIMIT: u64 = 64 * 1024 * 1024;
    const DICT_VAL_BYTES: usize = 256 * 1024 * 1024;
    const BATCH_BYTES: u64 = 16 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;

    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    let mut dict_payload = vec![0x3Cu8; DICT_VAL_BYTES];
    dict_payload[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    dict_payload[DICT_VAL_BYTES - 1] = 0xC3;
    let dict_values: ArrayRef = Arc::new(BinaryArray::new(
        OffsetBuffer::new(vec![0i32, DICT_VAL_BYTES as i32].into()),
        arrow_buffer::Buffer::from_vec(dict_payload),
        None,
    ));
    let dict_values_ptr = dict_values.to_data().buffers()[1].as_ptr() as usize;

    // Subcase A: 2 live rows carrying the same 256 MiB dictionary value.
    for unordered in [false, true] {
        let keys_col = Arc::new(UInt64Array::from(vec![Some(1u64), Some(2u64)])) as ArrayRef;
        let dict_col: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0i32, 0i32]),
                dict_values.clone(),
            )
            .unwrap(),
        );
        let batch =
            RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_dict", dict_col)]).unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(64)
            .with_file_reader_options(lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(BATCH_BYTES),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(120, collect(&plan)).await;

        let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 2, "subcase A unordered={unordered}");
        for chunk in &out {
            let out_dict = chunk
                .column_by_name("carried_dict")
                .unwrap()
                .as_dictionary::<Int32Type>();
            let out_ptr = out_dict.values().to_data().buffers()[1].as_ptr() as usize;
            assert_eq!(
                out_ptr, dict_values_ptr,
                "subcase A unordered={unordered}: shared 256 MiB dictionary values buffer was copied!"
            );
            let out_vals = out_dict.values().as_binary::<i32>();
            for r in 0..chunk.num_rows() {
                let bytes = out_vals.value(out_dict.keys().value(r) as usize);
                assert_eq!(bytes.len(), DICT_VAL_BYTES);
                assert_eq!(
                    u32::from_le_bytes(bytes[..4].try_into().unwrap()),
                    0x1234_5678
                );
                assert_eq!(bytes[DICT_VAL_BYTES - 1], 0xC3);
            }
        }
        drop(out);
        assert_released(&dataset);
    }

    // Subcase B: 64 rows sharing the 256 MiB dictionary value PLUS a skewed
    // 64 MiB Binary column (8 leading 8 MiB rows + 56 tiny 64 B rows).
    const ROWS: usize = 64;
    const HUGE_ROWS: usize = 8;
    const HUGE_BYTES: usize = 8 * MIB;
    const TINY_BYTES: usize = 64;
    for unordered in [false, true] {
        let row_keys: Vec<Option<u64>> = (0..ROWS as u64).map(Some).collect();
        let keys_col = Arc::new(UInt64Array::from(row_keys)) as ArrayRef;
        let dict_col: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![0i32; ROWS]),
                dict_values.clone(),
            )
            .unwrap(),
        );
        let mut bin_builder = arrow_array::builder::BinaryBuilder::with_capacity(
            ROWS,
            HUGE_ROWS * HUGE_BYTES + (ROWS - HUGE_ROWS) * TINY_BYTES,
        );
        for i in 0..ROWS {
            let len = if i < HUGE_ROWS {
                HUGE_BYTES
            } else {
                TINY_BYTES
            };
            let mut buf = vec![(i % 251) as u8; len];
            buf[..4].copy_from_slice(&(i as i32).to_le_bytes());
            bin_builder.append_value(&buf);
        }
        let bin_col: ArrayRef = Arc::new(bin_builder.finish());
        let batch = RecordBatch::try_from_iter([
            (ROW_ID, keys_col),
            ("carried_dict", dict_col),
            ("carried_bin", bin_col),
        ])
        .unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(ROWS as u32)
            .with_file_reader_options(lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(BATCH_BYTES),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let mut stream = plan.execute(0, context()).unwrap();
        let mut got_ids = Vec::with_capacity(ROWS);
        let mut chunks = 0usize;
        while let Some(chunk) = within(120, stream.try_next()).await.unwrap() {
            chunks += 1;
            let out_dict = chunk
                .column_by_name("carried_dict")
                .unwrap()
                .as_dictionary::<Int32Type>();
            let out_ptr = out_dict.values().to_data().buffers()[1].as_ptr() as usize;
            assert_eq!(
                out_ptr, dict_values_ptr,
                "subcase B unordered={unordered}: mixed split copied shared 256 MiB dictionary values!"
            );
            let out_bin = chunk
                .column_by_name("carried_bin")
                .unwrap()
                .as_binary::<i32>();
            let ids = chunk
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>();
            for r in 0..chunk.num_rows() {
                let id = ids.value(r);
                let expected_len = if (id as usize) < HUGE_ROWS {
                    HUGE_BYTES
                } else {
                    TINY_BYTES
                };
                let b = out_bin.value(r);
                assert_eq!(b.len(), expected_len);
                assert_eq!(i32::from_le_bytes(b[..4].try_into().unwrap()), id);
                got_ids.push(id);
            }
        }
        assert!(
            chunks >= 3,
            "subcase B unordered={unordered}: expected >= 3 split chunks for 64 MiB Binary / 32 MiB cap, got {chunks}"
        );
        if unordered {
            got_ids.sort_unstable();
        }
        assert_eq!(got_ids, (0..ROWS as i32).collect::<Vec<_>>());
        drop(stream);
        assert_released(&dataset);
    }

    // Subcase C: Sliced-parent oversized dictionary values (`[256 MiB, 64 B].slice(0, 1)`
    // and `[64 B, 256 MiB].slice(1, 1)`) where reclaimable bytes are only 64 B:
    // must STILL share the 256 MiB buffer zero-copy under both execution modes.
    drop(dict_values);
    for (label, big_first) in [("head_slice", true), ("tail_slice", false)] {
        let mut raw = vec![0x6Du8; DICT_VAL_BYTES + 64];
        let (offsets, slice_offset) = if big_first {
            raw[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            (
                vec![0i32, DICT_VAL_BYTES as i32, (DICT_VAL_BYTES + 64) as i32],
                0usize,
            )
        } else {
            raw[64..68].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            (vec![0i32, 64i32, (DICT_VAL_BYTES + 64) as i32], 1usize)
        };
        let parent: ArrayRef = Arc::new(BinaryArray::new(
            OffsetBuffer::new(offsets.into()),
            arrow_buffer::Buffer::from_vec(raw),
            None,
        ));
        let parent_ptr = parent.to_data().buffers()[1].as_ptr() as usize;
        let sliced_vals = parent.slice(slice_offset, 1);

        for unordered in [false, true] {
            let keys_col = Arc::new(UInt64Array::from(vec![Some(1u64), Some(2u64)])) as ArrayRef;
            let dict_col: ArrayRef = Arc::new(
                DictionaryArray::<Int32Type>::try_new(
                    Int32Array::from(vec![0i32, 0i32]),
                    sliced_vals.clone(),
                )
                .unwrap(),
            );
            let batch =
                RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_dict", dict_col)])
                    .unwrap();
            let schema = batch.schema();
            let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
            let mut options = FilteredReadOptions::basic_full_read(&dataset)
                .with_batch_size(64)
                .with_file_reader_options(lance_file::reader::FileReaderOptions {
                    batch_size_bytes: Some(BATCH_BYTES),
                    ..Default::default()
                });
            options.unordered_row_stream = unordered;
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let out = within(120, collect(&plan)).await;
            let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total_rows, 2, "subcase C {label} unordered={unordered}");
            for chunk in &out {
                let out_dict = chunk
                    .column_by_name("carried_dict")
                    .unwrap()
                    .as_dictionary::<Int32Type>();
                assert_eq!(
                    out_dict.values().to_data().buffers()[1].as_ptr() as usize,
                    parent_ptr,
                    "subcase C {label} unordered={unordered}: sliced-parent 256 MiB dict was copied!"
                );
                let vals = out_dict.values().as_binary::<i32>();
                for r in 0..chunk.num_rows() {
                    let bytes = vals.value(out_dict.keys().value(r) as usize);
                    assert_eq!(bytes.len(), DICT_VAL_BYTES);
                    assert_eq!(
                        u32::from_le_bytes(bytes[..4].try_into().unwrap()),
                        0xDEAD_BEEF
                    );
                }
            }
            drop(out);
            assert_released(&dataset);
        }
    }

    // Subcase D (multi-entry shared dictionary collected into Vec<RecordBatch>):
    // 64 rows cycling across 8 shared 32 MiB dictionary values (= 256 MiB total)
    // under `batch_size_bytes = 16 MiB` (`max_bytes = 32 MiB`) and
    // `MemoryMax=512M, MemorySwapMax=0`. Per-row dictionary compaction would
    // allocate 64 * 32 MiB = 2 GiB on collect and OOM; sharing the dictionary
    // values buffer zero-copy keeps total collected memory at 1x (256 MiB).
    const MULTI_ENTRIES: usize = 8;
    const ENTRY_BYTES: usize = 32 * MIB;
    const MULTI_ROWS: usize = 64;
    let mut multi_raw = vec![0x4Au8; MULTI_ENTRIES * ENTRY_BYTES];
    let mut multi_offsets = Vec::with_capacity(MULTI_ENTRIES + 1);
    multi_offsets.push(0i32);
    for e in 0..MULTI_ENTRIES {
        let start = e * ENTRY_BYTES;
        multi_raw[start..start + 4].copy_from_slice(&(e as u32).to_le_bytes());
        multi_raw[start + ENTRY_BYTES - 1] = (0xE0 + e) as u8;
        multi_offsets.push(((e + 1) * ENTRY_BYTES) as i32);
    }
    let multi_vals: ArrayRef = Arc::new(BinaryArray::new(
        OffsetBuffer::new(multi_offsets.into()),
        arrow_buffer::Buffer::from_vec(multi_raw),
        None,
    ));
    let multi_vals_ptr = multi_vals.to_data().buffers()[1].as_ptr() as usize;

    for unordered in [false, true] {
        let row_keys: Vec<Option<u64>> = (0..MULTI_ROWS as u64).map(Some).collect();
        let keys_col = Arc::new(UInt64Array::from(row_keys)) as ArrayRef;
        let dict_keys =
            Int32Array::from_iter_values((0..MULTI_ROWS).map(|r| (r % MULTI_ENTRIES) as i32));
        let dict_col: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, multi_vals.clone()).unwrap());
        let batch =
            RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_dict", dict_col)]).unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(MULTI_ROWS as u32)
            .with_file_reader_options(lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(BATCH_BYTES),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(120, collect(&plan)).await;

        let mut got_ids = Vec::with_capacity(MULTI_ROWS);
        for chunk in &out {
            let out_dict = chunk
                .column_by_name("carried_dict")
                .unwrap()
                .as_dictionary::<Int32Type>();
            assert_eq!(
                out_dict.values().to_data().buffers()[1].as_ptr() as usize,
                multi_vals_ptr,
                "subcase D unordered={unordered}: 8x32 MiB shared dictionary values were copied!"
            );
            let out_vals = out_dict.values().as_binary::<i32>();
            let ids = chunk
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>();
            for r in 0..chunk.num_rows() {
                let id = ids.value(r);
                let expected_entry = (id as usize) % MULTI_ENTRIES;
                let k = out_dict.keys().value(r) as usize;
                assert_eq!(k, expected_entry);
                let bytes = out_vals.value(k);
                assert_eq!(bytes.len(), ENTRY_BYTES);
                assert_eq!(
                    u32::from_le_bytes(bytes[..4].try_into().unwrap()),
                    expected_entry as u32
                );
                assert_eq!(bytes[ENTRY_BYTES - 1], (0xE0 + expected_entry) as u8);
                got_ids.push(id);
            }
        }
        if unordered {
            got_ids.sort_unstable();
        }
        assert_eq!(got_ids, (0..MULTI_ROWS as i32).collect::<Vec<_>>());
        drop(out);
        assert_released(&dataset);
    }

    // Subcase E (mixed nested Struct<8x32 MiB Dict, 64 MiB skewed Binary>,
    // collected into Vec<RecordBatch>): Binary MUST split into <= 32 MiB chunks
    // while every chunk shares the exact original 8x32 MiB dictionary buffer.
    for unordered in [false, true] {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        let row_keys: Vec<Option<u64>> = (0..MULTI_ROWS as u64).map(Some).collect();
        let keys_col = Arc::new(UInt64Array::from(row_keys)) as ArrayRef;
        let dict_keys =
            Int32Array::from_iter_values((0..MULTI_ROWS).map(|r| (r % MULTI_ENTRIES) as i32));
        let dict_col: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, multi_vals.clone()).unwrap());
        let mut bin_builder = arrow_array::builder::BinaryBuilder::with_capacity(
            MULTI_ROWS,
            HUGE_ROWS * HUGE_BYTES + (MULTI_ROWS - HUGE_ROWS) * TINY_BYTES,
        );
        for i in 0..MULTI_ROWS {
            let len = if i < HUGE_ROWS {
                HUGE_BYTES
            } else {
                TINY_BYTES
            };
            let mut buf = vec![(i % 251) as u8; len];
            buf[..4].copy_from_slice(&(i as i32).to_le_bytes());
            bin_builder.append_value(&buf);
        }
        let bin_col: ArrayRef = Arc::new(bin_builder.finish());
        let struct_col: ArrayRef = Arc::new(StructArray::new(
            Fields::from(vec![
                Field::new("shared_dict", dict_col.data_type().clone(), false),
                Field::new("payload", DataType::Binary, false),
            ]),
            vec![dict_col, bin_col],
            None,
        ));
        let batch =
            RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_nested", struct_col)])
                .unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(MULTI_ROWS as u32)
            .with_file_reader_options(lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(BATCH_BYTES),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(120, collect(&plan)).await;

        assert!(
            out.len() >= 3,
            "subcase E unordered={unordered}: expected >= 3 split chunks for 64 MiB Binary / 32 MiB cap, got {}",
            out.len()
        );
        let mut got_ids = Vec::with_capacity(MULTI_ROWS);
        for chunk in &out {
            let st = chunk.column_by_name("carried_nested").unwrap().as_struct();
            let bin_bytes = st.column(1).get_array_memory_size();
            assert!(
                chunk.num_rows() == 1 || bin_bytes <= (BATCH_BYTES as usize) * 2,
                "subcase E unordered={unordered}: binary payload bytes {bin_bytes} exceeded 32 MiB cap"
            );
            let out_dict = st.column(0).as_dictionary::<Int32Type>();
            assert_eq!(
                out_dict.values().to_data().buffers()[1].as_ptr() as usize,
                multi_vals_ptr,
                "subcase E unordered={unordered}: mixed nested split copied 8x32 MiB shared dictionary!"
            );
            let out_vals = out_dict.values().as_binary::<i32>();
            let out_bin = st.column(1).as_binary::<i32>();
            let ids = chunk
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>();
            for r in 0..chunk.num_rows() {
                let id = ids.value(r);
                let expected_entry = (id as usize) % MULTI_ENTRIES;
                let k = out_dict.keys().value(r) as usize;
                assert_eq!(k, expected_entry);
                let dbytes = out_vals.value(k);
                assert_eq!(dbytes.len(), ENTRY_BYTES);
                assert_eq!(
                    u32::from_le_bytes(dbytes[..4].try_into().unwrap()),
                    expected_entry as u32
                );
                let b = out_bin.value(r);
                let expected_len = if (id as usize) < HUGE_ROWS {
                    HUGE_BYTES
                } else {
                    TINY_BYTES
                };
                assert_eq!(b.len(), expected_len);
                assert_eq!(i32::from_le_bytes(b[..4].try_into().unwrap()), id);
                got_ids.push(id);
            }
        }
        if unordered {
            got_ids.sort_unstable();
        }
        assert_eq!(got_ids, (0..MULTI_ROWS as i32).collect::<Vec<_>>());
        drop(out);
        assert_released(&dataset);
    }
}

/// An indivisible 256 MiB row inside a multi-row carried batch (`[256 MiB, 64 B]`
/// and `[64 B, 256 MiB]`) under `batch_size_bytes = 16 MiB` and
/// `MemoryMax=512M, MemorySwapMax=0` MUST pass the 256 MiB row through zero-copy
/// without 512 MiB duplication while compacting the companion 64 B row to drop
/// the 256 MiB parent buffer, across BOTH execution modes and BOTH row orders.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_indivisible_oversized_row_in_multi_row_batch_512m_cgroup() {
    const LIMIT: u64 = 64 * 1024 * 1024;
    const HUGE_BYTES: usize = 256 * 1024 * 1024;
    const SMALL_BYTES: usize = 64;
    const BATCH_BYTES: u64 = 16 * 1024 * 1024;

    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    for (label, big_first) in [("big_then_small", true), ("small_then_big", false)] {
        for unordered in [false, true] {
            let mut raw = vec![0x5Bu8; HUGE_BYTES + SMALL_BYTES];
            let offsets = if big_first {
                raw[..4].copy_from_slice(&1001i32.to_le_bytes());
                raw[HUGE_BYTES..HUGE_BYTES + 4].copy_from_slice(&2002i32.to_le_bytes());
                vec![0i32, HUGE_BYTES as i32, (HUGE_BYTES + SMALL_BYTES) as i32]
            } else {
                raw[..4].copy_from_slice(&2002i32.to_le_bytes());
                raw[SMALL_BYTES..SMALL_BYTES + 4].copy_from_slice(&1001i32.to_le_bytes());
                vec![0i32, SMALL_BYTES as i32, (HUGE_BYTES + SMALL_BYTES) as i32]
            };
            let bin_col: ArrayRef = Arc::new(BinaryArray::new(
                OffsetBuffer::new(offsets.into()),
                arrow_buffer::Buffer::from_vec(raw),
                None,
            ));
            let src_ptr = bin_col.to_data().buffers()[1].as_ptr() as usize;
            let keys_col = Arc::new(UInt64Array::from(vec![Some(1u64), Some(2u64)])) as ArrayRef;
            let batch =
                RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_bin", bin_col)]).unwrap();
            let schema = batch.schema();
            let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
            let mut options = FilteredReadOptions::basic_full_read(&dataset)
                .with_batch_size(64)
                .with_file_reader_options(lance_file::reader::FileReaderOptions {
                    batch_size_bytes: Some(BATCH_BYTES),
                    ..Default::default()
                });
            options.unordered_row_stream = unordered;
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let mut stream = plan.execute(0, context()).unwrap();
            let mut saw_big = false;
            let mut saw_small = false;
            while let Some(chunk) = within(120, stream.try_next()).await.unwrap() {
                assert_eq!(chunk.num_rows(), 1, "{label} unordered={unordered}");
                let b_col = chunk.column_by_name("carried_bin").unwrap();
                let bytes = b_col.as_binary::<i32>().value(0);
                if bytes.len() == HUGE_BYTES {
                    saw_big = true;
                    assert_eq!(i32::from_le_bytes(bytes[..4].try_into().unwrap()), 1001);
                    assert_eq!(
                        b_col.to_data().buffers()[1].as_ptr() as usize,
                        src_ptr,
                        "{label} unordered={unordered}: 256 MiB row in multi-row batch was copied!"
                    );
                } else {
                    saw_small = true;
                    assert_eq!(bytes.len(), SMALL_BYTES);
                    assert_eq!(i32::from_le_bytes(bytes[..4].try_into().unwrap()), 2002);
                    assert!(
                        chunk.get_array_memory_size() <= (BATCH_BYTES as usize) * 2,
                        "{label} unordered={unordered}: 64 B companion row pinned 256 MiB parent: {}",
                        chunk.get_array_memory_size()
                    );
                }
            }
            assert!(saw_big && saw_small, "{label} unordered={unordered}");
            drop(stream);
            assert_released(&dataset);
        }
    }
}

/// Nested `Struct<Dictionary, Binary>` with skewed payloads (512 rows: 32 leading
/// 8 MiB rows + 480 tiny 64 B rows = 256 MiB) MUST stay bounded under
/// `batch_size_bytes = 16 MiB` and `MemoryMax=512M, MemorySwapMax=0` for BOTH
/// small dictionaries and large shared compact dictionaries (zero OOM, zero
/// swap, exact parity, and zero-copy dictionary buffer sharing when unshrinkable).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_nested_struct_dict_skewed_512m_cgroup() {
    use arrow_array::{DictionaryArray, StringArray, StructArray};
    use arrow_schema::Fields;

    const LIMIT: u64 = 64 * 1024 * 1024;
    const BATCH_BYTES: u64 = 16 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    const ROWS: usize = 512;
    const HUGE_ROWS: usize = 32;
    const HUGE_BYTES: usize = 8 * MIB;
    const TINY_BYTES: usize = 64;

    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 8, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    // Subcase A: small 4-entry dictionary + 256 MiB skewed Binary inside Struct.
    for unordered in [false, true] {
        let row_keys: Vec<Option<u64>> = (0..ROWS as u64).map(Some).collect();
        let keys_col = Arc::new(UInt64Array::from(row_keys)) as ArrayRef;
        let dict_vals: ArrayRef = Arc::new(StringArray::from(vec!["d0", "d1", "d2", "d3"]));
        let dict_keys = Int32Array::from_iter_values((0..ROWS).map(|i| (i % 4) as i32));
        let dict_col: ArrayRef =
            Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, dict_vals).unwrap());
        let mut bin_builder = arrow_array::builder::BinaryBuilder::with_capacity(
            ROWS,
            HUGE_ROWS * HUGE_BYTES + (ROWS - HUGE_ROWS) * TINY_BYTES,
        );
        for i in 0..ROWS {
            let len = if i < HUGE_ROWS {
                HUGE_BYTES
            } else {
                TINY_BYTES
            };
            let mut buf = vec![(i % 251) as u8; len];
            buf[..4].copy_from_slice(&(i as i32).to_le_bytes());
            bin_builder.append_value(&buf);
        }
        let bin_col: ArrayRef = Arc::new(bin_builder.finish());
        let struct_col: ArrayRef = Arc::new(StructArray::new(
            Fields::from(vec![
                Field::new("tag", dict_col.data_type().clone(), false),
                Field::new("payload", DataType::Binary, false),
            ]),
            vec![dict_col, bin_col],
            None,
        ));
        let batch =
            RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_nested", struct_col)])
                .unwrap();
        let schema = batch.schema();
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(ROWS as u32)
            .with_file_reader_options(lance_file::reader::FileReaderOptions {
                batch_size_bytes: Some(BATCH_BYTES),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let mut stream = plan.execute(0, context()).unwrap();
        let mut got_ids = Vec::with_capacity(ROWS);
        let mut chunks = 0usize;
        while let Some(chunk) = within(120, stream.try_next()).await.unwrap() {
            chunks += 1;
            assert!(
                chunk.num_rows() == 1
                    || chunk.get_array_memory_size() <= (BATCH_BYTES as usize) * 2,
                "nested skewed subcase A unordered={unordered}: chunk exceeded 32 MiB cap: {}",
                chunk.get_array_memory_size()
            );
            let st = chunk.column_by_name("carried_nested").unwrap().as_struct();
            let d = st.column(0).as_dictionary::<Int32Type>();
            let d_vals = d.values().as_string::<i32>();
            let bin = st.column(1).as_binary::<i32>();
            let ids = chunk
                .column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>();
            for r in 0..chunk.num_rows() {
                let id = ids.value(r);
                let expected_tag = format!("d{}", (id as usize) % 4);
                assert_eq!(d_vals.value(d.keys().value(r) as usize), expected_tag);
                let expected_len = if (id as usize) < HUGE_ROWS {
                    HUGE_BYTES
                } else {
                    TINY_BYTES
                };
                let b = bin.value(r);
                assert_eq!(b.len(), expected_len);
                assert_eq!(i32::from_le_bytes(b[..4].try_into().unwrap()), id);
                got_ids.push(id);
            }
        }
        assert!(
            chunks >= 8,
            "nested skewed subcase A unordered={unordered}: expected >= 8 chunks, got {chunks}"
        );
        if unordered {
            got_ids.sort_unstable();
        }
        assert_eq!(got_ids, (0..ROWS as i32).collect::<Vec<_>>());
        drop(stream);
        assert_released(&dataset);
    }

    // Subcase B: 128 MiB compact shared dictionary + 256 MiB skewed Binary
    // inside Struct (= 384 MiB source in a 512 MiB no-swap cgroup).
    const SHARED_DICT_BYTES: usize = 128 * MIB;
    let mut dict_payload = vec![0x7Eu8; SHARED_DICT_BYTES];
    dict_payload[..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    let shared_dict_vals: ArrayRef = Arc::new(BinaryArray::new(
        OffsetBuffer::new(vec![0i32, SHARED_DICT_BYTES as i32].into()),
        arrow_buffer::Buffer::from_vec(dict_payload),
        None,
    ));
    let shared_dict_ptr = shared_dict_vals.to_data().buffers()[1].as_ptr() as usize;

    let row_keys: Vec<Option<u64>> = (0..ROWS as u64).map(Some).collect();
    let keys_col = Arc::new(UInt64Array::from(row_keys)) as ArrayRef;
    let dict_col: ArrayRef = Arc::new(
        DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0i32; ROWS]),
            shared_dict_vals.clone(),
        )
        .unwrap(),
    );
    let mut bin_builder = arrow_array::builder::BinaryBuilder::with_capacity(
        ROWS,
        HUGE_ROWS * HUGE_BYTES + (ROWS - HUGE_ROWS) * TINY_BYTES,
    );
    for i in 0..ROWS {
        let len = if i < HUGE_ROWS {
            HUGE_BYTES
        } else {
            TINY_BYTES
        };
        let mut buf = vec![(i % 251) as u8; len];
        buf[..4].copy_from_slice(&(i as i32).to_le_bytes());
        bin_builder.append_value(&buf);
    }
    let bin_col: ArrayRef = Arc::new(bin_builder.finish());
    let struct_col: ArrayRef = Arc::new(StructArray::new(
        Fields::from(vec![
            Field::new("shared_dict", dict_col.data_type().clone(), false),
            Field::new("payload", DataType::Binary, false),
        ]),
        vec![dict_col, bin_col],
        None,
    ));
    let batch =
        RecordBatch::try_from_iter([(ROW_ID, keys_col), ("carried_nested", struct_col)]).unwrap();
    let schema = batch.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(ROWS as u32)
        .with_file_reader_options(lance_file::reader::FileReaderOptions {
            batch_size_bytes: Some(BATCH_BYTES),
            ..Default::default()
        });
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let mut stream = plan.execute(0, context()).unwrap();
    let mut got_ids = Vec::with_capacity(ROWS);
    while let Some(chunk) = within(120, stream.try_next()).await.unwrap() {
        let st = chunk.column_by_name("carried_nested").unwrap().as_struct();
        let d = st.column(0).as_dictionary::<Int32Type>();
        assert_eq!(
            d.values().to_data().buffers()[1].as_ptr() as usize,
            shared_dict_ptr,
            "nested skewed subcase B: shared 128 MiB dictionary buffer was copied!"
        );
        let bin = st.column(1).as_binary::<i32>();
        let ids = chunk
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>();
        for r in 0..chunk.num_rows() {
            let id = ids.value(r);
            let expected_len = if (id as usize) < HUGE_ROWS {
                HUGE_BYTES
            } else {
                TINY_BYTES
            };
            let b = bin.value(r);
            assert_eq!(b.len(), expected_len);
            assert_eq!(i32::from_le_bytes(b[..4].try_into().unwrap()), id);
            got_ids.push(id);
        }
    }
    assert_eq!(got_ids, (0..ROWS as i32).collect::<Vec<_>>());
    drop(stream);
    assert_released(&dataset);
}

/// Nested `List<Dict>`, `LargeList<Dict>`, `Map<Utf8, Dict>`, and
/// `FixedSizeList<Dict>` (including non-zero slice offsets and nulls) mixed with
/// a splittable Binary column MUST preserve exact values and share every
/// dictionary value buffer zero-copy across emitted split chunks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_nested_container_dicts_share_values_across_splits() {
    use arrow_array::{
        DictionaryArray, FixedSizeListArray, GenericListArray, MapArray, StringArray, StructArray,
    };
    use arrow_buffer::NullBuffer;
    use arrow_schema::Fields;

    const LIMIT: u64 = 64 * 1024 * 1024;
    const BATCH_BYTES: u64 = 128 * 1024;
    const TOTAL_ROWS: usize = 20;
    const SLICE_START: usize = 2;
    const SLICE_ROWS: usize = 16;

    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    let shared_vals: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..4).map(|i| format!("dict_{i:02}_{}", "v".repeat(32 * 1024))),
    ));
    let shared_ptr = shared_vals.to_data().buffers()[1].as_ptr() as usize;

    let child_keys = Int32Array::from_iter((0..TOTAL_ROWS).map(|i| {
        if i.is_multiple_of(5) {
            None
        } else {
            Some((i % 4) as i32)
        }
    }));
    let child_dict: ArrayRef =
        Arc::new(DictionaryArray::<Int32Type>::try_new(child_keys, shared_vals.clone()).unwrap());
    let dict_field = Arc::new(Field::new("item", child_dict.data_type().clone(), true));

    let list_offsets = OffsetBuffer::new((0..=TOTAL_ROWS as i32).collect::<Vec<_>>().into());
    let list_nulls = NullBuffer::from(
        (0..TOTAL_ROWS)
            .map(|i| !i.is_multiple_of(7))
            .collect::<Vec<_>>(),
    );
    let list_col: ArrayRef = Arc::new(
        GenericListArray::<i32>::new(
            dict_field.clone(),
            list_offsets,
            child_dict.clone(),
            Some(list_nulls.clone()),
        )
        .slice(SLICE_START, SLICE_ROWS),
    );

    let large_list_offsets = OffsetBuffer::new((0..=TOTAL_ROWS as i64).collect::<Vec<_>>().into());
    let large_list_col: ArrayRef = Arc::new(
        GenericListArray::<i64>::new(
            dict_field.clone(),
            large_list_offsets,
            child_dict.clone(),
            Some(list_nulls.clone()),
        )
        .slice(SLICE_START, SLICE_ROWS),
    );

    let map_keys: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..TOTAL_ROWS).map(|i| format!("k{i}")),
    ));
    let map_entry_fields = Fields::from(vec![
        Field::new("keys", DataType::Utf8, false),
        Field::new("values", child_dict.data_type().clone(), true),
    ]);
    let map_entries = StructArray::new(
        map_entry_fields.clone(),
        vec![map_keys, child_dict.clone()],
        None,
    );
    let map_entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(map_entry_fields),
        false,
    ));
    let map_col: ArrayRef = Arc::new(
        MapArray::new(
            map_entries_field,
            OffsetBuffer::new((0..=TOTAL_ROWS as i32).collect::<Vec<_>>().into()),
            map_entries,
            Some(list_nulls.clone()),
            false,
        )
        .slice(SLICE_START, SLICE_ROWS),
    );

    let fsl_col: ArrayRef = Arc::new(
        FixedSizeListArray::new(dict_field, 1, child_dict, Some(list_nulls))
            .slice(SLICE_START, SLICE_ROWS),
    );

    // 16 * 64 KiB = 1 MiB Binary forces multiple splits under 256 KiB cap.
    let bin_col: ArrayRef = Arc::new(BinaryArray::from_iter_values((0..SLICE_ROWS).map(|i| {
        let mut b = vec![(i as u8).wrapping_add(1); 64 * 1024];
        b[..4].copy_from_slice(&(i as i32).to_le_bytes());
        b
    })));
    let row_keys: ArrayRef = Arc::new(UInt64Array::from_iter((0..SLICE_ROWS as u64).map(Some)));

    let batch = RecordBatch::try_from_iter([
        (ROW_ID, row_keys),
        ("l", list_col),
        ("ll", large_list_col),
        ("m", map_col),
        ("fsl", fsl_col),
        ("bin", bin_col),
    ])
    .unwrap();
    let schema = batch.schema();
    let input = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
    let options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(SLICE_ROWS as u32)
        .with_file_reader_options(lance_file::reader::FileReaderOptions {
            batch_size_bytes: Some(BATCH_BYTES),
            ..Default::default()
        });
    let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
    let out = within(60, collect(&plan)).await;

    assert!(
        out.len() >= 3,
        "expected >= 3 split chunks, got {}",
        out.len()
    );
    let mut seen_rows = 0usize;
    for chunk in &out {
        let l = chunk.column_by_name("l").unwrap().as_list::<i32>();
        let ll = chunk.column_by_name("ll").unwrap().as_list::<i64>();
        let m = chunk.column_by_name("m").unwrap().as_map();
        let fsl = chunk.column_by_name("fsl").unwrap().as_fixed_size_list();
        assert_eq!(
            l.values()
                .as_dictionary::<Int32Type>()
                .values()
                .to_data()
                .buffers()[1]
                .as_ptr() as usize,
            shared_ptr
        );
        assert_eq!(
            ll.values()
                .as_dictionary::<Int32Type>()
                .values()
                .to_data()
                .buffers()[1]
                .as_ptr() as usize,
            shared_ptr
        );
        assert_eq!(
            m.entries()
                .column(1)
                .as_dictionary::<Int32Type>()
                .values()
                .to_data()
                .buffers()[1]
                .as_ptr() as usize,
            shared_ptr
        );
        assert_eq!(
            fsl.values()
                .as_dictionary::<Int32Type>()
                .values()
                .to_data()
                .buffers()[1]
                .as_ptr() as usize,
            shared_ptr
        );
        let ids = chunk
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int32Type>();
        for r in 0..chunk.num_rows() {
            let orig_idx = SLICE_START + ids.value(r) as usize;
            let expected_valid = !orig_idx.is_multiple_of(7);
            assert_eq!(l.is_valid(r), expected_valid);
            assert_eq!(ll.is_valid(r), expected_valid);
            assert_eq!(m.is_valid(r), expected_valid);
            assert_eq!(fsl.is_valid(r), expected_valid);
            if expected_valid {
                let expected_key = (!orig_idx.is_multiple_of(5)).then_some((orig_idx % 4) as i32);
                let l_arr = l.value(r);
                let ld = l_arr.as_dictionary::<Int32Type>();
                assert_eq!(ld.is_valid(0).then(|| ld.keys().value(0)), expected_key);
                let fsl_arr = fsl.value(r);
                let fd = fsl_arr.as_dictionary::<Int32Type>();
                assert_eq!(fd.is_valid(0).then(|| fd.keys().value(0)), expected_key);
            }
            seen_rows += 1;
        }
    }
    assert_eq!(seen_rows, SLICE_ROWS);
    drop(out);
    assert_released(&dataset);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_sparse_carried_single_row_retention() {
    use arrow_array::DictionaryArray;

    const CAP: u64 = 64 * 1024;
    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    // Use a 4 GiB session budget so `max_row_stream_coalesce_bytes` (32 MiB)
    // exceeds the 8 MiB carried batch (`wide_carried == false`), verifying
    // sparse compaction still runs when `batch_size_bytes` (64 KiB) is tighter.
    let dataset = open(&dir, Some(4 * 1024 * 1024 * 1024)).await;

    let carried = BinaryArray::from_iter_values([vec![42u8; 8 * 1024 * 1024], vec![7u8; 32]]);
    let plain_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(vec![99u64 << 32, 0])) as ArrayRef,
        ),
        ("carried", Arc::new(carried.clone()) as ArrayRef),
    ])
    .unwrap();
    let control =
        arrow::compute::filter_record_batch(&plain_batch, &BooleanArray::from(vec![false, true]))
            .unwrap();
    assert!(control.get_array_memory_size() < CAP as usize);

    // Companion dictionary column: non-dictionary carried payload must still
    // compact while the shared dictionary values stay attached zero-copy.
    let dict_vals: ArrayRef = Arc::new(StringArray::from(vec!["alpha", "beta"]));
    let dict_ptr = dict_vals.to_data().buffers()[1].as_ptr() as usize;
    let dict_col: ArrayRef = Arc::new(
        DictionaryArray::<Int32Type>::try_new(Int32Array::from(vec![0, 1]), dict_vals).unwrap(),
    );
    let dict_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(vec![99u64 << 32, 0])) as ArrayRef,
        ),
        ("carried", Arc::new(carried) as ArrayRef),
        ("tag", dict_col),
    ])
    .unwrap();

    for (expected_dict_ptr, batch) in [(None, plain_batch), (Some(dict_ptr), dict_batch)] {
        for unordered in [false, true] {
            for batch_size in [512, 1] {
                let input =
                    MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], batch.schema(), None)
                        .unwrap();
                let mut options = FilteredReadOptions::basic_full_read(&dataset)
                    .with_batch_size(batch_size)
                    .with_file_reader_options(FileReaderOptions {
                        batch_size_bytes: Some(CAP),
                        ..Default::default()
                    });
                options.unordered_row_stream = unordered;
                let plan =
                    FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
                let output = within(30, collect(&plan)).await;
                assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
                let nonempty = output.iter().find(|b| b.num_rows() > 0).unwrap();
                assert_eq!(
                    nonempty
                        .column_by_name("carried")
                        .unwrap()
                        .as_binary::<i32>()
                        .value(0),
                    &[7u8; 32]
                );
                assert!(
                    nonempty.get_array_memory_size() <= (CAP * 2) as usize,
                    "unordered={unordered} batch_size={batch_size} with_dict={}: 32-byte surviving row retained {} bytes",
                    expected_dict_ptr.is_some(),
                    nonempty.get_array_memory_size()
                );
                if let Some(expected_ptr) = expected_dict_ptr {
                    let out_tag = nonempty
                        .column_by_name("tag")
                        .unwrap()
                        .as_dictionary::<Int32Type>();
                    assert_eq!(out_tag.keys().value(0), 1);
                    assert_eq!(
                        out_tag.values().to_data().buffers()[1].as_ptr() as usize,
                        expected_ptr
                    );
                }
            }
        }
    }
    // Also verify noncontiguous sparse List<UInt8> survivors (`[32 B live,
    // 8 MiB stale, 32 B live]`) compact per run without `take_list`
    // over-allocation, and a tightly packed shared `Utf8View` companion column
    // keeps its backing data buffer zero-copy instead of triggering `.gc()`.
    let sparse_list = {
        let mut flat = Vec::with_capacity(64 + 8 * 1024 * 1024);
        flat.extend(std::iter::repeat_n(1u8, 32));
        flat.extend(std::iter::repeat_n(99u8, 8 * 1024 * 1024));
        flat.extend(std::iter::repeat_n(2u8, 32));
        let offsets =
            OffsetBuffer::new(vec![0i32, 32, 32 + 8 * 1024 * 1024, 64 + 8 * 1024 * 1024].into());
        Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::UInt8, false)),
            offsets,
            Arc::new(UInt8Array::from(flat)) as ArrayRef,
            None,
        )) as ArrayRef
    };
    let shared_payload = "s".repeat(4096);
    let single_view = arrow_array::StringViewArray::from(vec![shared_payload.as_str()]);
    let shared_bufs = single_view.data_buffers().to_vec();
    let shared_view_ptr = shared_bufs[0].as_ptr() as usize;
    let shared_v = single_view.views()[0];
    let tight_view: ArrayRef = Arc::new(arrow_array::StringViewArray::new(
        vec![shared_v, shared_v, shared_v].into(),
        shared_bufs,
        None,
    ));
    let noncontig_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(vec![0, 99u64 << 32, 1])) as ArrayRef,
        ),
        ("carried_list", sparse_list),
        ("shared_view", tight_view),
    ])
    .unwrap();
    let tight_dataset = open(&dir, Some(16 * 1024 * 1024)).await;
    for ds in [&dataset, &tight_dataset] {
        for unordered in [false, true] {
            let input = MemorySourceConfig::try_new_exec(
                &[vec![noncontig_batch.clone()]],
                noncontig_batch.schema(),
                None,
            )
            .unwrap();
            let mut options = FilteredReadOptions::basic_full_read(ds)
                .with_batch_size(512)
                .with_file_reader_options(FileReaderOptions {
                    batch_size_bytes: Some(CAP),
                    ..Default::default()
                });
            options.unordered_row_stream = unordered;
            let plan = FilteredReadExec::try_new(ds.clone(), options, Some(input)).unwrap();
            let output = within(30, collect(&plan)).await;
            assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
            let total_mem: usize = output.iter().map(RecordBatch::get_array_memory_size).sum();
            assert!(
                total_mem <= (CAP * 2) as usize,
                "unordered={unordered}: noncontiguous sparse list retained {total_mem} bytes"
            );
            for chunk in &output {
                let v = chunk
                    .column_by_name("shared_view")
                    .unwrap()
                    .as_string_view();
                assert_eq!(
                    v.data_buffers()[0].as_ptr() as usize,
                    shared_view_ptr,
                    "unordered={unordered}: tightly packed shared Utf8View must not be duplicated by .gc()"
                );
            }
        }
    }
    assert_released(&tight_dataset);

    // Collectively live ordered batch with alternating references to two shared
    // 1 MiB `Utf8View` strings under `batch_size = 1` and `batch_size_bytes =
    // Some(64 KiB)` must preserve zero-copy sharing of both data buffers
    // instead of duplicating 1 MiB per row via `.gc()`.
    let alt_a = "a".repeat(1024 * 1024);
    let alt_b = "b".repeat(1024 * 1024);
    let base_alt = arrow_array::StringViewArray::from(vec![alt_a.as_str(), alt_b.as_str()]);
    let alt_bufs = base_alt.data_buffers().to_vec();
    let alt_ptrs: Vec<usize> = alt_bufs.iter().map(|b| b.as_ptr() as usize).collect();
    let alt_views: Vec<u128> = (0..16).map(|i| base_alt.views()[i % 2]).collect();
    let alt_col: ArrayRef = Arc::new(arrow_array::StringViewArray::new(
        alt_views.into(),
        alt_bufs,
        None,
    ));
    let alt_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(0..16u64)) as ArrayRef,
        ),
        ("alt_view", alt_col),
    ])
    .unwrap();
    let alt_input =
        MemorySourceConfig::try_new_exec(&[vec![alt_batch.clone()]], alt_batch.schema(), None)
            .unwrap();
    let alt_options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(1)
        .with_file_reader_options(FileReaderOptions {
            batch_size_bytes: Some(CAP),
            ..Default::default()
        });
    let alt_plan =
        FilteredReadExec::try_new(dataset.clone(), alt_options, Some(alt_input)).unwrap();
    let alt_out = within(30, collect(&alt_plan)).await;
    assert_eq!(alt_out.iter().map(RecordBatch::num_rows).sum::<usize>(), 16);
    for chunk in &alt_out {
        let v = chunk.column_by_name("alt_view").unwrap().as_string_view();
        let got_ptrs: Vec<usize> = v
            .data_buffers()
            .iter()
            .map(|b| b.as_ptr() as usize)
            .collect();
        assert_eq!(
            got_ptrs, alt_ptrs,
            "collectively live ordered Utf8View singletons must preserve shared data buffers zero-copy"
        );
    }

    // 128 distinct 32 KiB Utf8View values with 1 live key under 4 GiB session
    // budget and 64 KiB byte cap: post-filter extrapolation must use pre-filter
    // row count (128) so the surviving 32 KiB row compacts instead of retaining
    // all 4 MiB of dead payload.
    let distinct_vals: Vec<String> = (0..128)
        .map(|i| format!("{i:04}{}", "v".repeat(32 * 1024 - 4)))
        .collect();
    let distinct_keys: Vec<u64> = (0..128)
        .map(|i| if i == 127 { 0 } else { (99u64 << 32) | i })
        .collect();
    let distinct_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(distinct_keys)) as ArrayRef,
        ),
        (
            "carried_view",
            Arc::new(arrow_array::StringViewArray::from_iter_values(
                distinct_vals.iter().map(String::as_str),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    for batch_size in [512, 1] {
        let distinct_input = MemorySourceConfig::try_new_exec(
            &[vec![distinct_batch.clone()]],
            distinct_batch.schema(),
            None,
        )
        .unwrap();
        let distinct_options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(batch_size)
            .with_file_reader_options(FileReaderOptions {
                batch_size_bytes: Some(CAP),
                ..Default::default()
            });
        let distinct_plan =
            FilteredReadExec::try_new(dataset.clone(), distinct_options, Some(distinct_input))
                .unwrap();
        let distinct_out = within(30, collect(&distinct_plan)).await;
        assert_eq!(
            distinct_out
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            1
        );
        let distinct_nonempty = distinct_out.iter().find(|b| b.num_rows() > 0).unwrap();
        assert!(
            distinct_nonempty.get_array_memory_size() <= (CAP * 2) as usize,
            "batch_size={batch_size}: 1-of-128 surviving 32 KiB Utf8View retained {} bytes (expected <= {})",
            distinct_nonempty.get_array_memory_size(),
            CAP * 2
        );
    }

    // Utf8View backed by a 32 KiB `Buffer::slice_with_length` over a 4 MiB
    // allocation: `Buffer::len == used` while `Buffer::capacity == 4 MiB`, so
    // `compact_byte_view_array` must check capacity and reclaim the 4 MiB buffer.
    let big_backing = arrow_buffer::Buffer::from_vec(vec![b'z'; 4 * 1024 * 1024]);
    let sliced_buf = big_backing.slice_with_length(0, 32 * 1024);
    let view_desc = arrow_array::builder::make_view(&sliced_buf[..], 0, 0);
    let cap_view: ArrayRef = Arc::new(arrow_array::StringViewArray::new(
        vec![view_desc].into(),
        vec![sliced_buf],
        None,
    ));
    let cap_batch = RecordBatch::try_from_iter([
        (ROW_ID, Arc::new(UInt64Array::from(vec![0u64])) as ArrayRef),
        ("carried_view", cap_view),
    ])
    .unwrap();
    let cap_input =
        MemorySourceConfig::try_new_exec(&[vec![cap_batch.clone()]], cap_batch.schema(), None)
            .unwrap();
    let cap_options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(512)
        .with_file_reader_options(FileReaderOptions {
            batch_size_bytes: Some(CAP),
            ..Default::default()
        });
    let cap_plan =
        FilteredReadExec::try_new(dataset.clone(), cap_options, Some(cap_input)).unwrap();
    let cap_out = within(30, collect(&cap_plan)).await;
    assert_eq!(cap_out.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let cap_nonempty = cap_out.iter().find(|b| b.num_rows() > 0).unwrap();
    assert!(
        cap_nonempty.get_array_memory_size() <= (CAP * 2) as usize,
        "sliced-buffer-capacity Utf8View retained {} bytes (expected <= {})",
        cap_nonempty.get_array_memory_size(),
        CAP * 2
    );

    // Inline survivor sliced from 16,384 Utf8View rows carrying a stale
    // out-of-line payload: `.gc()` drops the dead data buffer while Arrow
    // reuses the 256 KiB views descriptor buffer, so descriptor capacity must
    // still be trimmed after `.gc()`.
    let big_stale = "x".repeat(64 * 1024);
    let mut inline_vals: Vec<&str> = vec!["tiny"; 16_384];
    inline_vals[0] = big_stale.as_str();
    let mut inline_keys = vec![99u64 << 32; 16_384];
    inline_keys[16_383] = 0;
    let inline_batch = RecordBatch::try_from_iter([
        (ROW_ID, Arc::new(UInt64Array::from(inline_keys)) as ArrayRef),
        (
            "carried_view",
            Arc::new(arrow_array::StringViewArray::from(inline_vals)) as ArrayRef,
        ),
    ])
    .unwrap();
    let inline_slice = inline_batch.slice(16_383, 1);
    let inline_input = MemorySourceConfig::try_new_exec(
        &[vec![inline_slice.clone()]],
        inline_slice.schema(),
        None,
    )
    .unwrap();
    let inline_options = FilteredReadOptions::basic_full_read(&dataset)
        .with_batch_size(512)
        .with_file_reader_options(FileReaderOptions {
            batch_size_bytes: Some(CAP),
            ..Default::default()
        });
    let inline_plan =
        FilteredReadExec::try_new(dataset.clone(), inline_options, Some(inline_input)).unwrap();
    let inline_out = within(30, collect(&inline_plan)).await;
    assert_eq!(
        inline_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
        1
    );
    let inline_nonempty = inline_out.iter().find(|b| b.num_rows() > 0).unwrap();
    assert!(
        inline_nonempty.get_array_memory_size() <= (CAP * 2) as usize,
        "inline survivor from 16,384 Utf8View rows retained {} bytes (expected <= {})",
        inline_nonempty.get_array_memory_size(),
        CAP * 2
    );
    assert_released(&dataset);

    // Also verify stable-row-ID tables under unordered + batch_size=1, where
    // `take_pending` slices `[8 MiB stale, 32 B live]` to a 1-row sub-batch
    // whose surviving `prepared_rows == carried.num_rows() == 1`.
    let srid_dir = TempStrDir::default();
    let srid_schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let srid_rows = RecordBatch::try_new(
        srid_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2, 3]))],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(srid_rows)], srid_schema),
        &srid_dir,
        Some(WriteParams {
            enable_stable_row_ids: true,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let srid_dataset = open(&srid_dir, Some(64 * 1024 * 1024)).await;
    assert!(srid_dataset.manifest.uses_stable_row_ids());
    let srid_carried = BinaryArray::from_iter_values([vec![42u8; 8 * 1024 * 1024], vec![7u8; 32]]);
    let srid_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(vec![u64::MAX - 1, 0])) as ArrayRef,
        ),
        ("carried", Arc::new(srid_carried) as ArrayRef),
    ])
    .unwrap();
    for batch_size in [512, 1] {
        let input = MemorySourceConfig::try_new_exec(
            &[vec![srid_batch.clone()]],
            srid_batch.schema(),
            None,
        )
        .unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&srid_dataset)
            .with_batch_size(batch_size)
            .with_file_reader_options(FileReaderOptions {
                batch_size_bytes: Some(CAP),
                ..Default::default()
            });
        options.unordered_row_stream = true;
        let plan = FilteredReadExec::try_new(srid_dataset.clone(), options, Some(input)).unwrap();
        let output = within(30, collect(&plan)).await;
        assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let nonempty = output.iter().find(|b| b.num_rows() > 0).unwrap();
        assert_eq!(
            nonempty
                .column_by_name("carried")
                .unwrap()
                .as_binary::<i32>()
                .value(0),
            &[7u8; 32]
        );
        assert!(
            nonempty.get_array_memory_size() <= (CAP * 2) as usize,
            "srid unordered batch_size={batch_size}: 32-byte surviving row retained {} bytes",
            nonempty.get_array_memory_size()
        );
    }
    assert_released(&srid_dataset);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_explicit_non_manifest_fragment_under_budget() {
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Binary, false),
    ]));
    let frag0 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(BinaryArray::from_iter_values(
                (0u8..4u8).map(|i| vec![i; 1024]),
            )),
        ],
    )
    .unwrap();
    let v1 = Dataset::write(
        RecordBatchIterator::new(vec![Ok(frag0)], schema.clone()),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let v1_version = v1.version().version;

    let frag1_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![10, 11, 12, 13])),
            Arc::new(BinaryArray::from_iter_values(
                (10u8..14u8).map(|i| vec![i; 2048]),
            )),
        ],
    )
    .unwrap();
    let v2 = Dataset::write(
        RecordBatchIterator::new(vec![Ok(frag1_batch)], schema),
        &dir,
        Some(WriteParams {
            mode: crate::dataset::WriteMode::Append,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let frag1_meta = v2
        .fragments()
        .iter()
        .find(|f| f.id != v1.fragments()[0].id)
        .unwrap()
        .clone();
    let frag1_id = frag1_meta.id;

    let v1_unbudgeted = Arc::new(
        open(&dir, None)
            .await
            .checkout_version(v1_version)
            .await
            .unwrap(),
    );
    let v1_budgeted = Arc::new(
        open(&dir, Some(64 * 1024 * 1024))
            .await
            .checkout_version(v1_version)
            .await
            .unwrap(),
    );
    assert!(v1_budgeted.get_fragment(frag1_id as usize).is_none());
    assert!(v1_budgeted.session.read_budget().is_some());

    let keys = RecordBatch::try_from_iter([(
        ROW_ID,
        Arc::new(UInt64Array::from(vec![
            frag1_id << 32,
            (frag1_id << 32) | 1,
            (frag1_id << 32) | 2,
        ])) as ArrayRef,
    )])
    .unwrap();
    let explicit_fragments = Arc::new(vec![frag1_meta]);

    for unordered in [false, true] {
        let mut expected_opts = FilteredReadOptions::basic_full_read(&v1_unbudgeted)
            .with_fragments(explicit_fragments.clone());
        expected_opts.unordered_row_stream = unordered;
        let expected_input =
            MemorySourceConfig::try_new_exec(&[vec![keys.clone()]], keys.schema(), None).unwrap();
        let expected_plan =
            FilteredReadExec::try_new(v1_unbudgeted.clone(), expected_opts, Some(expected_input))
                .unwrap();
        let expected_batches = within(30, collect(&expected_plan)).await;
        let expected = concat_batches(&expected_plan.schema(), &expected_batches).unwrap();
        assert_eq!(expected.num_rows(), 3);

        let mut actual_opts = FilteredReadOptions::basic_full_read(&v1_budgeted)
            .with_fragments(explicit_fragments.clone());
        actual_opts.unordered_row_stream = unordered;
        let actual_input =
            MemorySourceConfig::try_new_exec(&[vec![keys.clone()]], keys.schema(), None).unwrap();
        let actual_plan =
            FilteredReadExec::try_new(v1_budgeted.clone(), actual_opts, Some(actual_input))
                .unwrap();
        let actual_batches = within(30, collect(&actual_plan)).await;
        let actual = concat_batches(&actual_plan.schema(), &actual_batches).unwrap();
        assert_eq!(
            actual, expected,
            "unordered={unordered}: budgeted explicit non-manifest fragment read diverged"
        );
    }
    assert_released(&v1_budgeted);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_wide_carried_permutation_with_and_without_byte_cap() {
    const LIMIT: u64 = 16 * 1024 * 1024;
    const BYTE_CAP: u64 = 4 * 1024 * 1024;

    let dir = TempStrDir::default();
    write_small(&dir, LanceFileVersion::V2_2, Shape::Int, 2, None).await;
    let dataset = open(&dir, Some(LIMIT)).await;

    // Reverse order forces permuted singleton runs in unordered mode over
    // carried List<UInt8> (> max_row_stream_coalesce_bytes = 2 MiB), including
    // the 64 x 4 MiB (256 MiB) constrained-memory fixture with
    // `batch_size_bytes = Some(4 MiB)`. Because 100% of carried rows survive,
    // every emitted singleton must share the original carried backing buffer
    // zero-copy (avoiding a second 256 MiB allocation) with or without
    // `batch_size_bytes`.
    for (rows, row_bytes, caps, batch_sizes) in [
        (
            16usize,
            1024 * 1024usize,
            vec![None, Some(BYTE_CAP)],
            vec![512u32, 4],
        ),
        (
            64usize,
            4 * 1024 * 1024usize,
            vec![Some(BYTE_CAP)],
            vec![512u32],
        ),
    ] {
        let perm_keys: Vec<Option<u64>> = (0..rows as u64).rev().map(Some).collect();
        let perm_tags: Vec<i32> = (0..rows as i32).rev().collect();
        let batch = make_wide_list_input_batch(&perm_keys, &perm_tags, row_bytes);
        let src_list_ptr = batch
            .column_by_name("carried_list")
            .unwrap()
            .as_list::<i32>()
            .values()
            .to_data()
            .buffers()[0]
            .as_ptr() as usize;
        let schema = batch.schema();
        for byte_cap in caps {
            for &batch_size in &batch_sizes {
                let input =
                    MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], schema.clone(), None)
                        .unwrap();
                let mut options = FilteredReadOptions::basic_full_read(&dataset)
                    .with_batch_size(batch_size)
                    .with_file_reader_options(FileReaderOptions {
                        batch_size_bytes: byte_cap,
                        ..Default::default()
                    });
                options.unordered_row_stream = true;
                let plan =
                    FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
                let out = within(60, collect(&plan)).await;

                let mut got: Vec<(i32, i32)> = Vec::with_capacity(rows);
                for chunk in &out {
                    assert_eq!(chunk.num_rows(), 1);
                    let ids = chunk
                        .column_by_name("id")
                        .unwrap()
                        .as_primitive::<Int32Type>();
                    let tags = chunk
                        .column_by_name("tag")
                        .unwrap()
                        .as_primitive::<Int32Type>();
                    let list_col = chunk
                        .column_by_name("carried_list")
                        .unwrap()
                        .as_list::<i32>();
                    assert_eq!(
                        list_col.values().to_data().buffers()[0].as_ptr() as usize,
                        src_list_ptr,
                        "rows={rows} row_bytes={row_bytes} byte_cap={byte_cap:?} batch_size={batch_size}: all-live permuted wide carried singleton must share backing buffer zero-copy"
                    );
                    let t = tags.value(0);
                    let id = ids.value(0);
                    let slice_arr = list_col.value(0);
                    let bytes = slice_arr
                        .as_primitive::<arrow_array::types::UInt8Type>()
                        .values();
                    assert_eq!(bytes.len(), row_bytes);
                    assert_eq!(i32::from_le_bytes(bytes[..4].try_into().unwrap()), t);
                    got.push((t, id));
                }
                got.sort_unstable();
                let expected: Vec<(i32, i32)> = (0..rows as i32).map(|i| (i, i)).collect();
                assert_eq!(got, expected);
                drop(out);
            }
        }
    }
    assert_released(&dataset);
}

#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_first_live_before_stale_uniform_parent(
    #[values(false, true)] stable: bool,
) {
    const CAP: u64 = 64 * 1024;
    const ROWS: usize = 128;
    const WIDTH: usize = 32 * 1024;
    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let row = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..ROWS as i32))],
    )
    .unwrap();
    let mut written = Dataset::write(
        RecordBatchIterator::new(vec![Ok(row)], schema),
        &dir,
        Some(WriteParams {
            enable_stable_row_ids: stable,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    written.delete("id > 0").await.unwrap();
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;
    let batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
        ),
        (
            "carried",
            Arc::new(BinaryArray::from_iter_values(
                (0..ROWS).map(|r| vec![r as u8; WIDTH]),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    let mut retained = Vec::new();
    for unordered in [false, true] {
        let input =
            MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], batch.schema(), None).unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(1)
            .with_file_reader_options(FileReaderOptions {
                batch_size_bytes: Some(CAP),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let output = within(30, collect(&plan)).await;
        assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let live = output.iter().find(|b| b.num_rows() != 0).unwrap();
        assert_eq!(
            live.column_by_name("carried")
                .unwrap()
                .as_binary::<i32>()
                .value(0),
            vec![0u8; WIDTH].as_slice()
        );
        retained.push((unordered, live.get_array_memory_size()));
    }
    assert!(
        retained.iter().all(|(_, n)| *n <= (CAP * 2) as usize),
        "first live row retained dead parent after stream completion, stable={stable}: {retained:?}"
    );

    // Also verify `[live, deleted x 127]` with duplicate deleted keys (max
    // multiplicity = 127 on a deleted key, live occurrence count = 1) still
    // compacts the single survivor under `batch_size = 1` on both physical and
    // stable row IDs.
    let dup_deleted_keys: Vec<u64> = (0..ROWS).map(|r| if r == 0 { 0 } else { 1 }).collect();
    let dup_deleted_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(dup_deleted_keys)) as ArrayRef,
        ),
        (
            "carried",
            Arc::new(BinaryArray::from_iter_values(
                (0..ROWS).map(|r| vec![r as u8; WIDTH]),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    for unordered in [false, true] {
        let input = MemorySourceConfig::try_new_exec(
            &[vec![dup_deleted_batch.clone()]],
            dup_deleted_batch.schema(),
            None,
        )
        .unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(1)
            .with_file_reader_options(FileReaderOptions {
                batch_size_bytes: Some(CAP),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let output = within(30, collect(&plan)).await;
        assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let live = output.iter().find(|b| b.num_rows() != 0).unwrap();
        assert!(
            live.get_array_memory_size() <= (CAP * 2) as usize,
            "stable={stable} unordered={unordered}: [live, deleted x 127] retained {} bytes (expected <= {})",
            live.get_array_memory_size(),
            CAP * 2
        );
    }
    assert_released(&dataset);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_shared_oversized_byte_views_avoid_gc_amplification() {
    const CAP: u64 = 64 * 1024;
    const SHARED_STRINGS: usize = 8;
    const STR_LEN: usize = 1024 * 1024;
    const ROWS: usize = 512;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let row = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..ROWS as i32))],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(row)], schema),
        &dir,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;

    let strings: Vec<String> = (0..SHARED_STRINGS)
        .map(|i| {
            let ch = (b'a' + i as u8) as char;
            ch.to_string().repeat(STR_LEN)
        })
        .collect();
    let base = arrow_array::StringViewArray::from_iter_values(strings.iter().map(String::as_str));
    let shared_bufs = base.data_buffers().to_vec();
    let expected_ptrs: Vec<usize> = shared_bufs.iter().map(|b| b.as_ptr() as usize).collect();
    let views: Vec<u128> = (0..ROWS)
        .map(|r| base.views()[r % SHARED_STRINGS])
        .collect();
    let col: ArrayRef = Arc::new(arrow_array::StringViewArray::new(
        views.into(),
        shared_bufs,
        None,
    ));
    let batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
        ),
        ("alt_view", Arc::clone(&col)),
    ])
    .unwrap();

    // Test both a single 512-row input batch AND 64 upstream 8-row slices
    // sharing the same eight 1 MiB buffers (where each 8-row input reports
    // 8 MiB used == 8 MiB retained).
    let upstream_slices: Vec<RecordBatch> = (0..ROWS)
        .step_by(SHARED_STRINGS)
        .map(|start| batch.slice(start, SHARED_STRINGS))
        .collect();
    for (input_name, input_batches) in [
        ("single_512", vec![batch.clone()]),
        ("slices_64x8", upstream_slices),
    ] {
        for unordered in [false, true] {
            for batch_size in [1, 4, ROWS as u32] {
                let input = MemorySourceConfig::try_new_exec(
                    std::slice::from_ref(&input_batches),
                    batch.schema(),
                    None,
                )
                .unwrap();
                let mut options = FilteredReadOptions::basic_full_read(&dataset)
                    .with_batch_size(batch_size)
                    .with_file_reader_options(FileReaderOptions {
                        batch_size_bytes: Some(CAP),
                        ..Default::default()
                    });
                options.unordered_row_stream = unordered;
                let plan =
                    FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
                let out = within(30, collect(&plan)).await;

                assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), ROWS);
                for chunk in &out {
                    assert_eq!(
                        chunk.num_rows(),
                        1,
                        "input={input_name} unordered={unordered} batch_size={batch_size}: indivisible oversized ByteView rows must emit singleton slices"
                    );
                    let v = chunk.column_by_name("alt_view").unwrap().as_string_view();
                    let got_ptrs: Vec<usize> = v
                        .data_buffers()
                        .iter()
                        .map(|b| b.as_ptr() as usize)
                        .collect();
                    assert_eq!(
                        got_ptrs, expected_ptrs,
                        "input={input_name} unordered={unordered} batch_size={batch_size}: 512 rows cycling 8 shared 1 MiB Utf8View strings must stay zero-copy (8 MiB, not 512 MiB)"
                    );
                }
            }
        }
    }

    // Distinct 8 x 1 MiB oversized ByteViews under a 64 KiB cap must emit
    // 8 singleton zero-copy slices rather than passing an unsplit 8 MiB batch.
    let distinct_batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(0..SHARED_STRINGS as u64)) as ArrayRef,
        ),
        ("alt_view", Arc::new(base) as ArrayRef),
    ])
    .unwrap();
    for unordered in [false, true] {
        let input = MemorySourceConfig::try_new_exec(
            &[vec![distinct_batch.clone()]],
            distinct_batch.schema(),
            None,
        )
        .unwrap();
        let mut options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(ROWS as u32)
            .with_file_reader_options(FileReaderOptions {
                batch_size_bytes: Some(CAP),
                ..Default::default()
            });
        options.unordered_row_stream = unordered;
        let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
        let out = within(30, collect(&plan)).await;
        assert_eq!(out.len(), SHARED_STRINGS);
        for chunk in &out {
            assert_eq!(chunk.num_rows(), 1);
            let v = chunk.column_by_name("alt_view").unwrap().as_string_view();
            let got_ptrs: Vec<usize> = v
                .data_buffers()
                .iter()
                .map(|b| b.as_ptr() as usize)
                .collect();
            assert_eq!(got_ptrs, expected_ptrs);
        }
    }

    // Mixed batch (both single 512-row input AND 64 upstream 8-row slices):
    // shared oversized ByteView column stays zero-copy while an oversized
    // distinct Binary column still splits cleanly within `2 * CAP`.
    let mixed = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
        ),
        ("alt_view", col),
        (
            "carried_bin",
            Arc::new(BinaryArray::from_iter_values(
                (0..ROWS).map(|r| vec![r as u8; 32 * 1024]),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    let mixed_slices: Vec<RecordBatch> = (0..ROWS)
        .step_by(SHARED_STRINGS)
        .map(|start| mixed.slice(start, SHARED_STRINGS))
        .collect();
    for (mixed_name, mixed_batches) in [
        ("mixed_single_512", vec![mixed.clone()]),
        ("mixed_slices_64x8", mixed_slices),
    ] {
        for unordered in [false, true] {
            for batch_size in [1u32, 2, 4, ROWS as u32] {
                let mixed_input = MemorySourceConfig::try_new_exec(
                    std::slice::from_ref(&mixed_batches),
                    mixed.schema(),
                    None,
                )
                .unwrap();
                let mut mixed_options = FilteredReadOptions::basic_full_read(&dataset)
                    .with_batch_size(batch_size)
                    .with_file_reader_options(FileReaderOptions {
                        batch_size_bytes: Some(CAP),
                        ..Default::default()
                    });
                mixed_options.unordered_row_stream = unordered;
                let mixed_plan =
                    FilteredReadExec::try_new(dataset.clone(), mixed_options, Some(mixed_input))
                        .unwrap();
                let mixed_out = within(30, collect(&mixed_plan)).await;
                assert_eq!(
                    mixed_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
                    ROWS
                );
                assert!(
                    mixed_out.len() > 1,
                    "{mixed_name} unordered={unordered} batch_size={batch_size}: mixed batch must split oversized carried_bin into multiple chunks"
                );
                for chunk in &mixed_out {
                    let v = chunk.column_by_name("alt_view").unwrap().as_string_view();
                    let got_ptrs: Vec<usize> = v
                        .data_buffers()
                        .iter()
                        .map(|b| b.as_ptr() as usize)
                        .collect();
                    assert_eq!(
                        got_ptrs, expected_ptrs,
                        "{mixed_name} unordered={unordered} batch_size={batch_size}: mixed split must keep shared alt_view data_buffers zero-copy"
                    );
                    let bin_bytes = chunk
                        .column_by_name("carried_bin")
                        .unwrap()
                        .get_array_memory_size();
                    assert!(
                        bin_bytes <= (CAP * 2) as usize,
                        "{mixed_name} unordered={unordered} batch_size={batch_size}: carried_bin chunk retained {bin_bytes} bytes (expected <= {})",
                        CAP * 2
                    );
                }
            }
        }
    }
    assert_released(&dataset);
}

#[rstest]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_row_stream_struct_mixed_shared_and_distinct_byte_views_compacts_distinct(
    #[values(false, true)] stable: bool,
) {
    const CAP: u64 = 64 * 1024;
    const ROWS: usize = 128;
    const SHARED_LEN: usize = 4 * 1024;
    const DISTINCT_LEN: usize = 32 * 1024;

    let dir = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let row = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..ROWS as i32))],
    )
    .unwrap();
    let mut written = Dataset::write(
        RecordBatchIterator::new(vec![Ok(row)], schema),
        &dir,
        Some(WriteParams {
            enable_stable_row_ids: stable,
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    written.delete("id > 0").await.unwrap();
    let dataset = open(&dir, Some(64 * 1024 * 1024)).await;

    let shared_str = "s".repeat(SHARED_LEN);
    let shared_base = arrow_array::StringViewArray::from(vec![shared_str.as_str()]);
    let shared_bufs = shared_base.data_buffers().to_vec();
    let expected_shared_ptrs: Vec<usize> =
        shared_bufs.iter().map(|b| b.as_ptr() as usize).collect();
    let shared_col: ArrayRef = Arc::new(arrow_array::StringViewArray::new(
        vec![shared_base.views()[0]; ROWS].into(),
        shared_bufs,
        None,
    ));
    let distinct_vals: Vec<Option<String>> = (0..ROWS)
        .map(|r| {
            if r == 1 {
                None
            } else {
                let ch = (b'a' + (r % 26) as u8) as char;
                Some(ch.to_string().repeat(DISTINCT_LEN))
            }
        })
        .collect();
    let distinct_col: ArrayRef = Arc::new(arrow_array::StringViewArray::from_iter(
        distinct_vals.iter().map(|s| s.as_deref()),
    ));
    let struct_arr: ArrayRef = Arc::new(arrow_array::StructArray::new(
        arrow_schema::Fields::from(vec![
            Field::new("shared", DataType::Utf8View, true),
            Field::new("distinct", DataType::Utf8View, true),
        ]),
        vec![shared_col, distinct_col],
        None,
    ));
    let batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from_iter_values(0..ROWS as u64)) as ArrayRef,
        ),
        ("nested", struct_arr),
    ])
    .unwrap();

    for unordered in [false, true] {
        for batch_size in [1u32, 512] {
            let input =
                MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], batch.schema(), None)
                    .unwrap();
            let mut options = FilteredReadOptions::basic_full_read(&dataset)
                .with_batch_size(batch_size)
                .with_file_reader_options(FileReaderOptions {
                    batch_size_bytes: Some(CAP),
                    ..Default::default()
                });
            options.unordered_row_stream = unordered;
            let plan = FilteredReadExec::try_new(dataset.clone(), options, Some(input)).unwrap();
            let output = within(30, collect(&plan)).await;
            assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
            let live = output.iter().find(|b| b.num_rows() != 0).unwrap();
            let st = live.column_by_name("nested").unwrap().as_struct();
            let out_shared = st.column(0).as_string_view();
            let got_shared_ptrs: Vec<usize> = out_shared
                .data_buffers()
                .iter()
                .map(|b| b.as_ptr() as usize)
                .collect();
            assert_eq!(
                got_shared_ptrs, expected_shared_ptrs,
                "stable={stable} unordered={unordered} batch_size={batch_size}: shared child leaf must stay zero-copy"
            );
            assert_eq!(out_shared.value(0), shared_str.as_str());
            assert_eq!(
                st.column(1).as_string_view().value(0),
                distinct_vals[0].as_deref().unwrap()
            );
            assert!(
                live.get_array_memory_size() <= (CAP * 2) as usize,
                "stable={stable} unordered={unordered} batch_size={batch_size}: mixed struct retained {} bytes (expected <= {})",
                live.get_array_memory_size(),
                CAP * 2
            );
        }
    }
    assert_released(&dataset);
}
