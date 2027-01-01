// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::ops::Range;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use arrow::array::AsArray;
use arrow_array::{Float32Array, RecordBatch, UInt32Array};
use datafusion::physical_plan::SendableRecordBatchStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::cache::{CacheTier, QuickCacheBackend, QuickCacheShardPolicy};
use lance_core::utils::address::RowAddress;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_index::INDEX_AUXILIARY_FILE_NAME;
use lance_index::metrics::{IndexTiming, MetricsCollector, NoOpMetricsCollector};
use lance_index::prefilter::{NoFilter, PreFilter};
use lance_index::vector::bq::storage::{RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN};
use lance_index::vector::storage::{IndexFileKey, OriginLatencyClass, VectorStore};
use lance_index::vector::{ApproxMode, PartitionSearchControl, Query};
use lance_io::read_budget::{BudgetReader, QueryId, ReadMemoryBudget};
use lance_io::scheduler::IoStats;
use lance_io::storage::StorageParams;
use lance_io::utils::tracking_store::IoRequestRecord;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;
use rstest::rstest;
use tokio::sync::{Barrier, Semaphore};
use tokio::time::timeout;
use uuid::Uuid;

use super::super::partition_search::test_observation::SearchTrace;
use super::super::rabit_scan::{
    RabitCacheLayout, RabitIndex, RabitScan, RabitScanContext, RabitScanFactory, RabitScanScope,
};
use super::native_scan_tests::NativeScanFactory;
use super::native_storage_tests::{lazy_test_query, native_fixture, result_bits};
use super::{BudgetedMetrics, PartitionCoverageTestFilter, row_ids_matching};
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::VectorIndex;
use crate::session::{ResidentColumnsSetting, Session};
use crate::{Dataset, DatasetBuilder, Result};

mod prefilter_readiness;
mod resident_fast_cache_contracts;

const CACHE_BYTES: usize = 64 * 1024;
const DEADLINE: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
struct DeclineScan {
    layout: RabitCacheLayout,
    shared_calls: Arc<AtomicUsize>,
    controlled_calls: Arc<AtomicUsize>,
}

impl DeclineScan {
    fn new(layout: RabitCacheLayout) -> Self {
        Self {
            layout,
            shared_calls: Arc::default(),
            controlled_calls: Arc::default(),
        }
    }
}

impl RabitScanFactory for DeclineScan {
    fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait]
impl RabitScan for DeclineScan {
    fn cache_layout(&self) -> RabitCacheLayout {
        self.layout
    }

    async fn search(&self, _: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
        self.shared_calls.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }

    fn search_partition_stream(
        &self,
        _: Arc<RabitScanContext>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        self.controlled_calls.fetch_add(1, Ordering::Relaxed);
        Ok(None)
    }
}

#[derive(Default)]
struct CountBatches(AtomicUsize);

impl PartitionSearchControl for CountBatches {
    fn should_stop(&self) -> bool {
        false
    }

    fn record_batch(&self, _: &RecordBatch) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn session() -> Session {
    Session::with_index_cache_backend(
        Arc::new(QuickCacheBackend::with_shard_policy(
            CACHE_BYTES,
            QuickCacheShardPolicy::Single,
        )),
        4 << 20,
        Arc::default(),
    )
    .with_index_resident_columns(ResidentColumnsSetting::Off)
}

async fn open(uri: &str, uuid: Uuid, session: Session) -> (Dataset, Arc<dyn VectorIndex>) {
    let dataset = DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(session))
        .with_store_params(StorageParams {
            // Fit both manifest and data-file footers while limiting the
            // scheduler's coalescing gap for the physical I/O assertions.
            block_size: Some(lance_file::reader::FOOTER_LEN),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    (dataset, index)
}

fn rabit_index(index: &Arc<dyn VectorIndex>) -> &RabitIndex {
    index.as_any().downcast_ref::<RabitIndex>().unwrap()
}

struct Probes {
    partitions: Arc<UInt32Array>,
    distances: Arc<Float32Array>,
}

impl Probes {
    async fn search(
        &self,
        index: &Arc<dyn VectorIndex>,
        query: &Query,
        filter: Arc<dyn PreFilter>,
        control: Option<Arc<dyn PartitionSearchControl>>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> SendableRecordBatchStream {
        index
            .clone()
            .search_partitions(
                query.clone(),
                self.partitions.clone(),
                self.distances.clone(),
                0,
                self.partitions.len(),
                filter,
                control,
                metrics,
            )
            .await
            .unwrap()
    }

    async fn single_result(
        &self,
        index: &Arc<dyn VectorIndex>,
        query: &Query,
        filter: Arc<dyn PreFilter>,
        control: Option<Arc<dyn PartitionSearchControl>>,
    ) -> RecordBatch {
        let mut stream = self
            .search(
                index,
                query,
                filter,
                control,
                Arc::new(NoOpMetricsCollector),
            )
            .await;
        let batch = stream.try_next().await.unwrap().unwrap();
        assert!(stream.try_next().await.unwrap().is_none());
        batch
    }
}

fn code_reads(index: &RabitIndex, requests: &[IoRequestRecord], column: &str) -> Vec<(u64, u64)> {
    let reader = index.storage.reader();
    let metadata = reader.metadata();
    let projection = lance_file::versions::reader_projection_from_column_names(
        metadata.version,
        reader.schema(),
        &[column],
    )
    .unwrap();
    let mut reads = Vec::new();
    for column in projection.column_indices {
        for page in metadata.column_infos[column as usize].page_infos.iter() {
            for &(start, len) in page.buffer_offsets_and_sizes.iter() {
                for request in requests
                    .iter()
                    .filter(|request| request.path.filename() == Some(INDEX_AUXILIARY_FILE_NAME))
                {
                    let Some(range) = &request.range else {
                        assert!(!matches!(request.method, "get" | "get_opts"), "{request:?}");
                        continue;
                    };
                    let overlap = (start.max(range.start), (start + len).min(range.end));
                    if overlap.0 < overlap.1 {
                        reads.push(overlap);
                    }
                }
            }
        }
    }
    reads.sort_unstable();
    reads
}

#[tokio::test]
async fn declined_fast_and_full_share_cold_planes_then_reload_after_drop_and_eviction() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let (_ordinary, baseline) = open(dir.as_str(), uuid, session()).await;
    let strategy = Arc::new(DeclineScan::new(RabitCacheLayout::Planes));
    let (dataset, index) = open(
        dir.as_str(),
        uuid,
        session().with_rabit_scan_factory(strategy.clone()),
    )
    .await;
    let native = rabit_index(&index);
    assert!(native.uses_rabit_plane_cache());
    assert!(native.storage.supports_candidate_reads());
    let store = &dataset.table_state.storage;
    let full = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 2);
    let mut fast = full.clone();
    fast.approx_mode = ApproxMode::Fast;
    let (partitions, distances) = index.find_partitions(&full).unwrap();
    let partition = partitions.value(0) as usize;
    let probes = Probes {
        partitions: Arc::new(partitions.slice(0, 1)),
        distances: Arc::new(distances.slice(0, 1)),
    };
    let expected_fast = probes
        .single_result(&baseline, &fast, Arc::new(NoFilter), None)
        .await;
    let expected_full = probes
        .single_result(&baseline, &full, Arc::new(NoFilter), None)
        .await;
    let expected_controlled = probes
        .single_result(
            &baseline,
            &fast,
            Arc::new(NoFilter),
            Some(Arc::new(CountBatches::default())),
        )
        .await;
    assert_eq!(expected_fast.num_rows(), fast.k);
    assert_eq!(expected_full.num_rows(), full.k);
    assert_eq!(expected_controlled.num_rows(), fast.k);

    // Evicting planes leaves the reader's decoded page metadata warm. Use
    // a fresh session for the cold Full I/O reference so both sides include
    // any mini-block initialization reads.
    let (cold_dataset, cold_index) = open(
        dir.as_str(),
        uuid,
        session().with_rabit_scan_factory(Arc::new(DeclineScan::new(RabitCacheLayout::Planes))),
    )
    .await;
    let cold_store = &cold_dataset.table_state.storage;
    cold_store.io_stats_incremental();
    let cold_full = probes
        .single_result(&cold_index, &full, Arc::new(NoFilter), None)
        .await;
    assert_eq!(result_bits(&cold_full), result_bits(&expected_full));
    let cold_full_reads = cold_store.io_stats_incremental().requests;

    let sign_key = native.storage.plane_key(partition, 0);
    let ex_key = native.storage.plane_key(partition, 1);
    assert!(!native.raw_cache.peek_resident_with_key(&sign_key).await);
    assert!(!native.raw_cache.peek_resident_with_key(&ex_key).await);
    store.io_stats_incremental();
    let barrier = Barrier::new(2);
    let (fast_result, full_result) = timeout(DEADLINE, async {
        tokio::join!(
            async {
                barrier.wait().await;
                probes
                    .single_result(&index, &fast, Arc::new(NoFilter), None)
                    .await
            },
            async {
                barrier.wait().await;
                probes
                    .single_result(&index, &full, Arc::new(NoFilter), None)
                    .await
            },
        )
    })
    .await
    .expect("cold Fast and Full queries must finish");
    assert_eq!(result_bits(&fast_result), result_bits(&expected_fast));
    assert_eq!(result_bits(&full_result), result_bits(&expected_full));
    assert_eq!(strategy.shared_calls.load(Ordering::Relaxed), 2);
    let raced_reads = store.io_stats_incremental().requests;
    let (old_sign, old_ex) = {
        let sign = native.raw_cache.get_with_key(&sign_key).await.unwrap();
        let ex = native.raw_cache.get_with_key(&ex_key).await.unwrap();
        assert_eq!(sign.0.num_rows(), native.storage.partition_size(partition));
        assert_eq!(ex.0.num_rows(), sign.0.num_rows());
        (Arc::downgrade(&sign), Arc::downgrade(&ex))
    };

    dataset.session.set_index_cache_capacity(0).unwrap();
    assert!(!native.raw_cache.peek_resident_with_key(&sign_key).await);
    assert!(!native.raw_cache.peek_resident_with_key(&ex_key).await);
    assert!(old_sign.upgrade().is_none());
    assert!(old_ex.upgrade().is_none());
    dataset
        .session
        .set_index_cache_capacity(CACHE_BYTES)
        .unwrap();

    // Let the cold first probe score and hold the second probe until the
    // receiver has been dropped. The gate is scoped to this query.
    let gate = Arc::new(Semaphore::new(0));
    let trace = Arc::new(SearchTrace {
        prepare_gate: Some((partitions.value(1) as usize, gate.clone())),
        ..Default::default()
    });
    let pending_probes = Probes {
        partitions: Arc::new(partitions),
        distances: Arc::new(distances),
    };
    let control = Arc::new(CountBatches::default());
    let metrics = Arc::new(NoOpMetricsCollector);
    let search_tasks = Arc::downgrade(&metrics);
    store.io_stats_incremental();
    let mut stream = trace
        .scope(pending_probes.search(
            &index,
            &fast,
            Arc::new(NoFilter),
            Some(control.clone()),
            metrics,
        ))
        .await;
    let first = timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(result_bits(&first), result_bits(&expected_controlled));
    assert_eq!(strategy.controlled_calls.load(Ordering::Relaxed), 1);
    assert_eq!(control.0.load(Ordering::Relaxed), 1);
    assert_eq!(trace.prepared.lock().unwrap().len(), 1);
    assert_eq!(trace.pins.peak.load(Ordering::Relaxed), 1);
    let controlled_reads = store.io_stats_incremental().requests;
    assert!(!code_reads(native, &controlled_reads, RABIT_CODE_COLUMN).is_empty());
    assert!(code_reads(native, &controlled_reads, RABIT_BLOCKED_EX_CODE_COLUMN).is_empty());
    assert!(native.raw_cache.peek_resident_with_key(&sign_key).await);
    assert!(!native.raw_cache.peek_resident_with_key(&ex_key).await);
    dataset.session.set_index_cache_capacity(0).unwrap();
    assert!(!native.raw_cache.peek_resident_with_key(&sign_key).await);
    drop(stream);
    gate.close();
    timeout(DEADLINE, async {
        // The producer, consumer, and CPU scoring task all own this collector.
        while search_tasks.strong_count() != 0
            || Arc::strong_count(&control) != 1
            || trace.pins.current.load(Ordering::Relaxed) != 0
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dropping the receiver must release the search tasks");
    assert_eq!(native.prepared_partitions.in_flight(), 0);

    dataset
        .session
        .set_index_cache_capacity(CACHE_BYTES)
        .unwrap();
    store.io_stats_incremental();
    let reloaded = timeout(
        DEADLINE,
        probes.single_result(&index, &full, Arc::new(NoFilter), None),
    )
    .await
    .expect("Full must reload both planes after cancellation and eviction");
    assert_eq!(result_bits(&reloaded), result_bits(&expected_full));
    let reloaded_reads = store.io_stats_incremental().requests;
    for column in [RABIT_CODE_COLUMN, RABIT_BLOCKED_EX_CODE_COLUMN] {
        let cold_full = code_reads(native, &cold_full_reads, column);
        assert!(!cold_full.is_empty(), "cold Full must read {column}");
        assert!(
            !code_reads(native, &reloaded_reads, column).is_empty(),
            "Full must reload {column} after eviction"
        );
        assert_eq!(
            code_reads(native, &raced_reads, column),
            cold_full,
            "Fast and Full must share the same physical loads of {column}"
        );
    }
    let new_sign = native.raw_cache.get_with_key(&sign_key).await.unwrap();
    let new_ex = native.raw_cache.get_with_key(&ex_key).await.unwrap();
    assert!(!old_sign.ptr_eq(&Arc::downgrade(&new_sign)));
    assert!(!old_ex.ptr_eq(&Arc::downgrade(&new_ex)));
    assert_eq!(
        new_sign.0.num_rows(),
        native.storage.partition_size(partition)
    );
    assert_eq!(new_ex.0.num_rows(), new_sign.0.num_rows());
    let warm = timeout(
        DEADLINE,
        probes.single_result(&index, &full, Arc::new(NoFilter), None),
    )
    .await
    .unwrap();
    assert_eq!(result_bits(&warm), result_bits(&expected_full));
    assert_eq!(store.io_stats_incremental().read_bytes, 0);
    assert!(Arc::ptr_eq(
        &new_sign,
        &native.raw_cache.get_with_key(&sign_key).await.unwrap()
    ));
    assert!(Arc::ptr_eq(
        &new_ex,
        &native.raw_cache.get_with_key(&ex_key).await.unwrap()
    ));
    assert_eq!(native.prepared_partitions.in_flight(), 0);
}

#[rstest]
#[case::sign_only(RabitCacheLayout::Planes, false, false)]
#[case::tombstones(RabitCacheLayout::Planes, true, true)]
#[case::forced_whole(RabitCacheLayout::Partition, false, true)]
#[tokio::test]
async fn declined_fast_reads_expected_code_columns(
    #[case] layout: RabitCacheLayout,
    #[case] tombstones: bool,
    #[case] reads_ex: bool,
) {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    if tombstones {
        // Each explicit centroid is an indexed row in its own partition.
        dataset.delete("i < 4 OR i % 11 = 0").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    }
    let (ordinary, baseline) = open(dir.as_str(), uuid, session()).await;
    let strategy = Arc::new(DeclineScan::new(layout));
    let (dataset, index) = open(
        dir.as_str(),
        uuid,
        session().with_rabit_scan_factory(strategy.clone()),
    )
    .await;
    let native = rabit_index(&index);
    assert_eq!(
        native.uses_rabit_plane_cache(),
        layout == RabitCacheLayout::Planes
    );
    assert!(native.storage.supports_candidate_reads());
    let store = &dataset.table_state.storage;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 1);
    query.approx_mode = ApproxMode::Fast;
    let (partitions, distances) = index.find_partitions(&query).unwrap();
    let partition = partitions.value(0) as usize;
    let probes = Probes {
        partitions: Arc::new(partitions),
        distances: Arc::new(distances),
    };
    let filter = |dataset: &Dataset, indices: &[IndexMetadata]| {
        Arc::new(DatasetPreFilter::new(
            Arc::new(dataset.clone()),
            indices,
            None,
        ))
    };
    let expected = probes
        .single_result(
            &baseline,
            &query,
            filter(&ordinary, &ordinary.load_indices().await.unwrap()),
            None,
        )
        .await;
    let indices = dataset.load_indices().await.unwrap();
    let sign_key = native.storage.plane_key(partition, 0);
    let ex_key = native.storage.plane_key(partition, 1);
    assert!(!native.raw_cache.peek_resident_with_key(&sign_key).await);
    assert!(!native.raw_cache.peek_resident_with_key(&ex_key).await);
    store.io_stats_incremental();
    let result = probes
        .single_result(&index, &query, filter(&dataset, &indices), None)
        .await;
    let requests = store.io_stats_incremental().requests;
    assert_eq!(strategy.shared_calls.load(Ordering::Relaxed), 1);
    assert_eq!(result.num_rows(), query.k);
    assert_eq!(result_bits(&result), result_bits(&expected));
    assert!(
        !code_reads(native, &requests, RABIT_CODE_COLUMN).is_empty(),
        "{requests:?}"
    );
    assert_eq!(
        !code_reads(native, &requests, RABIT_BLOCKED_EX_CODE_COLUMN).is_empty(),
        reads_ex,
        "{requests:?}"
    );
    assert_eq!(
        native.raw_cache.peek_resident_with_key(&sign_key).await,
        layout == RabitCacheLayout::Planes
    );
    assert_eq!(
        native.raw_cache.peek_resident_with_key(&ex_key).await,
        tombstones
    );
    if tombstones {
        let sign = native
            .storage
            .load_sign_stage(partition, &native.raw_cache, None)
            .await
            .unwrap();
        assert!(sign.row_ids().any(|&id| id == RowAddress::TOMBSTONE_ROW));
        let live = row_ids_matching(&dataset, "i >= 0").await;
        let (rows, _) = result_bits(&result);
        assert!(rows.iter().all(|id| live.contains(id)));
        assert_eq!(rows.iter().copied().collect::<HashSet<_>>().len(), query.k);
    }
}

#[tokio::test]
async fn filtered_planes_keep_eager_scheduling_charge_on_cold_and_warm_coverage() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let (dataset, index) = open(
        dir.as_str(),
        uuid,
        session().with_rabit_scan_factory(Arc::new(DeclineScan::new(RabitCacheLayout::Planes))),
    )
    .await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 1);
    query.approx_mode = ApproxMode::Fast;
    let (partitions, distances) = index.find_partitions(&query).unwrap();
    let partition_id = partitions.value(0) as usize;
    let probes = Probes {
        partitions: Arc::new(partitions),
        distances: Arc::new(distances),
    };
    let filter = Arc::new(PartitionCoverageTestFilter {
        needs_partition_rows: true,
        selected_rows: Arc::new(RowAddrMask::from_allowed(
            row_ids_matching(&dataset, "i % 2 = 0")
                .await
                .into_iter()
                .collect::<RowAddrTreeMap>(),
        )),
        ..Default::default()
    });
    let native = rabit_index(&index);
    let coverage_key = super::super::IVFPartitionRowsKey(partition_id);
    let mut expected = None;
    for force_whole in [true, false] {
        dataset.session.set_index_cache_capacity(0).unwrap();
        dataset
            .session
            .set_index_cache_capacity(CACHE_BYTES)
            .unwrap();
        for warm in [false, true] {
            assert_eq!(
                native
                    .index_cache
                    .peek_resident_with_key(&coverage_key)
                    .await,
                warm
            );
            let trace = Arc::new(SearchTrace {
                force_whole,
                ..Default::default()
            });
            let batch = trace
                .scope(probes.single_result(&index, &query, filter.clone(), None))
                .await;
            assert_eq!(batch.num_rows(), query.k);
            let probe = trace.prepared.lock().unwrap()[0];
            assert_eq!(probe.pinned_bytes == probe.scheduling_bytes, force_whole);
            let actual = (result_bits(&batch), probe.scheduling_bytes);
            assert_eq!(&actual, expected.get_or_insert_with(|| actual.clone()));
        }
    }
    assert_eq!(filter.coverage_checks.load(Ordering::Relaxed), 4);
}

#[derive(Debug, Default)]
struct PlaneBudgetSamples {
    before_reads: Vec<u64>,
    at_scoring_end: Option<u64>,
}

#[derive(Debug)]
struct PlaneBudgetRecorder {
    budget: Arc<ReadMemoryBudget>,
    samples: Mutex<PlaneBudgetSamples>,
}

impl IoStatsRecorder for PlaneBudgetRecorder {
    fn record_request(&self, _: &[Range<u64>]) {}

    fn records_read_lifecycle(&self) -> bool {
        true
    }

    fn record_read_started(&self, _: Duration) {
        let reserved = self.budget.reserved_bytes();
        self.samples.lock().unwrap().before_reads.push(reserved);
    }
}

struct PlaneBudgetMetrics {
    budgeted: BudgetedMetrics,
    recorder: Arc<PlaneBudgetRecorder>,
    io: IoStats,
}

impl MetricsCollector for PlaneBudgetMetrics {
    fn record_parts_loaded(&self, _: usize) {}
    fn record_index_loads(&self, _: usize) {}
    fn record_comparisons(&self, _: usize) {}

    fn record_timing(&self, stage: IndexTiming, _: Duration) {
        if matches!(stage, IndexTiming::Search) {
            // The scorer still owns the partition buffers when this timer ends.
            let reserved = self.recorder.budget.reserved_bytes();
            self.recorder.samples.lock().unwrap().at_scoring_end = Some(reserved);
        }
    }

    fn io_stats(&self) -> Option<IoStats> {
        Some(self.io.clone())
    }

    fn read_budget(&self) -> Option<BudgetReader> {
        self.budgeted.read_budget()
    }
}

#[tokio::test]
async fn factory_plane_reads_hold_session_budget() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    // The asynchronous reader calls record_read_started before storage I/O.
    let uri = format!("file-object-store://{}", dir.as_str());
    let layout = RabitCacheLayout::Planes;
    let whole = NativeScanFactory::Whole(layout);
    let mut observations = Vec::new();
    let mut at_scoring_end = std::collections::HashMap::new();
    for (case, mode, factory, controlled) in [
        ("eager fallback control", ApproxMode::Normal, None, false),
        ("declined Fast", ApproxMode::Fast, None, false),
        ("factory Fast", ApproxMode::Fast, Some(whole), false),
        ("factory Full", ApproxMode::Normal, Some(whole), false),
        (
            "controlled factory Fast",
            ApproxMode::Fast,
            Some(whole),
            true,
        ),
    ] {
        let factory_owns_search = factory.is_some();
        let decline = Arc::new(DeclineScan::new(layout));
        let factory: Arc<dyn RabitScanFactory> = match factory {
            Some(factory) => Arc::new(factory),
            None => decline.clone(),
        };
        let control = controlled.then(|| Arc::new(NeverStop) as Arc<dyn PartitionSearchControl>);
        let (dataset, index) = open(
            &uri,
            uuid,
            session()
                .with_rabit_scan_factory(factory)
                .with_read_memory_limit(1 << 20),
        )
        .await;
        let native = rabit_index(&index);
        assert!(native.uses_rabit_plane_cache());
        dataset.session.set_index_cache_capacity(0).unwrap();
        let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 1);
        query.approx_mode = mode;
        let (partitions, distances) = index.find_partitions(&query).unwrap();
        let partition = partitions.value(0) as usize;
        let probes = Probes {
            partitions: Arc::new(partitions.slice(0, 1)),
            distances: Arc::new(distances.slice(0, 1)),
        };
        let budget = dataset.session.read_budget().unwrap();
        assert_eq!(budget.reserved_bytes(), 0);
        budget.reset_peak();
        let recorder = Arc::new(PlaneBudgetRecorder {
            budget: budget.clone(),
            samples: Mutex::default(),
        });
        let io = IoStats::with_recorder(recorder.clone());
        let metrics = Arc::new(PlaneBudgetMetrics {
            budgeted: BudgetedMetrics(budget.reader(QueryId::unique())),
            recorder: recorder.clone(),
            io: io.clone(),
        });
        let store = &dataset.table_state.storage;
        store.io_stats_incremental();
        // Scope the native prepare trace without a finite task-pool reservation.
        let trace = Arc::new(SearchTrace::default());
        let result = timeout(
            DEADLINE,
            trace.scope(async {
                let mut stream = probes
                    .search(&index, &query, Arc::new(NoFilter), control, metrics)
                    .await;
                let result = stream.try_next().await.unwrap().unwrap();
                assert!(stream.try_next().await.unwrap().is_none(), "{case}");
                result
            }),
        )
        .await
        .expect(case);
        assert_eq!(result.num_rows(), query.k, "{case}");
        assert_eq!(
            trace.prepared.lock().unwrap().len(),
            usize::from(!factory_owns_search),
            "{case}"
        );
        assert_eq!(
            decline.shared_calls.load(Ordering::Relaxed),
            usize::from(!factory_owns_search),
            "{case}"
        );
        let requests = store.io_stats_incremental().requests;
        let sign = code_reads(native, &requests, RABIT_CODE_COLUMN);
        let ex = code_reads(native, &requests, RABIT_BLOCKED_EX_CODE_COLUMN);
        assert!(!sign.is_empty(), "{case} must read sign codes");
        assert_eq!(
            !ex.is_empty(),
            mode != ApproxMode::Fast,
            "{case} ex code reads"
        );
        for plane in [0, 1] {
            let key = native.storage.plane_key(partition, plane);
            assert_eq!(
                native.raw_cache.peek_tier_with_key(&key).await,
                CacheTier::Absent,
                "{case} plane {plane}"
            );
        }
        assert_eq!(native.prepared_partitions.in_flight(), 0, "{case}");
        let remaining = budget.reserved_bytes();
        assert_eq!(
            remaining, 0,
            "{case} after releasing the prepared partition"
        );
        let samples = recorder.samples.lock().unwrap();
        let io_bytes = io.snapshot().bytes_read;
        assert!(io_bytes > 0 && !samples.before_reads.is_empty(), "{case}");
        let scoring = samples.at_scoring_end.expect(case);
        let peak = budget.stats().peak_reserved_bytes;
        observations.push(format!(
            "{case} sign ranges={}, ex ranges={}, I/O bytes={io_bytes}, before reads={:?}, at scoring end={scoring}, peak={peak}, remaining={remaining}",
            sign.len(), ex.len(), samples.before_reads,
        ));
        assert!(
            samples.before_reads.iter().all(|&bytes| bytes > 0),
            "{case} read before reserving\n{}",
            observations.join("\n")
        );
        at_scoring_end.insert(case, scoring);
    }
    // A factory reads the planes its built-in counterpart reads, so it holds
    // the same charge until scoring ends.
    let full = at_scoring_end["eager fallback control"];
    let signs = at_scoring_end["declined Fast"];
    let observations = observations.join("\n");
    assert!(signs > 0 && full > signs, "{observations}");
    assert_eq!(at_scoring_end["factory Full"], full, "{observations}");
    assert_eq!(at_scoring_end["factory Fast"], signs, "{observations}");
    assert_eq!(
        at_scoring_end["controlled factory Fast"], signs,
        "{observations}"
    );
}

struct NeverStop;

impl PartitionSearchControl for NeverStop {
    fn should_stop(&self) -> bool {
        false
    }
}

/// Keeps the context of the search it is given and answers it with no rows.
#[derive(Clone, Default)]
struct CaptureContext(Arc<Mutex<Option<Arc<RabitScanContext>>>>);

impl std::fmt::Debug for CaptureContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CaptureContext")
    }
}

impl RabitScanFactory for CaptureContext {
    fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait]
impl RabitScan for CaptureContext {
    fn cache_layout(&self) -> RabitCacheLayout {
        RabitCacheLayout::Planes
    }

    async fn search(&self, context: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
        *self.0.lock().unwrap() = Some(context);
        Ok(Some(RecordBatch::new_empty(
            lance_index::vector::VECTOR_RESULT_SCHEMA.clone(),
        )))
    }
}

/// Holds sign-stage CPU work, which records comparisons for a partition
/// scope, until the gate opens.
struct GatedSignMetrics {
    budgeted: BudgetedMetrics,
    entered: std::sync::atomic::AtomicBool,
    open: (Mutex<bool>, std::sync::Condvar),
}

impl MetricsCollector for GatedSignMetrics {
    fn record_parts_loaded(&self, _: usize) {}
    fn record_index_loads(&self, _: usize) {}
    fn record_comparisons(&self, _: usize) {
        self.entered.store(true, Ordering::SeqCst);
        let (open, opened) = &self.open;
        let _ = opened
            .wait_timeout_while(open.lock().unwrap(), DEADLINE, |open| !*open)
            .unwrap();
    }
    fn read_budget(&self) -> Option<BudgetReader> {
        self.budgeted.read_budget()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_sign_preparation_keeps_its_charge_until_cpu_work_ends() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let capture = CaptureContext::default();
    let (dataset, index) = open(
        dir.as_str(),
        uuid,
        session()
            .with_rabit_scan_factory(Arc::new(capture.clone()))
            .with_read_memory_limit(1 << 20),
    )
    .await;
    dataset.session.set_index_cache_capacity(0).unwrap();
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 1);
    let (partitions, distances) = index.find_partitions(&query).unwrap();
    let probes = Probes {
        partitions: Arc::new(partitions.slice(0, 1)),
        distances: Arc::new(distances.slice(0, 1)),
    };
    let budget = dataset.session.read_budget().unwrap().clone();
    let metrics = Arc::new(GatedSignMetrics {
        budgeted: BudgetedMetrics(budget.reader(QueryId::unique())),
        entered: false.into(),
        open: Default::default(),
    });
    let mut stream = probes
        .search(&index, &query, Arc::new(NoFilter), None, metrics.clone())
        .await;
    assert!(stream.try_next().await.unwrap().is_some());
    drop(stream);
    let context = capture.0.lock().unwrap().take().unwrap();
    let partition_id = context.partitions.value(0) as usize;
    let distance = context.centroid_distances.value(0);
    let preparing = tokio::spawn(async move {
        context
            .prepare_sign_partition_with_scope(partition_id, distance, RabitScanScope::Partition)
            .await
    });
    timeout(DEADLINE, async {
        while !metrics.entered.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    preparing.abort();
    let Err(error) = preparing.await else {
        panic!("the preparation must be cancelled");
    };
    assert!(error.is_cancelled());
    assert!(
        budget.reserved_bytes() > 0,
        "the cancelled preparation's CPU work still holds its sign plane"
    );

    let (open, opened) = &metrics.open;
    *open.lock().unwrap() = true;
    opened.notify_all();
    // The CPU work releases the charge when it drops the partition.
    timeout(DEADLINE, async {
        while budget.reserved_bytes() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn auto_residency_for_aligned_remote_planes_survives_reconstruction() {
    use super::super::aux_file_key;
    use super::native_storage_tests::search_global;
    use super::{
        Dimension, Float32Type, IndexType, IvfBuildParams, RQBuildParams, RecordBatchIterator,
        RowCount, Seed, VectorIndexParams, array, gen_batch,
    };
    use crate::index::loading::IvfIndexStateCacheKey;
    use lance_core::cache::CacheBackend;
    use lance_index::INDEX_FILE_NAME;
    use lance_index::vector::bq::planes::EntryColumns;
    use lance_index::vector::storage::resident_store_is_live;
    use lance_linalg::distance::DistanceType;

    async fn assert_store_released(file: &IndexFileKey) {
        // Concurrent cache checks can briefly upgrade every weak reference
        // in the process-wide resident store registry.
        timeout(DEADLINE, async {
            while resident_store_is_live(file) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("resident store must be released after dropping the index and cache");
    }

    // search_partitions returns heap iteration order. Compare the complete
    // id/distance pairs, and separately check the scanner's ranked result.
    async fn check_results(
        dataset: &Dataset,
        index: &Arc<dyn VectorIndex>,
        query: &Query,
    ) -> (Vec<u64>, Vec<u32>) {
        let candidates = search_global(index, query, Arc::new(NoFilter))
            .await
            .unwrap();
        let ranked = dataset
            .scan()
            .nearest("vector", query.key.as_ref(), query.k)
            .unwrap()
            .nprobes(2)
            .query_parallelism(query.query_parallelism)
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let pairs = |batch: &RecordBatch| {
            assert_eq!(batch.num_rows(), query.k);
            let (ids, distances) = result_bits(batch);
            let mut pairs: Vec<_> = ids.into_iter().zip(distances).collect();
            pairs.sort_unstable();
            assert!(pairs.windows(2).all(|pair| pair[0].0 != pair[1].0));
            pairs
        };
        assert_eq!(pairs(&candidates), pairs(&ranked));
        let result = result_bits(&ranked);
        assert!(
            result
                .1
                .windows(2)
                .all(|d| f32::from_bits(d[0]) <= f32::from_bits(d[1]))
        );
        result
    }

    // Real classic writer. Use explicit centroids and wide ex codes so the
    // two partitions have large gaps in the small-column projection.
    let dir = TempStrDir::default();
    let batch = gen_batch()
        .with_seed(Seed::from(1126))
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(128)),
        )
        .into_batch_rows(RowCount::from(16384))
        .unwrap();
    let vectors = batch["vector"].as_fixed_size_list();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        None,
    )
    .await
    .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(2, Arc::new(vectors.slice(0, 2))).unwrap(),
        RQBuildParams::new(5),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let meta = &indices[0];
    let uuid = meta.uuid;
    let store = dataset.storage_for_index(meta).await.unwrap();
    let index_dir = dataset.indice_files_dir(meta).unwrap();
    let aux = aux_file_key(&store, &index_dir, &uuid);
    let path = index_dir.join(uuid.to_string()).join(INDEX_FILE_NAME);
    let state_key = IvfIndexStateCacheKey::new(&uuid, &store.store_prefix, path.as_ref());
    drop(dataset);
    let mut query = lazy_test_query(vectors.value(17), 10, 2);
    // Use single-threaded sequential partition search on both comparison paths so
    // concurrent `shared_bound` tightening cannot drop a borderline row across runs.
    query.query_parallelism = 1;
    let mut reference = None;
    let mut portable = None;
    let backend = Arc::new(QuickCacheBackend::with_shard_policy(
        32 << 20,
        QuickCacheShardPolicy::Single,
    ));
    use OriginLatencyClass::{High, Low};
    use RabitCacheLayout::{Partition, Planes};
    use ResidentColumnsSetting::{Auto, Off, On};
    for (layout, origin, setting, resident) in [
        (None, High, Auto, false),
        (Some(Partition), High, Auto, false),
        (Some(Planes), Low, Auto, true),
        (Some(Planes), High, On, true),
        (Some(Planes), High, Auto, false),
        (Some(Planes), High, Off, false),
        (Some(Planes), High, Auto, false),
        (Some(Planes), High, On, true),
    ] {
        let mut session =
            Session::with_index_cache_backend(backend.clone(), 4 << 20, Arc::default())
                .with_index_origin_latency(Some(origin))
                .with_index_resident_columns(setting);
        if let Some(layout) = layout {
            session = session.with_rabit_scan_factory(Arc::new(DeclineScan::new(layout)));
        }
        let (dataset, index) = open(dir.as_str(), uuid, session).await;
        let native = rabit_index(&index);
        assert_eq!(
            native.resident_columns_enabled(),
            resident,
            "{layout:?} {origin:?} {setting:?}"
        );
        assert_eq!(
            native.entry_columns(),
            if resident {
                EntryColumns::Codes
            } else {
                EntryColumns::All
            }
        );
        let cached = dataset.index_cache.get_with_key(&state_key).await.unwrap();
        if let Some(first) = &portable {
            assert!(Arc::ptr_eq(first, &cached), "portable state replaced");
        } else {
            portable = Some(cached);
        }
        let bits = check_results(&dataset, &index, &query).await;
        assert_eq!(&bits, reference.get_or_insert_with(|| bits.clone()));
    }
    drop(portable);
    drop(backend);

    // Reopen the same file without a portable entry, including the case
    // where the store cannot be admitted. On still owns its oversized store.
    for (capacity, setting, resident) in [
        (32 << 20, Auto, false),
        (64 << 10, Auto, false),
        (64 << 10, On, true),
    ] {
        assert_store_released(&aux).await;
        let backend = Arc::new(QuickCacheBackend::with_shard_policy(
            capacity,
            QuickCacheShardPolicy::Single,
        ));
        let session = Session::with_index_cache_backend(backend.clone(), 4 << 20, Arc::default())
            .with_index_origin_latency(Some(High))
            .with_index_resident_columns(setting)
            .with_rabit_scan_factory(Arc::new(DeclineScan::new(Planes)));
        let (dataset, index) = open(dir.as_str(), uuid, session).await;
        let native = rabit_index(&index);
        let size = native.resident_store_size().unwrap();
        assert_eq!(
            size.charge <= backend.max_entry_bytes().unwrap(),
            capacity == 32 << 20
        );
        assert_eq!(native.resident_columns_enabled(), resident);
        assert_eq!(
            native.storage.resident_columns().loaded_bytes(),
            resident.then_some(size.bytes)
        );
        assert_eq!(resident_store_is_live(&aux), resident);
        assert_eq!(
            Some(check_results(&dataset, &index, &query).await),
            reference
        );
    }
    assert_store_released(&aux).await;
}

#[tokio::test]
async fn auto_residency_preserves_matrix_rotation_cache_budget() {
    use super::super::IVFPartitionKey;
    use super::native_storage_tests::search_global;
    use super::{
        Dimension, Float32Type, IndexType, IvfBuildParams, RQBuildParams, RQRotationType,
        RecordBatchIterator, RowCount, Seed, VectorIndexParams, array, gen_batch,
    };
    use lance_core::cache::CacheBackend;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::bq::partition_codes::PartitionCodesKey;
    use lance_index::vector::bq::planes::EntryColumns;
    use lance_index::vector::flat::index::FlatIndex;
    use lance_linalg::distance::DistanceType;

    const DIM: usize = 256;
    const NLIST: usize = 8;
    const ROWS: usize = 8192;
    const PROBE_CACHE_BYTES: usize = 64 << 20;

    let batch = gen_batch()
        .with_seed(Seed::from(2519))
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(DIM as u32)),
        )
        .into_batch_rows(RowCount::from(ROWS as u64))
        .unwrap();
    let vectors = batch["vector"].as_fixed_size_list();
    let centroids = Arc::new(vectors.slice(0, NLIST));

    async fn build_dataset(
        uri: &str,
        batch: &RecordBatch,
        centroids: Arc<arrow_array::FixedSizeListArray>,
        rotation: RQRotationType,
    ) -> Uuid {
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            uri,
            None,
        )
        .await
        .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(NLIST, centroids).unwrap(),
            RQBuildParams::with_rotation_type(5, rotation),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        dataset.load_indices().await.unwrap()[0].uuid
    }

    let dir_fast = TempStrDir::default();
    let uuid_fast = build_dataset(
        dir_fast.as_str(),
        &batch,
        centroids.clone(),
        RQRotationType::Fast,
    )
    .await;
    let dir_matrix = TempStrDir::default();
    let uuid_matrix = build_dataset(
        dir_matrix.as_str(),
        &batch,
        centroids,
        RQRotationType::Matrix,
    )
    .await;

    // Confirm the physical layout is fragmented enough that `Fast` rotation
    // defers small columns under `High` + `Auto`.
    let fast_session = Session::with_index_cache_backend(
        Arc::new(QuickCacheBackend::with_shard_policy(
            PROBE_CACHE_BYTES,
            QuickCacheShardPolicy::Single,
        )),
        4 << 20,
        Arc::default(),
    )
    .with_index_origin_latency(Some(OriginLatencyClass::High))
    .with_index_resident_columns(ResidentColumnsSetting::Auto);
    let (_fast_ds, fast_index) = open(dir_fast.as_str(), uuid_fast, fast_session).await;
    assert!(
        !rabit_index(&fast_index).resident_columns_enabled(),
        "companion Fast index must be fragmented and defer under High + Auto"
    );

    // Under `High` + `Auto`, `Matrix` rotation preserves resident small columns
    // across `None`, `Partition`, and `Planes` layouts.
    for layout in [
        None,
        Some(RabitCacheLayout::Partition),
        Some(RabitCacheLayout::Planes),
    ] {
        let mut s = Session::with_index_cache_backend(
            Arc::new(QuickCacheBackend::with_shard_policy(
                PROBE_CACHE_BYTES,
                QuickCacheShardPolicy::Single,
            )),
            4 << 20,
            Arc::default(),
        )
        .with_index_origin_latency(Some(OriginLatencyClass::High))
        .with_index_resident_columns(ResidentColumnsSetting::Auto);
        if let Some(layout) = layout {
            s = s.with_rabit_scan_factory(Arc::new(DeclineScan::new(layout)));
        }
        let (_ds, index) = open(dir_matrix.as_str(), uuid_matrix, s).await;
        let native = rabit_index(&index);
        assert!(
            native.resident_columns_enabled(),
            "Matrix rotation must preserve residency under High + Auto ({layout:?})"
        );
        assert_eq!(native.entry_columns(), EntryColumns::Codes);
        assert!(native.caches_partition_codes());
        assert_eq!(
            native.uses_rabit_plane_cache(),
            layout == Some(RabitCacheLayout::Planes)
        );
    }

    let mut query = lazy_test_query(vectors.value(17), 10, NLIST);
    query.query_parallelism = 1;
    let sorted_pairs = |batch: &RecordBatch| {
        let (ids, distances) = result_bits(batch);
        let mut pairs: Vec<_> = ids.into_iter().zip(distances).collect();
        pairs.sort_unstable();
        pairs
    };

    // Measure the actual warm cache weight of `Auto` (`PartitionCodes` +
    // `ResidentColumnStore` + `IvfIndexState`) versus `Off` (8 full
    // `PartitionEntry` items + `IvfIndexState`). Choosing the midpoint keeps the
    // regression budget independent of process-wide `LANCE_CPU_THREADS`
    // scratch-pool accounting inside `IvfIndexState`.
    let auto_warm_bytes = {
        let probe_backend = Arc::new(QuickCacheBackend::with_shard_policy(
            PROBE_CACHE_BYTES,
            QuickCacheShardPolicy::Single,
        ));
        let s = Session::with_index_cache_backend(probe_backend.clone(), 4 << 20, Arc::default())
            .with_index_origin_latency(Some(OriginLatencyClass::High))
            .with_index_resident_columns(ResidentColumnsSetting::Auto);
        let (_ds, index) = open(dir_matrix.as_str(), uuid_matrix, s).await;
        let _ = search_global(&index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        let native = rabit_index(&index);
        for pid in 0..NLIST {
            assert_eq!(
                native
                    .raw_cache
                    .peek_tier_with_key(&PartitionCodesKey { partition: pid })
                    .await,
                CacheTier::Resident
            );
        }
        probe_backend.size_bytes().await
    };
    let off_warm_bytes = {
        let probe_backend = Arc::new(QuickCacheBackend::with_shard_policy(
            PROBE_CACHE_BYTES,
            QuickCacheShardPolicy::Single,
        ));
        let s = Session::with_index_cache_backend(probe_backend.clone(), 4 << 20, Arc::default())
            .with_index_origin_latency(Some(OriginLatencyClass::High))
            .with_index_resident_columns(ResidentColumnsSetting::Off);
        let (_ds, index) = open(dir_matrix.as_str(), uuid_matrix, s).await;
        let _ = search_global(&index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        let native = rabit_index(&index);
        for pid in 0..NLIST {
            assert_eq!(
                native
                    .index_cache
                    .peek_tier_with_key(&IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(pid))
                    .await,
                CacheTier::Resident
            );
        }
        probe_backend.size_bytes().await
    };
    let expected_matrix_overhead = NLIST * DIM * DIM * std::mem::size_of::<f32>();
    assert!(
        off_warm_bytes >= auto_warm_bytes + expected_matrix_overhead / 2,
        "full PartitionEntry must carry per-partition rotate_mat overhead \
         (auto={auto_warm_bytes}, off={off_warm_bytes}, matrix={expected_matrix_overhead})"
    );
    let cache_budget_bytes = auto_warm_bytes + (off_warm_bytes - auto_warm_bytes) / 2;

    // With `Auto` (`PartitionCodes`), all 8 partitions stay warm inside the
    // midpoint cache budget across `scan = None` and `RabitCacheLayout::Partition`,
    // serving repeat queries with zero storage reads.
    let mut expected_pairs = None;
    for layout in [None, Some(RabitCacheLayout::Partition)] {
        let mut s = Session::with_index_cache_backend(
            Arc::new(QuickCacheBackend::with_shard_policy(
                cache_budget_bytes,
                QuickCacheShardPolicy::Single,
            )),
            4 << 20,
            Arc::default(),
        )
        .with_index_origin_latency(Some(OriginLatencyClass::High))
        .with_index_resident_columns(ResidentColumnsSetting::Auto);
        if let Some(layout) = layout {
            s = s.with_rabit_scan_factory(Arc::new(DeclineScan::new(layout)));
        }
        let (ds, index) = open(dir_matrix.as_str(), uuid_matrix, s).await;
        let native = rabit_index(&index);
        let store = &ds.table_state.storage;

        let first = search_global(&index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        let pairs = sorted_pairs(&first);
        assert_eq!(pairs.len(), query.k);
        assert_eq!(&pairs, expected_pairs.get_or_insert_with(|| pairs.clone()));

        for pid in 0..NLIST {
            assert_eq!(
                native
                    .raw_cache
                    .peek_tier_with_key(&PartitionCodesKey { partition: pid })
                    .await,
                CacheTier::Resident,
                "partition {pid} PartitionCodes must stay warm under Auto ({layout:?})"
            );
        }

        store.io_stats_incremental();
        let second = search_global(&index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        assert_eq!(sorted_pairs(&second), pairs);
        assert_eq!(
            store.io_stats_incremental().read_bytes,
            0,
            "warm repeat search under Auto must issue zero storage reads ({layout:?})"
        );
    }

    // Contrast: forcing `Off` caches full `PartitionEntry` items that duplicate
    // the 256 KiB `rotate_mat` charge per partition, overflowing the same
    // midpoint cache budget and forcing repeat storage reads.
    let off_session = Session::with_index_cache_backend(
        Arc::new(QuickCacheBackend::with_shard_policy(
            cache_budget_bytes,
            QuickCacheShardPolicy::Single,
        )),
        4 << 20,
        Arc::default(),
    )
    .with_index_origin_latency(Some(OriginLatencyClass::High))
    .with_index_resident_columns(ResidentColumnsSetting::Off);
    let (ds_off, index_off) = open(dir_matrix.as_str(), uuid_matrix, off_session).await;
    let native_off = rabit_index(&index_off);
    assert!(!native_off.resident_columns_enabled());
    assert!(!native_off.caches_partition_codes());

    let first_off = search_global(&index_off, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    assert_eq!(Some(sorted_pairs(&first_off)), expected_pairs);

    let mut resident_entries = 0usize;
    for pid in 0..NLIST {
        if native_off
            .index_cache
            .peek_tier_with_key(&IVFPartitionKey::<FlatIndex, RabitQuantizer>::new(pid))
            .await
            == CacheTier::Resident
        {
            resident_entries += 1;
        }
    }
    assert!(
        resident_entries < NLIST,
        "full PartitionEntry with per-partition rotate_mat must overflow the midpoint budget \
         (got {resident_entries}/{NLIST} resident, budget={cache_budget_bytes})"
    );

    ds_off.table_state.storage.io_stats_incremental();
    let second_off = search_global(&index_off, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    assert_eq!(Some(sorted_pairs(&second_off)), expected_pairs);
    assert!(
        ds_off.table_state.storage.io_stats_incremental().read_bytes > 0,
        "overflowed PartitionEntry cache must repeat remote reads"
    );
}
