// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use arrow::array::AsArray;
use arrow_array::{Float32Array, RecordBatch, UInt32Array};
use async_trait::async_trait;
use datafusion::physical_plan::SendableRecordBatchStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::cache::{QuickCacheBackend, QuickCacheShardPolicy};
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::INDEX_AUXILIARY_FILE_NAME;
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::prefilter::{NoFilter, PreFilter};
use lance_index::vector::bq::storage::{RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN};
use lance_index::vector::storage::{IndexFileKey, OriginLatencyClass, VectorStore};
use lance_index::vector::{ApproxMode, PartitionSearchControl, Query};
use lance_io::object_store::ObjectStoreParams;
use lance_io::utils::tracking_store::IoRequestRecord;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;
use rstest::rstest;
use tokio::sync::{Barrier, Semaphore};
use tokio::time::timeout;
use uuid::Uuid;

use super::super::partition_search::test_observation::SearchTrace;
use super::super::rabit_scan::{
    RabitCacheLayout, RabitIndex, RabitScan, RabitScanContext, RabitScanFactory,
};
use super::native_storage_tests::{lazy_test_query, native_fixture, result_bits};
use super::{PartitionCoverageTestFilter, row_ids_matching};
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
        .with_store_params(ObjectStoreParams {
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
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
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
    let store = &dataset.table_state.object_store;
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
    let cold_store = &cold_dataset.table_state.object_store;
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
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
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
    let store = &dataset.table_state.object_store;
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
            &(indices)
                .iter()
                .cloned()
                .map(crate::utils::test::index_entry)
                .collect::<Vec<_>>(),
            None,
        ))
    };
    let expected = probes
        .single_result(
            &baseline,
            &query,
            filter(
                &ordinary,
                &ordinary
                    .load_indices()
                    .await
                    .unwrap()
                    .iter()
                    .map(|entry| entry.metadata.clone())
                    .collect::<Vec<_>>(),
            ),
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
        .single_result(
            &index,
            &query,
            filter(
                &dataset,
                &indices
                    .iter()
                    .map(|entry| entry.metadata.clone())
                    .collect::<Vec<_>>(),
            ),
            None,
        )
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
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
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
