// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BinaryHeap;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::Duration;

use arrow_array::{Float32Array, UInt32Array, cast::AsArray};
use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use lance_core::{Error, Result};
use lance_index::metrics::MetricsCollector;
use lance_index::prefilter::PreFilter;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::vector::storage::{ExIndex, ResidentColumnsSetting};
use lance_io::scheduler::IoStats;
use lance_linalg::distance::DistanceType;
use lance_select::RowAddrMask;
use rstest::rstest;
use tokio::sync::{Notify, Semaphore};
use tokio::time::timeout;

use super::super::rabit_scan::{RabitCacheLayout, RabitScanContext, RabitScanScope};
use super::native_resident_tests::open_with_session;
use super::native_scan_tests::NativeScanFactory;
use super::native_storage_tests::{lazy_test_query, native_fixture};
use super::*;
use crate::index::vector::VectorIndexParams;
use crate::session::Session;
use crate::utils::test::copy_test_data_to_tmp;

struct CountingIoMetrics {
    io: IoStats,
    parts_loaded: AtomicUsize,
}

impl CountingIoMetrics {
    fn new() -> Self {
        Self {
            io: IoStats::new(),
            parts_loaded: AtomicUsize::new(0),
        }
    }

    fn parts_loaded(&self) -> usize {
        self.parts_loaded.load(Ordering::Relaxed)
    }
}

impl MetricsCollector for CountingIoMetrics {
    fn record_parts_loaded(&self, num_parts: usize) {
        self.parts_loaded.fetch_add(num_parts, Ordering::Relaxed);
    }

    fn record_index_loads(&self, _num_indexes: usize) {}

    fn record_comparisons(&self, _num_comparisons: usize) {}

    fn io_stats(&self) -> Option<IoStats> {
        Some(self.io.clone())
    }
}

struct GatedEmptyFilter {
    entered: Notify,
    ready: Semaphore,
    is_ready: AtomicBool,
}

impl GatedEmptyFilter {
    fn pending() -> Self {
        Self {
            entered: Notify::new(),
            ready: Semaphore::new(0),
            is_ready: AtomicBool::new(false),
        }
    }

    fn ready_now() -> Self {
        let filter = Self::pending();
        filter.release();
        filter
    }

    fn release(&self) {
        self.is_ready.store(true, Ordering::Release);
        self.ready.close();
    }
}

#[async_trait]
impl PreFilter for GatedEmptyFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.entered.notify_one();
        let _ = self.ready.acquire().await;
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        self.is_ready.load(Ordering::Acquire)
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        assert!(
            self.is_ready.load(Ordering::Acquire),
            "mask called before wait_for_ready"
        );
        Arc::new(RowAddrMask::allow_nothing())
    }

    fn filter_row_ids<'a>(&self, _row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        Vec::new()
    }
}

/// Accepting `RabitScan::search` strategies (`Whole` and `Survivors`) on a cold
/// cache with a pending empty prefilter must return without reading any
/// partition or plane bytes.
#[rstest]
#[case::whole_partition(NativeScanFactory::Whole(RabitCacheLayout::Partition))]
#[case::whole_planes(NativeScanFactory::Whole(RabitCacheLayout::Planes))]
#[case::survivors_compact(NativeScanFactory::Survivors(ExIndex::Compact, RabitScanScope::Query))]
#[tokio::test]
async fn accepting_rabit_scan_empty_prefilter_skips_all_reads(#[case] strategy: NativeScanFactory) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let session = Session::default().with_rabit_scan_factory(Arc::new(strategy));
    let dataset = open_with_session(dir.as_str(), session).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
    let (partitions, dists) = index.find_partitions(&query).unwrap();
    let nprobes = partitions.len();
    assert!(nprobes > 0);

    let filter = Arc::new(GatedEmptyFilter::pending());
    let metrics = Arc::new(CountingIoMetrics::new());
    let store = &dataset.table_state.object_store;
    store.io_stats_incremental();

    let search = index.clone().search_partitions(
        query,
        Arc::new(partitions),
        Arc::new(dists),
        0,
        nprobes,
        filter.clone(),
        None,
        metrics.clone(),
    );
    let release = async {
        filter.entered.notified().await;
        // No partition read may have started before readiness completes.
        assert_eq!(metrics.parts_loaded(), 0);
        assert_eq!(metrics.io.snapshot().bytes_read, 0);
        filter.release();
    };
    let (stream, ()) = timeout(Duration::from_secs(10), async {
        tokio::join!(search, release)
    })
    .await
    .expect("search must complete once filter releases");
    let batches = stream.unwrap().try_collect::<Vec<_>>().await.unwrap();
    assert!(batches.is_empty());
    assert_eq!(metrics.parts_loaded(), 0);
    assert_eq!(metrics.io.snapshot().bytes_read, 0);
    assert_eq!(store.io_stats_incremental().read_bytes, 0);
}

/// Invalid RaBitQ candidate budgets (`refine_factor = Some(0)` and
/// `k * refine_factor` overflow) must continue returning `InvalidInput` even
/// when the prefilter selects nothing.
#[rstest]
#[case::zero_refine(8, Some(0), "refine_factor=0")]
#[case::overflow_refine(usize::MAX, Some(2), "candidate count overflow")]
#[tokio::test]
async fn rabit_scan_empty_prefilter_preserves_invalid_budget_errors(
    #[case] k: usize,
    #[case] refine_factor: Option<u32>,
    #[case] expected_msg: &str,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let strategy = NativeScanFactory::Survivors(ExIndex::Compact, RabitScanScope::Query);
    let session = Session::default().with_rabit_scan_factory(Arc::new(strategy));
    let dataset = open_with_session(dir.as_str(), session).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), k, 2);
    query.refine_factor = refine_factor;
    let (partitions, dists) = index.find_partitions(&query).unwrap();
    let nprobes = partitions.len();
    let filter = Arc::new(GatedEmptyFilter::ready_now());
    let metrics = Arc::new(CountingIoMetrics::new());

    let err = index
        .search_partitions(
            query,
            Arc::new(partitions),
            Arc::new(dists),
            0,
            nprobes,
            filter,
            None,
            metrics.clone(),
        )
        .await
        .err()
        .expect("expected InvalidInput error");
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
    assert!(
        err.to_string().contains(expected_msg),
        "expected error containing {expected_msg:?}, got: {err}"
    );
    assert_eq!(metrics.parts_loaded(), 0);
    assert_eq!(metrics.io.snapshot().bytes_read, 0);
}

/// Direct `RabitScanContext::prepare_partition` and `score_partition` on an
/// empty ready prefilter skip all reads while still validating partition IDs.
#[tokio::test]
async fn rabit_scan_prepare_partition_empty_prefilter_skips_reads_and_validates_id() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 2);
    let (partitions, dists) = index.find_partitions(&query).unwrap();
    let num_parts = index.total_partitions();
    let metrics = Arc::new(CountingIoMetrics::new());
    let filter: Arc<dyn PreFilter> = Arc::new(GatedEmptyFilter::ready_now());

    #[derive(Debug)]
    struct DirectPrepareStrategy {
        invalid_part_id: usize,
        saw_invalid_err: Arc<AtomicBool>,
    }
    impl super::super::rabit_scan::RabitScanFactory for DirectPrepareStrategy {
        fn create(
            &self,
            _: &lance_index::vector::storage::IndexFileKey,
            _: lance_index::vector::storage::OriginLatencyClass,
        ) -> Result<Arc<dyn super::super::rabit_scan::RabitScan>> {
            Ok(Arc::new(Self {
                invalid_part_id: self.invalid_part_id,
                saw_invalid_err: self.saw_invalid_err.clone(),
            }))
        }
    }
    #[async_trait]
    impl super::super::rabit_scan::RabitScan for DirectPrepareStrategy {
        fn cache_layout(&self) -> RabitCacheLayout {
            RabitCacheLayout::Planes
        }
        async fn search(&self, _: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
            Ok(None)
        }
        fn search_partition_stream(
            &self,
            context: Arc<RabitScanContext>,
        ) -> Result<Option<datafusion::physical_plan::SendableRecordBatchStream>> {
            let invalid_part_id = self.invalid_part_id;
            let saw_invalid_err = self.saw_invalid_err.clone();
            let stream = futures::stream::iter(context.probes.clone()).then(move |rank| {
                let context = context.clone();
                let saw_invalid_err = saw_invalid_err.clone();
                async move {
                    context.pre_filter.wait_for_ready().await?;
                    if rank == context.probes.start {
                        let invalid = context.prepare_partition(invalid_part_id, 0.0).await;
                        saw_invalid_err.store(invalid.is_err(), Ordering::Release);
                    }
                    let part_id = context.partitions.value(rank) as usize;
                    let dist = context.centroid_distances.value(rank);
                    let prepared = context.prepare_partition(part_id, dist).await?;
                    let mut heap = BinaryHeap::new();
                    context.score_partition(prepared, &mut heap)?;
                    Ok(context.finish(heap)?)
                }
            });
            Ok(Some(Box::pin(
                datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                    lance_index::vector::VECTOR_RESULT_SCHEMA.clone(),
                    stream,
                ),
            )))
        }
    }

    struct NoStopControl;
    impl lance_index::vector::PartitionSearchControl for NoStopControl {
        fn should_stop(&self) -> bool {
            false
        }
        fn record_batch(&self, _: &RecordBatch) {}
    }

    let saw_invalid_err = Arc::new(AtomicBool::new(false));
    let session = Session::default().with_rabit_scan_factory(Arc::new(DirectPrepareStrategy {
        invalid_part_id: num_parts + 10,
        saw_invalid_err: saw_invalid_err.clone(),
    }));
    let dataset = open_with_session(dir.as_str(), session).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let store = &dataset.table_state.object_store;
    store.io_stats_incremental();

    let batches = index
        .search_partitions(
            query,
            Arc::new(partitions),
            Arc::new(dists),
            0,
            2,
            filter,
            Some(Arc::new(NoStopControl)),
            metrics.clone(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(batches.len(), 2);
    assert!(batches.iter().all(|b| b.num_rows() == 0));
    assert!(saw_invalid_err.load(Ordering::Acquire));
    assert_eq!(metrics.parts_loaded(), 0);
    assert_eq!(metrics.io.snapshot().bytes_read, 0);
    assert_eq!(store.io_stats_incremental().read_bytes, 0);
}

/// Direct `search_partitions` and `search_partitions_batch` on cold IVF_RQ with
/// an empty prefilter perform zero partition reads while still rejecting
/// out-of-range partition IDs.
#[tokio::test]
async fn search_partitions_and_batch_empty_prefilter_zero_reads_and_validates_ids() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let dataset = open_with_session(dir.as_str(), Session::default()).await;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let key = batch["vector"].as_fixed_size_list().value(0);
    let query = lazy_test_query(key.clone(), 8, 4);
    let (partitions, dists) = index.find_partitions(&query).unwrap();
    let nprobes = partitions.len();
    let total_parts = index.total_partitions();
    let store = &dataset.table_state.object_store;
    store.io_stats_incremental();

    // 1. Valid partition IDs -> zero reads on both single and batch paths.
    let metrics = Arc::new(CountingIoMetrics::new());
    let single_batches = index
        .clone()
        .search_partitions(
            query.clone(),
            Arc::new(partitions.clone()),
            Arc::new(dists.clone()),
            0,
            nprobes,
            Arc::new(GatedEmptyFilter::ready_now()),
            None,
            metrics.clone(),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(single_batches.is_empty());
    assert_eq!(metrics.parts_loaded(), 0);
    assert_eq!(metrics.io.snapshot().bytes_read, 0);

    let batch_key = arrow_select::concat::concat(&[key.as_ref(), key.as_ref()]).unwrap();
    let mut batch_query = query.clone();
    batch_query.key = batch_key;
    let batch_results = index
        .clone()
        .search_partitions_batch(
            batch_query.clone(),
            vec![Arc::new(partitions.clone()), Arc::new(partitions)],
            vec![Arc::new(dists.clone()), Arc::new(dists)],
            Arc::new(GatedEmptyFilter::ready_now()),
            metrics.clone(),
        )
        .await
        .unwrap();
    assert_eq!(batch_results.len(), 2);
    assert!(batch_results.iter().all(|b| b.num_rows() == 0));
    assert_eq!(metrics.parts_loaded(), 0);
    assert_eq!(metrics.io.snapshot().bytes_read, 0);
    assert_eq!(store.io_stats_incremental().read_bytes, 0);

    // 2. Out-of-range partition ID must still fail with exact Error::Index even
    // on empty prefilter (covers resident rabit_direct path).
    let bad_parts = Arc::new(UInt32Array::from(vec![total_parts as u32 + 5]));
    let bad_dists = Arc::new(Float32Array::from(vec![0.1]));
    let single_err = index
        .clone()
        .search_partitions(
            query.clone(),
            bad_parts.clone(),
            bad_dists.clone(),
            0,
            1,
            Arc::new(GatedEmptyFilter::ready_now()),
            None,
            metrics.clone(),
        )
        .await
        .err()
        .expect("expected out of range/bounds error");
    assert!(
        matches!(single_err, Error::Index { .. }),
        "expected Error::Index, got {single_err:?}"
    );
    assert!(
        single_err.to_string().contains("out of range")
            || single_err.to_string().contains("out of bounds"),
        "unexpected error: {single_err}"
    );
    let batch_err = index
        .search_partitions_batch(
            batch_query.clone(),
            vec![bad_parts.clone(), bad_parts.clone()],
            vec![bad_dists.clone(), bad_dists.clone()],
            Arc::new(GatedEmptyFilter::ready_now()),
            metrics.clone(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(batch_err, Error::Index { .. }),
        "expected Error::Index, got {batch_err:?}"
    );
    assert!(
        batch_err.to_string().contains("out of range")
            || batch_err.to_string().contains("out of bounds"),
        "unexpected error: {batch_err}"
    );

    // 3. Non-resident IVF_RQ (`partition_search` path) also returns Error::Index.
    let non_resident_ds = open_with_session(
        dir.as_str(),
        Session::default().with_index_resident_columns(ResidentColumnsSetting::Off),
    )
    .await;
    let non_resident_idx = non_resident_ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let nr_single_err = non_resident_idx
        .clone()
        .search_partitions(
            query.clone(),
            bad_parts.clone(),
            bad_dists.clone(),
            0,
            1,
            Arc::new(GatedEmptyFilter::ready_now()),
            None,
            metrics.clone(),
        )
        .await
        .err()
        .expect("expected out of range error");
    assert!(
        matches!(nr_single_err, Error::Index { .. }),
        "expected Error::Index for non-resident single, got {nr_single_err:?}"
    );
    assert!(
        nr_single_err.to_string().contains("out of range"),
        "unexpected error: {nr_single_err}"
    );
    let nr_batch_err = non_resident_idx
        .search_partitions_batch(
            batch_query.clone(),
            vec![bad_parts.clone(), bad_parts.clone()],
            vec![bad_dists.clone(), bad_dists.clone()],
            Arc::new(GatedEmptyFilter::ready_now()),
            metrics.clone(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(nr_batch_err, Error::Index { .. }),
        "expected Error::Index for non-resident batch, got {nr_batch_err:?}"
    );
    assert!(
        nr_batch_err.to_string().contains("out of range"),
        "unexpected error: {nr_batch_err}"
    );

    // 4. Plane-cache RaBitQ (`RabitCacheLayout::Planes`) must preserve
    // Error::InvalidInput on out-of-range partition IDs for both single and batch.
    let plane_session = Session::default().with_rabit_scan_factory(Arc::new(
        NativeScanFactory::Survivors(ExIndex::Compact, RabitScanScope::Query),
    ));
    let plane_ds = open_with_session(dir.as_str(), plane_session).await;
    let plane_idx = plane_ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let plane_single_err = plane_idx
        .clone()
        .search_partitions(
            query,
            bad_parts.clone(),
            bad_dists.clone(),
            0,
            1,
            Arc::new(GatedEmptyFilter::ready_now()),
            None,
            metrics.clone(),
        )
        .await
        .err()
        .expect("expected plane-cache single out of range error");
    assert!(
        matches!(plane_single_err, Error::InvalidInput { .. }),
        "expected Error::InvalidInput for plane-cache single, got {plane_single_err:?}"
    );
    assert!(
        plane_single_err.to_string().contains("out of range"),
        "unexpected error: {plane_single_err}"
    );
    let plane_batch_err = plane_idx
        .search_partitions_batch(
            batch_query,
            vec![bad_parts.clone(), bad_parts],
            vec![bad_dists.clone(), bad_dists],
            Arc::new(GatedEmptyFilter::ready_now()),
            metrics,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(plane_batch_err, Error::InvalidInput { .. }),
        "expected Error::InvalidInput for plane-cache batch, got {plane_batch_err:?}"
    );
    assert!(
        plane_batch_err.to_string().contains("out of range"),
        "unexpected error: {plane_batch_err}"
    );
}

/// Direct `search_in_partition_with_candidates` on `IVF_HNSW_SQ` must keep
/// validating `ef < candidate_limit` even when the prefilter selects nothing.
#[tokio::test]
async fn hnsw_quantized_candidates_empty_prefilter_preserves_ef_validation() {
    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(16)),
        )
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_hnsw_sq_params(
        DistanceType::L2,
        IvfBuildParams::new(2),
        HnswBuildParams::default(),
        SQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let key: ArrayRef = Arc::new(Float32Array::from(vec![0.1_f32; 16]));
    let mut query = lazy_test_query(key, 10, 1);
    query.ef = Some(2);
    let err = index
        .search_in_partition_with_candidates(
            0,
            &query,
            Arc::new(GatedEmptyFilter::ready_now()),
            &NoOpMetricsCollector,
            20,
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("ef"),
        "expected ef validation error, got: {err}"
    );
}

/// Legacy `v0.11.0/legacy_hnsw_sq` (`supports_prepared_partition_search() == false`)
/// must preserve its existing `ef < k` error even under an empty prefilter.
#[tokio::test]
async fn legacy_hnsw_sq_empty_prefilter_preserves_ef_validation() {
    let test_dir = copy_test_data_to_tmp("v0.11.0/legacy_hnsw_sq").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!index.supports_prepared_partition_search());

    let first = dataset
        .scan()
        .project(&["vector"])
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = first["vector"].as_fixed_size_list().value(0);
    let mut scan = dataset.scan();
    scan.nearest("vector", query.as_ref(), 20)
        .unwrap()
        .ef(5)
        .prefilter(true)
        .filter("id < -1")
        .unwrap();
    let err = scan.try_into_batch().await.unwrap_err();
    assert!(
        err.to_string().contains("ef"),
        "expected legacy HNSW ef validation error, got: {err}"
    );
}
