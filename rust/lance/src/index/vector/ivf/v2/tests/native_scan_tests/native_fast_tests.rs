// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BinaryHeap;
use std::iter::repeat_n;
use std::num::NonZeroUsize;
use std::time::Duration;

use futures::future::BoxFuture;
use lance_core::cache::{CacheBackend, CacheCodecImpl};
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, with_compute_concurrency};
use lance_index::metrics::MetricsCollector;
use lance_index::vector::bq::planes::{EntryColumns, PlaneBatch};
use lance_index::vector::graph::{OrderedFloat, OrderedNode};
use lance_index::vector::storage::{
    QueryScratch, QueryScratchPool, RabitRawQueryContext, ResidentAttach,
};
use tokio::sync::Semaphore;
use tokio::time::timeout;

use super::super::super::partition_search::test_observation::{ChunkTrace, SearchTrace};
use super::super::super::partition_search::{
    self, BatchPartition, PartitionSearchRequest, PartitionSearchSource, PreparedPartition,
};
use super::super::super::rabit_scan::{RabitScan, RabitScanContext, RabitScanFactory};
use super::super::{PartitionCoverageTestFilter, row_ids_matching};
use super::*;
use crate::session::ResidentColumnsSetting;

#[path = "native_fast_config_tests.rs"]
mod native_fast_config_tests;

#[derive(Debug, Clone, Copy)]
enum Dispatch {
    Accept,
    Error,
    Decline,
}

#[derive(Debug, Clone)]
struct ProbeStrategy {
    dispatch: Dispatch,
    layout: RabitCacheLayout,
    global_calls: Arc<AtomicUsize>,
    controlled_calls: Arc<AtomicUsize>,
}

impl ProbeStrategy {
    fn new(dispatch: Dispatch, layout: RabitCacheLayout) -> Arc<Self> {
        Arc::new(Self {
            dispatch,
            layout,
            global_calls: Arc::default(),
            controlled_calls: Arc::default(),
        })
    }

    async fn open(
        self: &Arc<Self>,
        uri: &str,
        dataset: &Dataset,
    ) -> (Dataset, Arc<dyn VectorIndex>) {
        self.open_in_session(
            uri,
            dataset,
            Session::default().with_index_resident_columns(ResidentColumnsSetting::Off),
        )
        .await
    }

    async fn open_in_session(
        self: &Arc<Self>,
        uri: &str,
        dataset: &Dataset,
        session: Session,
    ) -> (Dataset, Arc<dyn VectorIndex>) {
        let uuid = dataset.load_indices().await.unwrap()[0].uuid;
        let configured =
            open_with_session(uri, session.with_rabit_scan_factory(self.clone())).await;
        let index = configured
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        (configured, index)
    }
}

impl RabitScanFactory for ProbeStrategy {
    fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait]
impl RabitScan for ProbeStrategy {
    fn cache_layout(&self) -> RabitCacheLayout {
        self.layout
    }

    async fn search(&self, _: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
        self.global_calls.fetch_add(1, Ordering::Relaxed);
        match self.dispatch {
            Dispatch::Accept => Ok(Some(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))),
            Dispatch::Error => Err(Error::internal("injected global Fast strategy failure")),
            Dispatch::Decline => Ok(None),
        }
    }

    fn search_partition_stream(
        &self,
        context: Arc<RabitScanContext>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        self.controlled_calls.fetch_add(1, Ordering::Relaxed);
        match self.dispatch {
            Dispatch::Accept => {
                let batches = context
                    .probes
                    .clone()
                    .map(|_| Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone())));
                Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
                    VECTOR_RESULT_SCHEMA.clone(),
                    futures::stream::iter(batches),
                ))))
            }
            Dispatch::Error => Err(Error::internal("injected controlled Fast strategy failure")),
            Dispatch::Decline => Ok(None),
        }
    }
}

#[derive(Clone)]
struct Probes(Arc<UInt32Array>, Arc<Float32Array>);

impl Probes {
    fn nearest(index: &Arc<dyn VectorIndex>, query: &Query) -> Self {
        let (ids, distances) = index.find_partitions(query).unwrap();
        Self(Arc::new(ids), Arc::new(distances))
    }

    async fn search(
        &self,
        index: &Arc<dyn VectorIndex>,
        query: &Query,
        filter: Arc<dyn PreFilter>,
        control: Option<Arc<RowBudget>>,
    ) -> Result<Vec<RecordBatch>> {
        let control = control.map(|budget| budget as Arc<dyn PartitionSearchControl>);
        let stream = index
            .clone()
            .search_partitions(
                query.clone(),
                self.0.clone(),
                self.1.clone(),
                0,
                self.0.len(),
                filter,
                control,
                Arc::new(NoOpMetricsCollector),
            )
            .await?;
        Ok(stream.try_collect().await?)
    }
}

fn row_budget(limit: usize) -> Arc<RowBudget> {
    Arc::new(RowBudget {
        limit,
        ..Default::default()
    })
}

#[rstest]
#[case::accepted(Dispatch::Accept)]
#[case::error(Dispatch::Error)]
#[case::declined(Dispatch::Decline)]
#[tokio::test]
async fn dispatch_precedes_native_fast_prepare(
    #[case] dispatch: Dispatch,
    #[values(false, true)] controlled: bool,
    #[values(0, 5)] k: usize,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(dispatch, RabitCacheLayout::Planes);
    let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), k, 4);
    query.approx_mode = ApproxMode::Fast;
    let probes = Probes::nearest(&index, &query);
    let trace = Arc::new(SearchTrace::default());

    if controlled {
        let stopped = row_budget(0);
        let batches = trace
            .scope(probes.search(&index, &query, Arc::new(NoFilter), Some(stopped.clone())))
            .await
            .unwrap();
        assert!(batches.is_empty());
        assert_eq!(stopped.batches.load(Ordering::Relaxed), 0);
        assert_eq!(strategy.controlled_calls.load(Ordering::Relaxed), 0);
        assert!(trace.prepared.lock().unwrap().is_empty());
    }

    let budget = controlled.then(|| row_budget(usize::MAX));
    let result = trace
        .scope(probes.search(&index, &query, Arc::new(NoFilter), budget.clone()))
        .await;
    let prepared = trace.prepared.lock().unwrap().clone();
    match dispatch {
        Dispatch::Accept => {
            let batches = result.unwrap();
            assert_eq!(batches.len(), if controlled { probes.0.len() } else { 1 });
            assert!(batches.iter().all(|batch| batch.num_rows() == 0));
            assert!(prepared.is_empty());
            if let Some(budget) = budget {
                assert_eq!(budget.batches.load(Ordering::Relaxed), batches.len());
            }
        }
        Dispatch::Error => {
            let error = result.unwrap_err();
            let message = if controlled {
                "injected controlled Fast strategy failure"
            } else {
                "injected global Fast strategy failure"
            };
            assert!(matches!(error, Error::Internal { .. }), "{error}");
            assert!(error.to_string().contains(message), "{error}");
            assert!(prepared.is_empty());
        }
        Dispatch::Decline => {
            let batches = result.unwrap();
            let baseline_strategy =
                ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Partition);
            let (_baseline_dataset, baseline) =
                baseline_strategy.open(dir.as_str(), &dataset).await;
            let expected = probes
                .search(
                    &baseline,
                    &query,
                    Arc::new(NoFilter),
                    controlled.then(|| row_budget(usize::MAX)),
                )
                .await
                .unwrap();
            assert_eq!(
                batches.iter().map(result_bits).collect::<Vec<_>>(),
                expected.iter().map(result_bits).collect::<Vec<_>>(),
            );
            if let Some(budget) = budget {
                assert_eq!(budget.batches.load(Ordering::Relaxed), batches.len());
                assert_eq!(
                    budget.rows.load(Ordering::Relaxed),
                    batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                );
            }
            if k == 0 {
                assert!(batches.iter().all(|batch| batch.num_rows() == 0));
                assert!(
                    prepared
                        .iter()
                        .all(|probe| probe.pinned_bytes == probe.scheduling_bytes)
                );
            } else {
                assert!(!prepared.is_empty());
                assert!(batches.iter().any(|batch| batch.num_rows() != 0));
            }
        }
    }
    assert_eq!(
        strategy.global_calls.load(Ordering::Relaxed),
        usize::from(!controlled)
    );
    assert_eq!(
        strategy.controlled_calls.load(Ordering::Relaxed),
        usize::from(controlled)
    );
}

#[rstest]
#[case::global(false, false)]
#[case::controlled(true, false)]
#[case::stop_before_invalid(true, true)]
#[tokio::test]
async fn invalid_partition_matches_native_fallback(
    #[case] controlled: bool,
    #[case] stop_before_invalid: bool,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
    let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 4);
    let nearest = Probes::nearest(&index, &query);
    let invalid = 4;
    let probes = Probes(
        Arc::new(UInt32Array::from(vec![nearest.0.value(0), invalid])),
        Arc::new(Float32Array::from(vec![nearest.1.value(0), 0.0])),
    );

    let mut baseline_error = None;
    let mut baseline_batch = None;
    query.approx_mode = ApproxMode::Fast;
    for force_whole in [true, false] {
        let gate = Arc::new(Semaphore::new(0));
        let trace = Arc::new(SearchTrace {
            force_whole,
            prepare_gate: stop_before_invalid.then(|| (invalid as usize, gate.clone())),
            ..Default::default()
        });
        let budget =
            controlled.then(|| row_budget(if stop_before_invalid { 1 } else { usize::MAX }));
        let result = timeout(
            Duration::from_secs(5),
            trace.scope(probes.search(&index, &query, Arc::new(NoFilter), budget.clone())),
        )
        .await;
        gate.close();
        let result = result.unwrap();
        if stop_before_invalid {
            let batches = result.unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(budget.unwrap().batches.load(Ordering::Relaxed), 1);
            let actual = result_bits(&batches[0]);
            assert!(!actual.0.is_empty());
            if let Some(expected) = baseline_batch.as_ref() {
                assert_eq!(&actual, expected);
            } else {
                baseline_batch = Some(actual);
            }
        } else {
            let error = result.unwrap_err();
            let Error::InvalidInput { source, .. } = error else {
                panic!("expected InvalidInput, got {error}");
            };
            let message = source.to_string();
            assert_eq!(message, "partition id 4 is out of range of 4 partitions");
            if let Some(expected) = baseline_error.as_ref() {
                assert_eq!(&message, expected);
            } else {
                baseline_error = Some(message);
            }
        }
    }
}

#[rstest]
#[case::distance_count(1, 0, 2, "partition count 2 does not match centroid distance count 1")]
#[case::reversed_range(2, 2, 1, "invalid partition search range [2, 1) for 2 partitions")]
#[case::range_end(2, 0, 3, "invalid partition search range [0, 3) for 2 partitions")]
#[tokio::test]
async fn invalid_request_is_rejected_before_fast_strategy(
    #[case] distance_count: usize,
    #[case] start: usize,
    #[case] end: usize,
    #[case] message: &str,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(Dispatch::Accept, RabitCacheLayout::Planes);
    let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 4);
    query.approx_mode = ApproxMode::Fast;
    for control in [
        None,
        Some(row_budget(usize::MAX) as Arc<dyn PartitionSearchControl>),
    ] {
        let result = index
            .clone()
            .search_partitions(
                query.clone(),
                Arc::new(UInt32Array::from(vec![0, 1])),
                Arc::new(Float32Array::from(vec![0.0; distance_count])),
                start,
                end,
                Arc::new(NoFilter),
                control,
                Arc::new(NoOpMetricsCollector),
            )
            .await;
        match result {
            Err(Error::InvalidInput { source, .. }) => assert_eq!(source.to_string(), message),
            Err(error) => panic!("expected InvalidInput, got {error}"),
            Ok(_) => panic!("expected invalid request to fail before returning a stream"),
        }
    }
    assert_eq!(strategy.global_calls.load(Ordering::Relaxed), 0);
    assert_eq!(strategy.controlled_calls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn declined_controlled_fast_records_empty_batches() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
    let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 4);
    query.approx_mode = ApproxMode::Fast;
    query.refine_factor = Some(3);
    query.lower_bound = Some(0.0);
    query.upper_bound = Some(f32::EPSILON);
    let probes = Probes::nearest(&index, &query);
    let filter = Arc::new(DatasetPreFilter::new_with_filter_future(
        Arc::new(dataset.clone()),
        &dataset.load_indices().await.unwrap(),
        Some(async { Ok(Arc::new(RowAddrMask::AllowList(RowAddrTreeMap::default()))) }.boxed()),
        /*force_address_domain=*/ false,
    ));
    let budget = row_budget(1);
    let batches = probes
        .search(&index, &query, filter, Some(budget.clone()))
        .await
        .unwrap();
    assert_eq!(batches.len(), probes.0.len());
    assert!(batches.iter().all(|batch| batch.num_rows() == 0));
    assert_eq!(budget.batches.load(Ordering::Relaxed), probes.0.len());
    assert_eq!(budget.rows.load(Ordering::Relaxed), 0);
    assert_eq!(strategy.controlled_calls.load(Ordering::Relaxed), 1);
}

// Exact distances make the cutoff case independent of the quantizer and SIMD
// implementation. The native fixture below exercises the real preparations.
struct CutoffSource {
    schedule_sign_bytes: bool,
    pin_sign_bytes: bool,
}

struct CutoffProbe {
    scheduling_bytes: usize,
    pinned_bytes: usize,
    candidates: &'static [(u64, f32)],
}

impl PreparedPartition for CutoffProbe {
    fn size_bytes(&self) -> usize {
        self.scheduling_bytes
    }

    fn pinned_size_bytes(&self) -> usize {
        self.pinned_bytes
    }

    fn search(
        self: Box<Self>,
        _: &dyn MetricsCollector,
        _: &mut QueryScratch,
    ) -> Result<RecordBatch> {
        unreachable!("cutoff fixture exercises global heaps")
    }

    fn accumulate_topk(
        self: Box<Self>,
        heap: &mut BinaryHeap<OrderedNode<u64>>,
        _: &mut QueryScratch,
        _: &dyn MetricsCollector,
    ) -> Result<()> {
        for &(id, distance) in self.candidates {
            let dist = OrderedFloat(distance);
            if heap.len() < 2 {
                heap.push(OrderedNode::new(id, dist));
            } else if heap.peek().unwrap().dist > dist {
                heap.pop();
                heap.push(OrderedNode::new(id, dist));
            }
        }
        Ok(())
    }
}

impl PartitionSearchSource for CutoffSource {
    fn prepare_scored_partition(
        self: Arc<Self>,
        partition: usize,
        _: Arc<Query>,
        _: f32,
        _: Arc<dyn PreFilter>,
        _: Arc<dyn MetricsCollector>,
        _: Option<Arc<RabitRawQueryContext>>,
        _: bool,
    ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
        let candidates: &[&[(u64, f32)]] = &[
            &[(100, 1.0), (101, 10.0)],
            &[(200, 0.0)],
            &[(300, 1.0)],
            &[(400, 1.0)],
        ];
        let sign_bytes = [40, 10, 10, 10][partition];
        let prepared = CutoffProbe {
            scheduling_bytes: if self.schedule_sign_bytes {
                sign_bytes
            } else {
                64
            },
            pinned_bytes: if self.pin_sign_bytes { sign_bytes } else { 64 },
            candidates: candidates[partition],
        };
        futures::future::ready(Ok(Box::new(prepared) as Box<dyn PreparedPartition>)).boxed()
    }

    fn load_batch_partition(
        self: Arc<Self>,
        _: usize,
        _: Arc<dyn PreFilter>,
        _: Arc<dyn MetricsCollector>,
    ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
        unreachable!("cutoff fixture exercises global heaps")
    }

    fn raw_query_context(&self, _: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
        Ok(None)
    }

    fn scratch_pool(&self) -> Arc<QueryScratchPool> {
        Arc::new(QueryScratchPool::new(4))
    }
}

#[rstest]
#[tokio::test]
async fn test_global_topk_large_k_with_few_rows(
    #[values(1, 2)] parallelism: i32,
    #[values(2, usize::MAX)] k: usize,
) {
    with_compute_concurrency(NonZeroUsize::new(2).unwrap(), async {
        let mut query = lazy_test_query(Arc::new(Float32Array::from(vec![0.0])), k, 2);
        query.query_parallelism = parallelism;
        let trace = Arc::new(SearchTrace {
            chunk_bytes: Some(usize::MAX),
            task_bytes: Some(1),
            ..Default::default()
        });
        let stream = trace
            .scope(partition_search::search_partitions(
                Arc::new(CutoffSource {
                    schedule_sign_bytes: false,
                    pin_sign_bytes: false,
                }),
                true,
                None,
                PartitionSearchRequest {
                    query,
                    partitions: Arc::new(UInt32Array::from(vec![1, 2])),
                    q_c_dists: Arc::new(Float32Array::from(vec![0.0; 2])),
                    start_idx: 0,
                    end_idx: 2,
                    pre_filter: Arc::new(NoFilter),
                    control: None,
                    metrics: Arc::new(NoOpMetricsCollector),
                    preloaded_probes: 0,
                },
            ))
            .await
            .unwrap();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(
            result_bits(&batches[0]),
            (vec![300, 200], vec![1f32.to_bits(), 0f32.to_bits()])
        );
        let chunks = trace.chunks.lock().unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].ranges.len(), parallelism as usize);
    })
    .await;
}

#[rstest]
#[case::serial(1)]
#[case::capped_two(2)]
#[case::automatic(0)]
#[tokio::test]
async fn scheduling_sizes_preserve_adversarial_cutoff_ties(#[case] parallelism: i32) {
    let mut query = lazy_test_query(Arc::new(Float32Array::from(vec![0.0])), 2, 4);
    query.approx_mode = ApproxMode::Fast;
    query.query_parallelism = parallelism;
    let run = |schedule_sign_bytes, pin_sign_bytes| {
        let request = PartitionSearchRequest {
            query: query.clone(),
            partitions: Arc::new(UInt32Array::from(vec![0, 1, 2, 3])),
            q_c_dists: Arc::new(Float32Array::from(vec![0.0; 4])),
            start_idx: 0,
            end_idx: 4,
            pre_filter: Arc::new(NoFilter),
            control: None,
            metrics: Arc::new(NoOpMetricsCollector),
            preloaded_probes: 0,
        };
        async move {
            let trace = Arc::new(SearchTrace {
                chunk_bytes: Some(128),
                task_bytes: Some(32),
                ..Default::default()
            });
            let batch = trace
                .scope(async {
                    let stream = partition_search::search_partitions(
                        Arc::new(CutoffSource {
                            schedule_sign_bytes,
                            pin_sign_bytes,
                        }),
                        true,
                        None,
                        request,
                    )
                    .await
                    .unwrap();
                    let batches: Vec<_> = stream.try_collect().await.unwrap();
                    assert_eq!(batches.len(), 1);
                    result_bits(&batches[0])
                })
                .await;
            assert_eq!(trace.pins.current.load(Ordering::Relaxed), 0);
            assert_eq!(trace.pinned_bytes.current.load(Ordering::Relaxed), 0);
            let chunks: Vec<_> = trace
                .chunks
                .lock()
                .unwrap()
                .iter()
                .map(|chunk| chunk.ranges.clone())
                .collect();
            (batch, chunks)
        }
    };

    let (ordinary, ordinary_ranges) = run(false, false).await;
    let (preserved, preserved_ranges) = run(false, true).await;
    let (naive, naive_ranges) = run(true, true).await;
    let is_parallel = parallelism != 1 && get_num_compute_intensive_cpus() > 1;
    let expected_ranges = if is_parallel {
        vec![0..1, 1..2]
    } else {
        vec![0..2]
    };
    assert_eq!(
        ordinary_ranges,
        vec![expected_ranges.clone(), expected_ranges]
    );
    assert_eq!(preserved_ranges, ordinary_ranges);
    assert_eq!(
        ordinary,
        (vec![100, 200], vec![1f32.to_bits(), 0f32.to_bits()])
    );
    assert_eq!(preserved, ordinary);
    if is_parallel {
        assert_eq!(naive_ranges, vec![vec![0..1, 1..4]]);
        assert_eq!(
            naive,
            (vec![300, 200], vec![1f32.to_bits(), 0f32.to_bits()])
        );
    } else {
        assert_eq!(naive_ranges, vec![vec![0..4]]);
        assert_eq!(naive, ordinary);
    }
}

#[rstest]
#[case::serial(1)]
#[case::capped_two(2)]
#[case::automatic(0)]
#[tokio::test]
async fn native_fast_preserves_batches_and_scheduler_ranges(#[case] parallelism: i32) {
    with_compute_concurrency(NonZeroUsize::new(4).unwrap(), async {
        let dir = TempStrDir::default();
        let (dataset, batch) = native_fixture(dir.as_str()).await;
        let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
        let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
        let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
        query.approx_mode = ApproxMode::Fast;
        query.refine_factor = Some(2);
        query.query_parallelism = parallelism;
        let nearest = Probes::nearest(&index, &query);
        let whole = Arc::new(SearchTrace {
            force_whole: true,
            chunk_bytes: Some(usize::MAX),
            task_bytes: Some(usize::MAX),
            ..Default::default()
        });
        let baseline = whole
            .scope(nearest.search(&index, &query, Arc::new(NoFilter), None))
            .await
            .unwrap();
        assert_eq!(baseline[0].num_rows(), 16);
        let full_sizes: Vec<_> = whole.chunks.lock().unwrap()[0]
            .probes
            .iter()
            .map(|probe| probe.pinned_bytes)
            .collect();
        assert_eq!(full_sizes.len(), nearest.0.len());
        let cycle_bytes = full_sizes.iter().sum::<usize>();
        let smallest = *full_sizes.iter().min().unwrap();
        let chunk_bytes = 2 * cycle_bytes + smallest / 2;
        let cpu_count = get_num_compute_intensive_cpus();
        let scoring_cap = if parallelism == 0 {
            cpu_count
        } else {
            cpu_count.min(parallelism as usize)
        };

        // Revisit the real four partitions to grow the number of probes while
        // holding their size distribution and cache setup fixed.
        for cycles in [1, 16] {
            let ids = nearest.0.values().repeat(cycles);
            let probes = Probes(
                Arc::new(UInt32Array::from(ids.clone())),
                Arc::new(Float32Array::from(nearest.1.values().repeat(cycles))),
            );
            let task_bytes = if cycles == 1 {
                2 * cycle_bytes
            } else {
                cycle_bytes / 3
            };
            let whole = Arc::new(SearchTrace {
                force_whole: true,
                chunk_bytes: Some(chunk_bytes),
                task_bytes: Some(task_bytes),
                ..Default::default()
            });
            let signs = Arc::new(SearchTrace {
                chunk_bytes: Some(chunk_bytes),
                task_bytes: Some(task_bytes),
                ..Default::default()
            });
            let expected = whole
                .scope(probes.search(&index, &query, Arc::new(NoFilter), None))
                .await
                .unwrap();
            let actual = signs
                .scope(probes.search(&index, &query, Arc::new(NoFilter), None))
                .await
                .unwrap();
            assert_eq!(expected.len(), 1);
            assert_eq!(actual.len(), 1);
            assert_eq!(result_bits(&actual[0]), result_bits(&expected[0]));

            let full_chunks = whole.chunks.lock().unwrap();
            let sign_chunks = signs.chunks.lock().unwrap();
            let scheduled_probes = |chunks: &[ChunkTrace]| {
                chunks
                    .iter()
                    .flat_map(|chunk| &chunk.probes)
                    .map(|probe| (probe.partition, probe.scheduling_bytes))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                scheduled_probes(&sign_chunks),
                scheduled_probes(&full_chunks)
            );
            assert_eq!(full_chunks.len(), sign_chunks.len());
            assert_eq!(
                sign_chunks
                    .iter()
                    .flat_map(|chunk| &chunk.probes)
                    .map(|probe| probe.partition as u32)
                    .collect::<Vec<_>>(),
                ids,
            );
            let mut max_width = 0;
            let mut max_chunks_pins = 0;
            let mut max_pinned_partition = 0;
            let mut sign_only_count = 0;
            for (full, sign) in full_chunks.iter().zip(sign_chunks.iter()) {
                assert_eq!(sign.ranges, full.ranges);
                assert_eq!(sign.probes.len(), full.probes.len());
                max_width = max_width.max(sign.ranges.len());
                max_chunks_pins = max_chunks_pins.max(sign.probes.len());
                for (sign, full) in sign.probes.iter().zip(&full.probes) {
                    assert_eq!(sign.partition, full.partition);
                    max_pinned_partition = max_pinned_partition.max(sign.pinned_bytes);
                    sign_only_count += usize::from(sign.pinned_bytes < full.pinned_bytes);
                }
                let scheduling_bytes = sign
                    .probes
                    .iter()
                    .map(|probe| probe.scheduling_bytes)
                    .sum::<usize>();
                let last_bytes = sign.probes.last().unwrap().scheduling_bytes;
                assert!(scheduling_bytes - last_bytes < chunk_bytes);
            }
            assert!(sign_only_count > 0);
            assert!(max_width <= scoring_cap);
            if cycles == 1 {
                assert_eq!(max_width, 1);
            } else {
                assert_eq!(max_width, scoring_cap);
                assert!(full_chunks.len() > 2);
                assert!(signs.pins.peak.load(Ordering::Relaxed) < ids.len());
            }
            let max_live_partitions = cpu_count + 2 * max_chunks_pins;
            assert!(signs.pins.peak.load(Ordering::Relaxed) <= max_live_partitions);
            assert!(
                signs.pinned_bytes.peak.load(Ordering::Relaxed)
                    <= max_live_partitions * max_pinned_partition
            );
            assert!(signs.prepared_bytes.peak.load(Ordering::Relaxed) > 0);
            assert!(signs.scoring_bytes.peak.load(Ordering::Relaxed) > 0);
            assert_eq!(signs.pins.current.load(Ordering::Relaxed), 0);
            assert_eq!(signs.pinned_bytes.current.load(Ordering::Relaxed), 0);
        }
    })
    .await;
}

#[rstest]
#[case::ordinary(ApproxMode::Normal, RabitCacheLayout::Planes)]
#[case::unsupported_layout(ApproxMode::Fast, RabitCacheLayout::Partition)]
#[case::fast(ApproxMode::Fast, RabitCacheLayout::Planes)]
#[tokio::test]
async fn native_fast_fallback_respects_filter_refinement_and_bounds(
    #[case] approx_mode: ApproxMode,
    #[case] layout: RabitCacheLayout,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(Dispatch::Decline, layout);
    let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 4);
    query.approx_mode = approx_mode;
    query.refine_factor = Some(2);
    query.lower_bound = Some(0.0);
    query.upper_bound = Some(16.0);
    let probes = Probes::nearest(&index, &query);
    let live = dataset
        .scan()
        .filter("i % 2 = 0")
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let mask = Arc::new(RowAddrMask::AllowList(
        live[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect(),
    ));
    let filter = Arc::new(DatasetPreFilter::new_with_filter_future(
        Arc::new(dataset.clone()),
        &dataset.load_indices().await.unwrap(),
        Some(async move { Ok(mask) }.boxed()),
        /*force_address_domain=*/ false,
    ));
    let baseline = Arc::new(SearchTrace {
        force_whole: true,
        ..Default::default()
    });
    let trace = Arc::new(SearchTrace::default());
    let expected = baseline
        .scope(probes.search(&index, &query, filter.clone(), None))
        .await
        .unwrap();
    let actual = trace
        .scope(probes.search(&index, &query, filter, None))
        .await
        .unwrap();
    assert_eq!(actual.len(), 1);
    let (ids, bits) = result_bits(&actual[0]);
    assert_eq!(ids.len(), 10);
    assert_eq!((ids.clone(), bits.clone()), result_bits(&expected[0]));
    assert!(ids.iter().all(|id| {
        live[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .contains(id)
    }));
    assert!(
        bits.iter()
            .all(|&score| (0.0..16.0).contains(&f32::from_bits(score)))
    );
    if approx_mode != ApproxMode::Fast || layout != RabitCacheLayout::Planes {
        assert_eq!(
            *trace.chunks.lock().unwrap(),
            *baseline.chunks.lock().unwrap()
        );
    }
}

/// A session that keeps the small columns resident: the fixtures' files
/// colocate each partition's pages, where `auto` keeps them in the file.
fn resident_session(backend: Arc<dyn CacheBackend>) -> Session {
    Session::with_index_cache_backend(backend, LAZY_METADATA_CACHE_BYTES, Arc::default())
        .with_index_resident_columns(ResidentColumnsSetting::On)
}

fn resident_on_session() -> Session {
    Session::default().with_index_resident_columns(ResidentColumnsSetting::On)
}

fn assert_default_resident(index: &Arc<dyn VectorIndex>) {
    let native = lazy_index(index);
    assert!(native.resident_columns_enabled());
    assert_eq!(native.entry_columns(), EntryColumns::Codes);
    assert_eq!(native.resident_attach(), ResidentAttach::Share);
}

async fn traced_global(
    index: &Arc<dyn VectorIndex>,
    probes: &Probes,
    query: &Query,
    filter: Arc<dyn PreFilter>,
    trace: &Arc<SearchTrace>,
) -> (Vec<u64>, Vec<u32>) {
    let batches = trace
        .scope(probes.search(index, query, filter, None))
        .await
        .unwrap();
    assert_eq!(batches.len(), 1);
    result_bits(&batches[0])
}

fn assert_resident_schedule(eager: &SearchTrace, signs: &SearchTrace, scoring_cap: usize) {
    let eager_chunks = eager.chunks.lock().unwrap();
    let sign_chunks = signs.chunks.lock().unwrap();
    assert_eq!(eager_chunks.len(), sign_chunks.len());
    let mut max_chunk_bytes = 0;
    let mut max_entry_bytes = 0;
    let mut max_chunk_probes = 0;
    for (eager, sign) in eager_chunks.iter().zip(sign_chunks.iter()) {
        assert_eq!(eager.ranges, sign.ranges);
        assert_eq!(eager.probes.len(), sign.probes.len());
        assert!(sign.ranges.len() <= scoring_cap);
        max_chunk_probes = max_chunk_probes.max(sign.probes.len());
        let mut chunk_bytes = 0;
        for (eager, sign) in eager.probes.iter().zip(&sign.probes) {
            assert_eq!(eager.partition, sign.partition);
            assert_eq!(
                eager.scheduling_bytes, sign.scheduling_bytes,
                "partition {}",
                sign.partition
            );
            assert_eq!(eager.scheduling_bytes, eager.pinned_bytes);
            assert!(
                sign.pinned_bytes < sign.scheduling_bytes,
                "partition {} should use signs",
                sign.partition
            );
            max_entry_bytes = max_entry_bytes.max(sign.pinned_bytes);
            chunk_bytes += sign.pinned_bytes;
        }
        max_chunk_bytes = max_chunk_bytes.max(chunk_bytes);
    }

    let prepare_window = get_num_compute_intensive_cpus();
    assert!(signs.pins.peak.load(Ordering::Relaxed) <= prepare_window + 2 * max_chunk_probes);
    assert!(
        signs.pinned_bytes.peak.load(Ordering::Relaxed)
            <= prepare_window * max_entry_bytes + 2 * max_chunk_bytes
    );
    assert!(signs.prepared_bytes.peak.load(Ordering::Relaxed) > 0);
    assert!(signs.scoring_bytes.peak.load(Ordering::Relaxed) > 0);
    assert_eq!(signs.pins.current.load(Ordering::Relaxed), 0);
    assert_eq!(signs.pinned_bytes.current.load(Ordering::Relaxed), 0);
}

#[rstest]
#[case::serial(1)]
#[case::capped_two(2)]
#[case::auto(0)]
#[tokio::test]
async fn default_resident_fast_preserves_schedule(#[case] parallelism: i32) {
    let check_schedule = Box::pin(async {
        let dir = TempStrDir::default();
        let (dataset, batch) = native_fixture(dir.as_str()).await;
        let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
        let (_calibration_dataset, calibrated) = strategy
            .open_in_session(dir.as_str(), &dataset, resident_on_session())
            .await;
        let (_eager_dataset, eager) = strategy
            .open_in_session(dir.as_str(), &dataset, resident_on_session())
            .await;
        let (_sign_dataset, signs) = strategy
            .open_in_session(dir.as_str(), &dataset, resident_on_session())
            .await;
        assert_default_resident(&eager);
        assert_default_resident(&signs);

        let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
        query.approx_mode = ApproxMode::Fast;
        query.refine_factor = Some(2);
        query.query_parallelism = parallelism;
        let nearest = Probes::nearest(&eager, &query);
        let rows: Vec<_> = nearest
            .0
            .values()
            .iter()
            .map(|&partition| eager.partition_size(partition as usize))
            .collect();
        assert!(rows.iter().all(|&size| size > 0));
        assert_ne!(rows.iter().min(), rows.iter().max());

        let calibration = Arc::new(SearchTrace {
            force_whole: true,
            chunk_bytes: Some(usize::MAX),
            task_bytes: Some(usize::MAX),
            ..Default::default()
        });
        traced_global(
            &calibrated,
            &nearest,
            &query,
            Arc::new(NoFilter),
            &calibration,
        )
        .await;
        let (cycle_bytes, first_bytes, smallest) = {
            let chunks = calibration.chunks.lock().unwrap();
            let eager_sizes = &chunks[0].probes;
            (
                eager_sizes
                    .iter()
                    .map(|probe| probe.scheduling_bytes)
                    .sum::<usize>(),
                eager_sizes[0].scheduling_bytes,
                eager_sizes
                    .iter()
                    .map(|probe| probe.scheduling_bytes)
                    .min()
                    .unwrap(),
            )
        };
        let probes = Probes(
            Arc::new(UInt32Array::from(nearest.0.values().repeat(16))),
            Arc::new(Float32Array::from(nearest.1.values().repeat(16))),
        );
        let allowed = row_ids_matching(&dataset, "i % 2 = 0").await;
        let filter = Arc::new(PartitionCoverageTestFilter {
            needs_partition_rows: true,
            selected_rows: Arc::new(RowAddrMask::from_allowed(allowed.iter().copied().collect())),
            ..Default::default()
        });
        let cpus = get_num_compute_intensive_cpus();
        let scoring_cap = if parallelism == 0 {
            cpus
        } else {
            cpus.min(parallelism as usize)
        };
        let chunk_bytes = 2 * cycle_bytes + smallest / 2;
        let task_bytes = cycle_bytes / 3;
        let mut expected = None;
        let mut cold_schedule: Option<Arc<SearchTrace>> = None;
        for warm in [false, true] {
            for index in [&eager, &signs] {
                for &partition in nearest.0.values() {
                    let native = lazy_index(index);
                    assert_eq!(
                        native
                            .raw_cache
                            .peek_resident_with_key(
                                &native.storage.plane_key(partition as usize, 0)
                            )
                            .await,
                        warm,
                    );
                    assert_eq!(
                        native
                            .index_cache
                            .peek_resident_with_key(&super::super::super::IVFPartitionRowsKey(
                                partition as usize
                            ))
                            .await,
                        warm,
                    );
                }
            }
            let whole = Arc::new(SearchTrace {
                force_whole: true,
                chunk_bytes: Some(chunk_bytes),
                task_bytes: Some(task_bytes),
                ..Default::default()
            });
            let fast = Arc::new(SearchTrace {
                chunk_bytes: Some(chunk_bytes),
                task_bytes: Some(task_bytes),
                ..Default::default()
            });
            let baseline = traced_global(&eager, &probes, &query, filter.clone(), &whole).await;
            let actual = traced_global(&signs, &probes, &query, filter.clone(), &fast).await;
            assert_eq!(actual, baseline);
            assert_eq!(&actual, expected.get_or_insert_with(|| actual.clone()));
            assert_eq!(actual.0.len(), 16);
            assert!(actual.0.iter().all(|id| allowed.contains(id)));
            assert_resident_schedule(&whole, &fast, scoring_cap);
            let chunks = fast.chunks.lock().unwrap();
            assert!(chunks.len() > 2);
            assert_eq!(
                chunks.iter().map(|chunk| chunk.ranges.len()).max(),
                Some(scoring_cap)
            );
            if let Some(cold) = cold_schedule.as_ref() {
                assert_eq!(*chunks, *cold.chunks.lock().unwrap());
            } else {
                cold_schedule = Some(fast.clone());
            }
        }
        assert_eq!(
            filter.coverage_checks.load(Ordering::Relaxed),
            4 * probes.0.len()
        );

        // The true eager charge puts probe zero alone. Using the bytes held by
        // sign storage pulls at least one additional probe into that chunk.
        let normal = Arc::new(SearchTrace {
            chunk_bytes: Some(first_bytes),
            ..Default::default()
        });
        let shortened = Arc::new(SearchTrace {
            chunk_bytes: Some(first_bytes),
            use_pinned_bytes_for_scheduling: true,
            ..Default::default()
        });
        traced_global(&signs, &nearest, &query, Arc::new(NoFilter), &normal).await;
        traced_global(&signs, &nearest, &query, Arc::new(NoFilter), &shortened).await;
        assert_eq!(normal.chunks.lock().unwrap()[0].probes.len(), 1);
        assert!(shortened.chunks.lock().unwrap()[0].probes.len() > 1);
    });
    with_compute_concurrency(NonZeroUsize::new(4).unwrap(), check_schedule).await;
}

#[tokio::test]
async fn default_resident_fast_restores_scheduling_weights_from_codec() {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
    let eager_backend = Arc::new(SerializingCacheBackend::new());
    let sign_backend = Arc::new(SerializingCacheBackend::new());
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
    query.approx_mode = ApproxMode::Fast;
    let mut expected = None;
    let mut origin_schedule: Option<Arc<SearchTrace>> = None;
    for restored in [false, true] {
        let make_session = |backend: &Arc<SerializingCacheBackend>| {
            resident_session(if restored {
                Arc::new(backend.restart())
            } else {
                backend.clone()
            })
        };
        let (_eager_dataset, eager) = strategy
            .open_in_session(dir.as_str(), &dataset, make_session(&eager_backend))
            .await;
        let (_sign_dataset, signs) = strategy
            .open_in_session(dir.as_str(), &dataset, make_session(&sign_backend))
            .await;
        assert_default_resident(&eager);
        assert_default_resident(&signs);
        let probes = Probes::nearest(&eager, &query);
        let before = sign_backend
            .serialized_insert_count(PlaneBatch::TYPE_ID)
            .await;
        let whole = Arc::new(SearchTrace {
            force_whole: true,
            ..Default::default()
        });
        let fast = Arc::new(SearchTrace::default());
        let baseline = traced_global(&eager, &probes, &query, Arc::new(NoFilter), &whole).await;
        let actual = traced_global(&signs, &probes, &query, Arc::new(NoFilter), &fast).await;
        assert_eq!(actual, baseline);
        assert_eq!(&actual, expected.get_or_insert_with(|| actual.clone()));
        assert_resident_schedule(&whole, &fast, get_num_compute_intensive_cpus());
        let inserts = sign_backend
            .serialized_insert_count(PlaneBatch::TYPE_ID)
            .await;
        if restored {
            assert!(before > 0);
            assert_eq!(inserts, before);
            assert_eq!(
                *fast.chunks.lock().unwrap(),
                *origin_schedule.as_ref().unwrap().chunks.lock().unwrap(),
            );
        } else {
            assert_eq!(before, 0);
            assert_eq!(inserts, probes.0.len());
            origin_schedule = Some(fast);
        }
    }
}

#[rstest]
#[case::copy(false)]
#[case::remap(true)]
#[tokio::test]
async fn default_resident_fast_falls_back_to_eager_weights(#[case] remap: bool) {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = native_fixture(dir.as_str()).await;
    let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
    if remap {
        dataset.delete("i % 11 = 0").await.unwrap();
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
    let (_configured, index) = if remap {
        strategy
            .open_in_session(dir.as_str(), &dataset, resident_on_session())
            .await
    } else {
        let meta = dataset.load_indices().await.unwrap()[0].clone();
        let native = IVFIndex::<FlatIndex, RabitQuantizer>::try_new(
            dataset.table_state.object_store.clone(),
            dataset.indice_files_dir(&meta).unwrap(),
            meta.uuid,
            None,
            &dataset.table_state.metadata_cache,
            dataset.index_cache.for_index(&meta.uuid, None),
            meta.file_size_map(),
            super::super::super::IvfOpenContext {
                rabit_scan_factory: Some(strategy.clone()),
                resident_columns: ResidentColumnsSetting::On,
                file_cache: Some(dataset.session.index_cache.with_key_prefix("ivf-file")),
                ..Default::default()
            },
        )
        .await
        .unwrap()
        .with_resident_attach_for_test(ResidentAttach::Copy);
        let native: Arc<dyn VectorIndex> = Arc::new(native);
        (dataset.clone(), native)
    };
    let native = lazy_index(&index);
    assert!(native.resident_columns_enabled());
    assert_eq!(native.entry_columns(), EntryColumns::Codes);
    assert_eq!(
        native.resident_attach(),
        if remap {
            ResidentAttach::Share
        } else {
            ResidentAttach::Copy
        }
    );
    if remap {
        let mut has_tombstone = false;
        for partition in 0..index.total_partitions() {
            let stage = native
                .storage
                .load_sign_stage(partition, &native.raw_cache, None)
                .await
                .unwrap();
            has_tombstone |= stage.row_ids().any(|&id| id == RowAddress::TOMBSTONE_ROW);
        }
        assert!(
            has_tombstone,
            "deferred remapping must retain deleted slots in the sign view"
        );
    }
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
    query.approx_mode = ApproxMode::Fast;
    let probes = Probes::nearest(&index, &query);
    let filter = Arc::new(DatasetPreFilter::new(
        Arc::new(dataset.clone()),
        &dataset.load_indices().await.unwrap(),
        None,
    ));
    let whole = Arc::new(SearchTrace {
        force_whole: true,
        ..Default::default()
    });
    let fast = Arc::new(SearchTrace::default());
    let baseline = traced_global(&index, &probes, &query, filter.clone(), &whole).await;
    let actual = traced_global(&index, &probes, &query, filter, &fast).await;
    assert_eq!(actual, baseline);
    assert_eq!(actual.0.len(), query.k);
    assert_eq!(*whole.chunks.lock().unwrap(), *fast.chunks.lock().unwrap());
    assert_eq!(strategy.global_calls.load(Ordering::Relaxed), 2);
}

#[rstest]
#[case::serial(1)]
#[case::capped_two(2)]
#[case::auto(0)]
#[tokio::test]
async fn default_resident_fast_keeps_cutoff_ties_across_chunks(#[case] parallelism: i32) {
    const DIM: usize = 32;
    let dir = TempStrDir::default();
    let vectors = |rows: Vec<f32>| {
        let values: Vec<_> = rows
            .into_iter()
            .flat_map(|value| std::iter::once(value).chain(repeat_n(0.0, DIM - 1)))
            .collect();
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32).unwrap()
    };
    // Mirrored vectors and centroids have identical L2 estimates at zero.
    // Both sides contain enough distinct row IDs to reach the heap cutoff.
    let values = vectors([vec![-2.0; 21], vec![2.0; 11]].concat());
    let batch = RecordBatch::try_from_iter([("vector", Arc::new(values) as ArrayRef)]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 16,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(3, Arc::new(vectors(vec![-1.0, 1.0, 32.0]))).unwrap(),
        RQBuildParams::with_rotation_type(7, RQRotationType::Matrix),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let strategy = ProbeStrategy::new(Dispatch::Decline, RabitCacheLayout::Planes);
    let (_eager_dataset, eager) = strategy
        .open_in_session(dir.as_str(), &dataset, resident_on_session())
        .await;
    let (_sign_dataset, signs) = strategy
        .open_in_session(dir.as_str(), &dataset, resident_on_session())
        .await;
    assert_default_resident(&eager);
    assert_default_resident(&signs);
    assert_eq!(
        (
            eager.partition_size(0),
            eager.partition_size(1),
            eager.partition_size(2)
        ),
        (21, 11, 0)
    );

    let mut query = lazy_test_query(Arc::new(Float32Array::from(vec![0.0; DIM])), 2, 3);
    query.approx_mode = ApproxMode::Fast;
    query.query_parallelism = parallelism;
    let mut cutoff_bits = None;
    let mut first_rows = Vec::new();
    let mut first_weight = 0;
    for partition in [0, 1] {
        let single = Probes(
            Arc::new(UInt32Array::from(vec![partition])),
            Arc::new(Float32Array::from(vec![1.0])),
        );
        let trace = Arc::new(SearchTrace {
            force_whole: true,
            ..Default::default()
        });
        let (rows, bits) = traced_global(&eager, &single, &query, Arc::new(NoFilter), &trace).await;
        assert_eq!(rows.len(), query.k);
        assert!(f32::from_bits(bits[0]).is_finite());
        assert_eq!(bits[0], bits[1]);
        if let Some(cutoff_bits) = cutoff_bits {
            assert_eq!(bits[0], cutoff_bits);
            assert!(rows.iter().all(|row| !first_rows.contains(row)));
        } else {
            cutoff_bits = Some(bits[0]);
            first_rows = rows;
            first_weight = trace.chunks.lock().unwrap()[0].probes[0].scheduling_bytes;
        }
    }
    let probes = Probes(
        Arc::new(UInt32Array::from(vec![0, 1, 2])),
        Arc::new(Float32Array::from(vec![1.0, 1.0, 1024.0])),
    );
    let whole = Arc::new(SearchTrace {
        force_whole: true,
        chunk_bytes: Some(first_weight),
        task_bytes: Some(1),
        ..Default::default()
    });
    let fast = Arc::new(SearchTrace {
        chunk_bytes: Some(first_weight),
        task_bytes: Some(1),
        ..Default::default()
    });
    let baseline = traced_global(&eager, &probes, &query, Arc::new(NoFilter), &whole).await;
    let actual = traced_global(&signs, &probes, &query, Arc::new(NoFilter), &fast).await;
    assert_eq!(actual, baseline);
    assert_eq!(actual.0, first_rows);
    let eager_chunks = whole.chunks.lock().unwrap();
    let sign_chunks = fast.chunks.lock().unwrap();
    assert_eq!(eager_chunks.len(), sign_chunks.len());
    assert_eq!(sign_chunks[0].probes.len(), 1);
    for (full, sign) in eager_chunks.iter().zip(sign_chunks.iter()) {
        assert_eq!(full.ranges, sign.ranges);
        assert_eq!(full.probes.len(), sign.probes.len());
        for (full, sign) in full.probes.iter().zip(&sign.probes) {
            assert_eq!(
                (full.partition, full.scheduling_bytes),
                (sign.partition, sign.scheduling_bytes)
            );
            if sign.partition == 2 {
                assert_eq!(sign.pinned_bytes, full.pinned_bytes);
            } else {
                assert!(sign.pinned_bytes < full.pinned_bytes);
            }
        }
    }
}
