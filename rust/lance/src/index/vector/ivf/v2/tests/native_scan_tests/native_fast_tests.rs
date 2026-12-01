// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BinaryHeap;
use std::num::NonZeroUsize;
use std::time::Duration;

use futures::future::BoxFuture;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, with_compute_concurrency};
use lance_index::metrics::MetricsCollector;
use lance_index::vector::graph::{OrderedFloat, OrderedNode};
use lance_index::vector::storage::{QueryScratch, QueryScratchPool, RabitRawQueryContext};
use tokio::sync::Semaphore;
use tokio::time::timeout;

use super::super::super::partition_search::test_observation::{ChunkTrace, SearchTrace};
use super::super::super::partition_search::{
    self, BatchPartition, PartitionSearchRequest, PartitionSearchSource, PreparedPartition,
};
use super::super::super::rabit_scan::{RabitScan, RabitScanContext, RabitScanFactory};
use super::*;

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
        let uuid = dataset.load_indices().await.unwrap()[0].uuid;
        let configured = open_with_session(
            uri,
            Session::default()
                .with_index_resident_columns(crate::session::ResidentColumnsSetting::Off)
                .with_rabit_scan_factory(self.clone()),
        )
        .await;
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
