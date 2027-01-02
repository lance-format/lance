// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::super::IVFIndex;
use super::native_resident_tests::open_with_session;
use super::native_storage_tests::*;
use super::*;
use crate::index::frag_reuse::{
    MissingCoverageReason, OpenPurpose, ResolvedRemapping, SegmentRemappingPlan, fri_cache_id,
    open_row_id_remapping,
};
use crate::index::loading::IvfIndexStateCacheKey;
use crate::index::vector::ivf::v2::rabit_scan::{RabitCacheLayout, RabitScanScope};
use crate::session::Session;
use crate::utils::test::serializing_cache::SerializingCacheBackend;
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::MemoryLimit;
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{FutureExt, StreamExt};
use lance_core::Error;
use lance_core::cache::QuickCacheBackend;
use lance_derive::async_trait;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::storage::{StagePruneCounts, select_full_survivors};
use lance_index::vector::storage::{
    ExIndex, GatherPlan, GatheredRabitEx, IndexFileKey, OriginLatencyClass, PlaneSource,
};
use lance_index::vector::{PartitionSearchControl, VECTOR_RESULT_SCHEMA};
use lance_io::read_budget::ReadMemoryBudget;
use lance_table::transaction::{Operation, RewriteGroup, Transaction};

mod native_fast_tests;

fn lazy_index(index: &Arc<dyn VectorIndex>) -> &IVFIndex<FlatIndex, RabitQuantizer> {
    index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap()
}

#[derive(Default)]
struct RowBudget {
    limit: usize,
    rows: AtomicUsize,
    batches: AtomicUsize,
    stopped: AtomicBool,
}

impl PartitionSearchControl for RowBudget {
    fn should_stop(&self) -> bool {
        self.stopped.load(Ordering::Relaxed) || self.rows.load(Ordering::Relaxed) >= self.limit
    }

    fn record_batch(&self, batch: &RecordBatch) {
        self.batches.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(batch.num_rows(), Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
struct PartitionScanFactory {
    index: Arc<dyn VectorIndex>,
    calls: Arc<AtomicUsize>,
    produced: Arc<AtomicUsize>,
}

impl super::super::rabit_scan::RabitScanFactory for PartitionScanFactory {
    fn create(
        &self,
        _: &IndexFileKey,
        _: OriginLatencyClass,
    ) -> Result<Arc<dyn super::super::rabit_scan::RabitScan>> {
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait]
impl super::super::rabit_scan::RabitScan for PartitionScanFactory {
    async fn search(
        &self,
        _: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<RecordBatch>> {
        Err(Error::internal(
            "controlled probes called the global-heap strategy",
        ))
    }

    fn search_partition_stream(
        &self,
        context: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let produced = self.produced.clone();
        let index = self.index.clone();
        let stream = futures::stream::iter(context.probes.clone()).then(move |rank| {
            let context = context.clone();
            let produced = produced.clone();
            let index = index.clone();
            async move {
                let mut query = context.query.clone();
                query.dist_q_c = context.centroid_distances.value(rank);
                let batch = index
                    .search_in_partition(
                        context.partitions.value(rank) as usize,
                        &query,
                        context.pre_filter.clone(),
                        context.metrics.as_ref(),
                    )
                    .await?;
                produced.fetch_add(1, Ordering::Relaxed);
                Ok(batch)
            }
        });
        Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream,
        ))))
    }
}

#[rstest]
#[case::all_probes(0, usize::MAX, false)]
#[case::late_probes(1, 1, false)]
#[case::already_stopped(1, 0, false)]
#[case::compacted(1, 1, true)]
#[tokio::test]
async fn controlled_native_strategy_preserves_partition_batches(
    #[case] start: usize,
    #[case] limit: usize,
    #[case] compact: bool,
    #[values(false, true)] empty_filter: bool,
) {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    if compact {
        dataset.delete("i % 7 = 0").await.unwrap();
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
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 4, 4);
    query.refine_factor = Some(3);
    let ordinary = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let strategy = Arc::new(PartitionScanFactory {
        index: ordinary.clone(),
        calls: Arc::default(),
        produced: Arc::default(),
    });
    let configured = open_with_session(
        dir.as_str(),
        Session::default().with_rabit_scan_factory(strategy.clone()),
    )
    .await;
    let selected = configured
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let old_factory = Arc::new(RecordingScanFactory {
        opens: Arc::default(),
        searches: Arc::default(),
        behavior: TestScanBehavior::SearchError,
        cache_layout: RabitCacheLayout::Partition,
    });
    let fallback = open_with_session(
        dir.as_str(),
        Session::default().with_rabit_scan_factory(old_factory.clone()),
    )
    .await;
    let fallback_index = fallback
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let filter: Arc<dyn PreFilter> = if empty_filter {
        Arc::new(DatasetPreFilter::new_with_filter_future(
            Arc::new(dataset.clone()),
            &dataset.load_indices().await.unwrap(),
            Some(async { Ok(Arc::new(RowAddrMask::AllowList(RowAddrTreeMap::default()))) }.boxed()),
            false,
        ))
    } else {
        Arc::new(NoFilter)
    };
    let mut outputs = Vec::new();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let memory =
        SegmentSearchMemory::new(PartitionSearchMemory::for_pool(&pool).unwrap(), &selected);
    for (index, memory) in [
        (ordinary, None),
        (selected.clone(), None),
        (fallback_index, None),
        (selected, Some(memory)),
    ] {
        let budget = Arc::new(RowBudget {
            limit,
            ..Default::default()
        });
        let (partitions, distances) = index.find_partitions(&query).unwrap();
        let batches = with_search_memory(
            memory,
            index.search_partitions(
                query.clone(),
                Arc::new(partitions),
                Arc::new(distances),
                start,
                4,
                filter.clone(),
                Some(budget.clone()),
                Arc::new(NoOpMetricsCollector),
            ),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        let count = if limit == 0 {
            0
        } else if empty_filter || limit == usize::MAX {
            4 - start
        } else {
            1
        };
        assert_eq!(batches.len(), count);
        assert_eq!(budget.batches.load(Ordering::Relaxed), count);
        assert_eq!(
            budget.rows.load(Ordering::Relaxed),
            batches.iter().map(RecordBatch::num_rows).sum::<usize>()
        );
        outputs.push(batches.iter().map(result_bits).collect::<Vec<_>>());
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[0], outputs[2]);
    assert_eq!(outputs[0], outputs[3]);
    assert_eq!(old_factory.searches.load(Ordering::Relaxed), 0);
    assert_eq!(
        strategy.calls.load(Ordering::Relaxed),
        usize::from(limit != 0)
    );
    assert_eq!(strategy.produced.load(Ordering::Relaxed), outputs[1].len());
    if start == 0 && !empty_filter {
        let truth =
            super::ground_truth(&dataset, "vector", query.key.as_ref(), 4, DistanceType::L2).await;
        assert!(
            outputs[1]
                .iter()
                .flat_map(|(ids, _)| ids)
                .filter(|id| truth.contains(id))
                .count()
                >= 2
        );
    }
}

struct StreamDrop(Arc<AtomicBool>);

impl Drop for StreamDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy)]
enum PartitionStreamCase {
    EmptyBatch,
    Short,
    Extra,
    OverBudget,
    BatchError,
    BatchSchema,
    StreamSchema,
    StopOnPoll,
    StopWithError,
}

#[rstest]
#[case::empty_batch(PartitionStreamCase::EmptyBatch, 2, 1, None)]
#[case::short(
    PartitionStreamCase::Short,
    1,
    1,
    Some("ended after 1 batches; expected 2")
)]
#[case::extra(PartitionStreamCase::Extra, 2, 2, Some("more than 2 batches"))]
#[case::over_budget(
    PartitionStreamCase::OverBudget,
    0,
    0,
    Some("exceeding candidate limit 1")
)]
#[case::batch_error(
    PartitionStreamCase::BatchError,
    1,
    1,
    Some("injected partition error")
)]
#[case::batch_schema(PartitionStreamCase::BatchSchema, 0, 0, Some("unexpected schema"))]
#[case::stream_schema(
    PartitionStreamCase::StreamSchema,
    0,
    0,
    Some("partition stream schema")
)]
#[case::stop_during_poll(PartitionStreamCase::StopOnPoll, 0, 0, None)]
#[case::error_during_stop(
    PartitionStreamCase::StopWithError,
    0,
    0,
    Some("injected partition error")
)]
#[tokio::test]
async fn controlled_partition_stream_enforces_contract(
    #[case] scenario: PartitionStreamCase,
    #[case] expected_batches: usize,
    #[case] expected_rows: usize,
    #[case] expected_error: Option<&str>,
) {
    let two = RecordBatch::try_new(
        VECTOR_RESULT_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(vec![0.0, 1.0])),
            Arc::new(UInt64Array::from(vec![1, 2])),
        ],
    )
    .unwrap();
    let one = two.slice(0, 1);
    let failure = || {
        Err(DataFusionError::from(Error::internal(
            "injected partition error",
        )))
    };
    let items = match scenario {
        PartitionStreamCase::EmptyBatch => vec![Ok(one.slice(0, 0)), Ok(one)],
        PartitionStreamCase::Short => vec![Ok(one)],
        PartitionStreamCase::Extra => vec![Ok(one.clone()), Ok(one.clone()), Ok(one)],
        PartitionStreamCase::OverBudget => vec![Ok(two)],
        PartitionStreamCase::BatchError => vec![Ok(one.clone()), failure(), Ok(one)],
        PartitionStreamCase::BatchSchema => {
            vec![Ok(RecordBatch::new_empty(Arc::new(Schema::empty())))]
        }
        PartitionStreamCase::StopWithError => vec![failure()],
        PartitionStreamCase::StreamSchema | PartitionStreamCase::StopOnPoll => vec![Ok(one)],
    };
    let control = Arc::new(RowBudget {
        limit: usize::MAX,
        ..Default::default()
    });
    let producer_control = control.clone();
    let dropped = Arc::new(AtomicBool::new(false));
    let guard = StreamDrop(dropped.clone());
    let source = futures::stream::iter(items).map(move |item| {
        let _keep_alive = &guard;
        if matches!(
            scenario,
            PartitionStreamCase::StopOnPoll | PartitionStreamCase::StopWithError
        ) {
            producer_control.stopped.store(true, Ordering::Relaxed);
        }
        item
    });
    let schema = if matches!(scenario, PartitionStreamCase::StreamSchema) {
        Arc::new(Schema::empty())
    } else {
        VECTOR_RESULT_SCHEMA.clone()
    };
    let source = Box::pin(RecordBatchStreamAdapter::new(schema, source));
    let result =
        super::super::rabit_scan::controlled_partition_stream(source, 2, 1, control.clone());
    let mut received = 0;
    let mut failure = None;
    match result {
        Err(error) => {
            assert!(matches!(&error, Error::Internal { .. }));
            failure = Some(error.to_string());
        }
        Ok(mut batches) => {
            while let Some(item) = batches.next().await {
                match item {
                    Ok(_) => received += 1,
                    Err(error) => {
                        assert!(matches!(&error, DataFusionError::External(_)));
                        failure = Some(error.to_string());
                        assert!(
                            batches.next().await.is_none(),
                            "errors must terminate the stream"
                        );
                        break;
                    }
                }
            }
        }
    }
    match (failure, expected_error) {
        (Some(error), Some(message)) => assert!(error.contains(message), "{error}"),
        (None, None) => {}
        actual => panic!("unexpected stream outcome: {actual:?}"),
    }
    assert_eq!(received, expected_batches);
    assert_eq!(control.batches.load(Ordering::Relaxed), expected_batches);
    assert_eq!(control.rows.load(Ordering::Relaxed), expected_rows);
    assert!(dropped.load(Ordering::SeqCst));
}

#[rstest]
#[tokio::test]
async fn controlled_partition_stream_releases_pending_source(#[values(false, true)] stop: bool) {
    let dropped = Arc::new(AtomicBool::new(false));
    let guard = StreamDrop(dropped.clone());
    let batch = RecordBatch::try_new(
        VECTOR_RESULT_SCHEMA.clone(),
        vec![
            Arc::new(Float32Array::from(vec![0.0])),
            Arc::new(UInt64Array::from(vec![1])),
        ],
    )
    .unwrap();
    let source = futures::stream::iter(vec![Ok::<_, DataFusionError>(batch)])
        .chain(futures::stream::pending())
        .map(move |item| {
            let _keep_alive = &guard;
            item
        });
    let source = Box::pin(RecordBatchStreamAdapter::new(
        VECTOR_RESULT_SCHEMA.clone(),
        source,
    ));
    let control = Arc::new(RowBudget {
        limit: if stop { 1 } else { usize::MAX },
        ..Default::default()
    });
    let mut output =
        super::super::rabit_scan::controlled_partition_stream(source, 2, 1, control.clone())
            .unwrap();
    assert_eq!(output.next().await.unwrap().unwrap().num_rows(), 1);
    assert_eq!(dropped.load(Ordering::SeqCst), stop);
    if stop {
        assert!(output.next().await.is_none());
    } else {
        assert!(output.next().now_or_never().is_none());
    }
    drop(output);
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(control.batches.load(Ordering::Relaxed), 1);
}

#[rstest]
#[tokio::test]
async fn test_rabit_raw_cache_survives_fragment_reuse(
    #[values(false, true)] resident: bool,
    #[values(false, true)] tagged: bool,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(7), 8, 4);
    let session = Session::default()
        .with_index_resident_columns(if resident {
            crate::session::ResidentColumnsSetting::On
        } else {
            crate::session::ResidentColumnsSetting::Off
        })
        .with_rabit_scan_factory(Arc::new(NativeScanFactory::Survivors(
            ExIndex::Compact,
            RabitScanScope::Query,
        )));
    let mut dataset = open_with_session(dir.as_str(), session).await;
    let original = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let native = lazy_index(&original);
    let mut planes = Vec::new();
    for partition in 0..4 {
        assert!(
            native
                .storage
                .load_fast_sign_stage(partition, &native.raw_cache, None)
                .await
                .unwrap()
                .is_some()
        );
        for plane in 0..2 {
            planes.push(
                native
                    .storage
                    .load_plane_entry(partition, plane, &native.raw_cache, None)
                    .await
                    .unwrap(),
            );
        }
    }
    let mut snapshots = Vec::new();
    for (predicate, target_rows) in [("i % 17 = 7", 100), ("i = 8", 1024)] {
        dataset.delete(predicate).await.unwrap();
        if tagged && snapshots.is_empty() {
            let old_fragments = dataset.fragments().clone();
            let source_ids = old_fragments
                .iter()
                .map(|fragment| fragment.id)
                .collect::<Vec<_>>();
            let (transition, new_fragments) =
                crate::index::frag_reuse_reader::tests::prepare_partition(
                    &dataset,
                    &source_ids,
                    10,
                )
                .await;
            let fri =
                crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
                    .await
                    .unwrap();
            let transaction = Transaction::new(
                dataset.version().version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: old_fragments.as_ref().clone(),
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri),
                },
                None,
            );
            dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
                .execute(transaction)
                .await
                .unwrap();
        } else {
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: target_rows,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
        }
        let index = dataset
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let native = lazy_index(&index);
        let io = lance_io::scheduler::IoStats::new();
        for partition in 0..4 {
            for plane in 0..2 {
                let loaded = native
                    .storage
                    .load_plane_entry(partition, plane, &native.raw_cache, Some(io.clone()))
                    .await
                    .unwrap();
                assert!(
                    Arc::ptr_eq(&planes[partition * 2 + usize::from(plane)], &loaded),
                    "FRI changes must retain immutable plane entries"
                );
            }
        }
        assert_eq!(io.snapshot().bytes_read, 0);
        let mut sign_addresses = Vec::new();
        for partition in 0..4 {
            let sign = native
                .storage
                .load_sign_stage(partition, &native.raw_cache, None)
                .await
                .unwrap();
            let again = native
                .storage
                .load_sign_stage(partition, &native.raw_cache, None)
                .await
                .unwrap();
            let fast = native
                .storage
                .load_fast_sign_stage(partition, &native.raw_cache, None)
                .await
                .unwrap();
            let eager_rows = native
                .load_query_partition(partition, &NoOpMetricsCollector)
                .await
                .unwrap()
                .storage
                .len();
            assert_eq!(fast.is_some(), eager_rows == sign.len());
            assert_eq!(sign.len(), planes[partition * 2].0.num_rows());
            assert_eq!(
                sign.row_ids().next().map(std::ptr::from_ref),
                again.row_ids().next().map(std::ptr::from_ref),
                "repeated translation must reuse the charged address buffer"
            );
            sign_addresses.push(sign.row_ids().copied().collect::<Vec<_>>());
        }
        let eager = open_with_session(dir.as_str(), Session::default()).await;
        let eager_index = eager
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let expected = search_global(&eager_index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        let result = search_global(&index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        assert_eq!(result_bits(&result), result_bits(&expected));
        let truth =
            super::ground_truth(&dataset, "vector", query.key.as_ref(), 8, DistanceType::L2).await;
        assert!(
            result_bits(&result)
                .0
                .iter()
                .filter(|id| truth.contains(id))
                .count()
                >= 4
        );
        snapshots.push((dataset.clone(), sign_addresses));
    }
    assert_ne!(snapshots[0].1, snapshots[1].1);
    // The clone shares source files but develops a different translation.
    // Its cached addresses must not leak back into the source snapshots.
    let clone_dir = TempStrDir::default();
    let mut source = snapshots[0].0.clone();
    let source_version = source.version().version;
    source
        .shallow_clone(clone_dir.as_str(), source_version, None)
        .await
        .unwrap();
    // Shallow cloning creates a new session. Reopen in the same cache pool
    // before checking whether physical file entries are shared.
    let mut cloned = crate::DatasetBuilder::from_uri(clone_dir.as_str())
        .with_session(source.session.clone())
        .load()
        .await
        .unwrap();
    cloned.delete("i > 127").await.unwrap();
    compact_files(
        &mut cloned,
        CompactionOptions {
            target_rows_per_fragment: 1024,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let clone_index = cloned
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let native_clone = lazy_index(&clone_index);
    for partition in 0..4 {
        for plane in 0..2 {
            let loaded = native_clone
                .storage
                .load_plane_entry(partition, plane, &native_clone.raw_cache, None)
                .await
                .unwrap();
            assert!(
                Arc::ptr_eq(&planes[partition * 2 + usize::from(plane)], &loaded),
                "a shallow clone must share entries for the same physical file"
            );
        }
    }
    let eager_clone = open_with_session(clone_dir.as_str(), Session::default()).await;
    let eager_clone_index = eager_clone
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        result_bits(
            &search_global(&clone_index, &query, Arc::new(NoFilter))
                .await
                .unwrap()
        ),
        result_bits(
            &search_global(&eager_clone_index, &query, Arc::new(NoFilter))
                .await
                .unwrap()
        )
    );
    // Reopening an earlier snapshot must reuse its own translation, even
    // after the same raw planes were queried through a newer mapping.
    for (snapshot, expected) in snapshots {
        let index = snapshot
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let native = lazy_index(&index);
        for (partition, expected) in expected.into_iter().enumerate() {
            let sign = native
                .storage
                .load_sign_stage(partition, &native.raw_cache, None)
                .await
                .unwrap();
            assert_eq!(sign.row_ids().copied().collect::<Vec<_>>(), expected);
        }
    }
}

#[rstest::rstest]
#[tokio::test]
async fn eager_rq_filtered_scores_follow_stable_ids_after_compaction(
    #[values(false, true)] row_addr_domain: bool,
) {
    let dir = TempStrDir::default();
    let (mut dataset, batch) =
        native_fixture_with_stable_ids(dir.as_str(), true, row_addr_domain).await;
    assert!(dataset.manifest().uses_stable_row_ids());
    let predicate = "i % 3 != 1";
    // The index is searched directly here, below the exec that translates its
    // hits, so its prefilter and its results are both in the domain the
    // segment stores. They are read after the compaction below, where an
    // address-domain segment's rows end up.
    let predicate_live = "i % 3 != 1 AND i % 5 != 0 AND i % 11 != 2";
    dataset.delete("i % 5 = 0").await.unwrap();
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    dataset.delete("i % 11 = 2").await.unwrap();
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let (allowed, expected_live) = if row_addr_domain {
        (
            super::row_addrs_matching(&dataset, predicate).await,
            super::row_addrs_matching(&dataset, predicate_live).await,
        )
    } else {
        (
            super::row_ids_matching(&dataset, predicate).await,
            super::row_ids_matching(&dataset, predicate_live).await,
        )
    };
    assert_eq!(allowed, expected_live);
    let indices = dataset.load_indices().await.unwrap();
    let index = dataset
        .open_vector_index("vector", &indices[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();

    // Score every indexed row before intersecting with the table scan. This
    // reference neither builds an offset mask nor uses a heap threshold.
    let query = lazy_test_query(
        batch["vector"].as_fixed_size_list().value(2),
        batch.num_rows(),
        4,
    );
    let universe = search_global(&index, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    let mask = Arc::new(RowAddrMask::AllowList(allowed.into_iter().collect()));
    let filter = DatasetPreFilter::new_with_filter_future(
        Arc::new(dataset),
        &indices,
        Some(async move { Ok(mask) }.boxed()),
        row_addr_domain,
    );
    let actual = search_global(&index, &query, Arc::new(filter))
        .await
        .unwrap();
    // A global heap batch has no output ordering. Rank by score and use row
    // ID to break ties, retaining every score bit for comparison.
    let ranked = |batch: &RecordBatch| {
        let (ids, scores) = result_bits(batch);
        ids.into_iter()
            .zip(scores)
            .sorted_unstable_by(|(id_a, a), (id_b, b)| {
                f32::from_bits(*a)
                    .total_cmp(&f32::from_bits(*b))
                    .then(id_a.cmp(id_b))
            })
            .collect::<Vec<_>>()
    };
    let expected = ranked(&universe)
        .into_iter()
        .filter(|(id, _)| expected_live.contains(id))
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), expected_live.len());
    assert_eq!(ranked(&actual), expected);
}

#[derive(Debug, Clone, Copy)]
enum FragmentReuseFilter {
    Unfiltered,
    AllowList,
    BlockList,
}

#[rstest]
#[case::compaction(false)]
#[case::stable_partition(true)]
#[tokio::test]
async fn test_native_strategy_scoring_through_fragment_reuse(
    #[case] tagged: bool,
    #[values(
        NativeScanFactory::Whole(RabitCacheLayout::Planes),
        NativeScanFactory::Survivors(ExIndex::Identity, RabitScanScope::Query),
        NativeScanFactory::Survivors(ExIndex::Compact, RabitScanScope::Query)
    )]
    factory: NativeScanFactory,
    #[values(
        FragmentReuseFilter::Unfiltered,
        FragmentReuseFilter::AllowList,
        FragmentReuseFilter::BlockList
    )]
    filter_kind: FragmentReuseFilter,
    #[values(ApproxMode::Normal, ApproxMode::Accurate)] mode: ApproxMode,
) {
    let dir = TempStrDir::default();
    let session = Arc::new(Session::default().with_rabit_scan_factory(Arc::new(factory)));
    let (mut dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    // Search for a deleted row: admitting its stale entry into the heap would
    // both return the wrong address and tighten the pruning threshold.
    let key = batch["vector"].as_fixed_size_list().value(7);
    dataset.delete("i % 17 = 7").await.unwrap();
    if tagged {
        let old_fragments = dataset.fragments().clone();
        let source_ids = old_fragments.iter().map(|f| f.id).collect::<Vec<_>>();
        let (transition, new_fragments) =
            crate::index::frag_reuse_reader::tests::prepare_partition(&dataset, &source_ids, 10)
                .await;
        let fri = crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: old_fragments.as_ref().clone(),
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index: Some(fri),
            },
            None,
        );
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
    } else {
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 100,
                max_rows_per_group: 16,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    }
    assert_eq!(dataset.fragments().len(), 2);

    // A second move exercises composed translation, including a deletion
    // recorded after the original index and first mapping were written.
    dataset.delete("i = 8").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1024,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    let predicate = match filter_kind {
        FragmentReuseFilter::Unfiltered => "true",
        FragmentReuseFilter::AllowList | FragmentReuseFilter::BlockList => "i % 3 = 0",
    };
    let live = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let live_ids = live[ROW_ID].as_primitive::<UInt64Type>();
    let mask = match filter_kind {
        FragmentReuseFilter::Unfiltered => None,
        FragmentReuseFilter::AllowList => Some(RowAddrMask::AllowList(
            live_ids.values().iter().copied().collect(),
        )),
        FragmentReuseFilter::BlockList => {
            let excluded = dataset
                .scan()
                .filter("i % 3 != 0")
                .unwrap()
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            Some(RowAddrMask::BlockList(
                excluded[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect(),
            ))
        }
    };
    let filter: Arc<dyn PreFilter> = if let Some(mask) = mask {
        let mask = Arc::new(mask);
        Arc::new(DatasetPreFilter::new_with_filter_future(
            Arc::new(dataset.clone()),
            &dataset.load_indices().await.unwrap(),
            Some(async move { Ok(mask) }.boxed()),
            false,
        ))
    } else {
        Arc::new(NoFilter)
    };
    let ordinary = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    dataset
        .table_state
        .set_session(session.table_session.clone());
    dataset.session = session;
    let lazy = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    for k in [8, 256] {
        if k == 256 {
            lazy.prewarm().await.unwrap();
        }
        let mut query = lazy_test_query(key.clone(), k, 4);
        query.approx_mode = mode;
        let expected = search_global(&ordinary, &query, filter.clone())
            .await
            .unwrap();
        let actual = search_global(&lazy, &query, filter.clone()).await.unwrap();
        assert_eq!(result_bits(&actual), result_bits(&expected));
        assert_eq!(actual.num_rows(), k.min(live.num_rows()));
        assert!(
            result_bits(&actual)
                .0
                .iter()
                .all(|row| live_ids.values().contains(row))
        );
        if k == 8 {
            let truth = dataset
                .scan()
                .filter(predicate)
                .unwrap()
                .nearest("vector", key.as_ref(), k)
                .unwrap()
                .prefilter(true)
                .use_index(false)
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            let truth = truth[ROW_ID].as_primitive::<UInt64Type>();
            assert_eq!(truth.len(), k);
            assert!(
                result_bits(&actual)
                    .0
                    .iter()
                    .filter(|id| truth.values().contains(id))
                    .count()
                    >= 4
            );
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum NativeScanFactory {
    Whole(RabitCacheLayout),
    Survivors(ExIndex, RabitScanScope),
}

impl super::super::rabit_scan::RabitScanFactory for NativeScanFactory {
    fn create(
        &self,
        _file: &IndexFileKey,
        _origin: OriginLatencyClass,
    ) -> Result<Arc<dyn super::super::rabit_scan::RabitScan>> {
        Ok(Arc::new(*self))
    }
}

#[async_trait]
impl super::super::rabit_scan::RabitScan for NativeScanFactory {
    fn cache_layout(&self) -> RabitCacheLayout {
        match self {
            Self::Whole(layout) => *layout,
            Self::Survivors(_, _) => RabitCacheLayout::Planes,
        }
    }

    fn search_partition_stream(
        &self,
        context: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        if context.query.approx_mode != ApproxMode::Fast {
            return Ok(None);
        }
        let stream = futures::stream::iter(context.probes.clone()).then(move |rank| {
            let context = context.clone();
            async move {
                let partition = context.partitions.value(rank) as usize;
                let distance = context.centroid_distances.value(rank);
                Ok(context.search_partition(partition, distance).await?)
            }
        });
        Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream,
        ))))
    }

    async fn search(
        &self,
        context: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<RecordBatch>> {
        context.pre_filter.wait_for_ready().await?;
        let mut heap: std::collections::BinaryHeap<lance_index::vector::graph::OrderedNode<u64>> =
            std::collections::BinaryHeap::new();
        for probe in context.probes.clone() {
            let partition = context.partitions.value(probe) as usize;
            match self {
                Self::Whole(_) => {
                    let prepared = context
                        .prepare_partition(partition, context.centroid_distances.value(probe))
                        .await?;
                    context.score_partition(prepared, &mut heap)?;
                }
                Self::Survivors(index, scope) => {
                    let sign = context
                        .prepare_sign_partition_with_scope(
                            partition,
                            context.centroid_distances.value(probe),
                            *scope,
                        )
                        .await?
                        .expect("fixture supports native sign preparation");
                    let mut survivors = Vec::new();
                    let mut counts = StagePruneCounts::default();
                    select_full_survivors(
                        &sign.stage.lower_bounds,
                        sign.accept.as_deref(),
                        context.query.upper_bound,
                        heap.peek()
                            .filter(|_| {
                                heap.len()
                                    >= context.query.k
                                        * context.query.refine_factor.unwrap_or(1) as usize
                            })
                            .map(|node| node.dist.0),
                        &mut survivors,
                        &mut counts,
                    );
                    let gathered = match index {
                        ExIndex::Identity => GatheredRabitEx::Native {
                            batch: context
                                .storage()
                                .load_plane(
                                    partition,
                                    1,
                                    context.cache(),
                                    context.metrics.io_stats(),
                                )
                                .await?,
                            index: *index,
                            source: None,
                            origin_row_reads: 0,
                        },
                        ExIndex::Compact => {
                            context
                                .storage()
                                .gather_rabit_ex_rows(
                                    partition,
                                    &survivors,
                                    GatherPlan {
                                        planes: [PlaneSource::Sparse; 2],
                                        origin_whole: [false; 2],
                                    },
                                    None,
                                    context.cache(),
                                    context.metrics.io_stats(),
                                )
                                .await?
                        }
                    };
                    context.score_rabit_survivors(
                        &sign,
                        &survivors,
                        counts,
                        &gathered,
                        &mut heap,
                        |_| {},
                    )?;
                }
            }
        }
        Ok(Some(context.finish(heap)?))
    }
}

#[rstest]
#[tokio::test]
async fn fast_plane_search_matches_native_scores(
    #[values(false, true)] controlled: bool,
    #[values(false, true)] compact: bool,
) {
    let dir = TempStrDir::default();
    let (mut dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    if compact {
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
    let configured = open_with_session(
        dir.as_str(),
        Session::default()
            .with_rabit_scan_factory(Arc::new(NativeScanFactory::Whole(RabitCacheLayout::Planes))),
    )
    .await;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 4);
    query.approx_mode = ApproxMode::Fast;
    query.refine_factor = Some(2);
    let mut outputs = Vec::new();
    for ds in [&dataset, &configured] {
        let index = ds
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let (parts, distances) = index.find_partitions(&query).unwrap();
        let control = controlled.then(|| {
            Arc::new(RowBudget {
                limit: usize::MAX,
                ..Default::default()
            }) as Arc<dyn PartitionSearchControl>
        });
        let filter = Arc::new(DatasetPreFilter::new(
            Arc::new(ds.clone()),
            &ds.load_indices().await.unwrap(),
            None,
        ));
        let batches = index
            .clone()
            .search_partitions(
                query.clone(),
                Arc::new(parts.clone()),
                Arc::new(distances),
                0,
                parts.len(),
                filter,
                control,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        outputs.push(batches.iter().map(result_bits).collect::<Vec<_>>());
        let native = lazy_index(&index);
        if !compact && native.uses_rabit_plane_cache() {
            for &part in parts.values() {
                if native.storage.partition_size(part as usize) > 0 {
                    assert!(
                        native
                            .raw_cache
                            .peek_resident_with_key(&native.storage.plane_key(part as usize, 0))
                            .await
                    );
                    assert!(
                        !native
                            .raw_cache
                            .peek_resident_with_key(&native.storage.plane_key(part as usize, 1))
                            .await
                    );
                }
            }
        }
    }
    assert!(!outputs[0].iter().all(|(ids, _)| ids.is_empty()));
    assert_eq!(outputs[0], outputs[1]);
}

#[rstest]
#[case::partition(RabitCacheLayout::Partition)]
#[case::planes(RabitCacheLayout::Planes)]
#[tokio::test]
async fn test_whole_scoring_reuses_selected_prewarm(#[case] layout: RabitCacheLayout) {
    struct IoMetrics(lance_io::scheduler::IoStats);
    impl lance_index::metrics::MetricsCollector for IoMetrics {
        fn record_parts_loaded(&self, _: usize) {}
        fn record_index_loads(&self, _: usize) {}
        fn record_comparisons(&self, _: usize) {}
        fn io_stats(&self) -> Option<lance_io::scheduler::IoStats> {
            Some(self.0.clone())
        }
    }
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
    let ordinary = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let expected = search_global(&ordinary, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    let truth =
        super::ground_truth(&dataset, "vector", query.key.as_ref(), 8, DistanceType::L2).await;
    let configured = open_with_session(
        dir.as_str(),
        Session::default().with_rabit_scan_factory(Arc::new(NativeScanFactory::Whole(layout))),
    )
    .await;
    let index = configured
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(
        lazy_index(&index).uses_rabit_plane_cache(),
        layout == RabitCacheLayout::Planes
    );
    index.prewarm().await.unwrap();
    let (partitions, distances) = index.find_partitions(&query).unwrap();
    let io = lance_io::scheduler::IoStats::new();
    for &partition in partitions.values() {
        lazy_index(&index)
            .load_query_partition(partition as usize, &IoMetrics(io.clone()))
            .await
            .unwrap();
    }
    assert_eq!(
        io.snapshot().bytes_read,
        0,
        "ordinary reader consumes prewarmed cache"
    );
    let actual = index
        .search_partitions(
            query,
            Arc::new(partitions),
            Arc::new(distances),
            0,
            4,
            Arc::new(NoFilter),
            None,
            Arc::new(IoMetrics(io.clone())),
        )
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        io.snapshot().bytes_read,
        0,
        "whole scoring consumes prewarmed cache"
    );
    assert_eq!(actual.len(), 1);
    assert_eq!(result_bits(&actual[0]), result_bits(&expected));
    assert!(
        result_bits(&actual[0])
            .0
            .iter()
            .filter(|id| truth.contains(id))
            .count()
            >= 4,
        "recall must be >= 0.5"
    );
}

#[rstest]
#[case::unrefined(None, 8)]
#[case::unit_refinement(Some(1), 8)]
#[case::oversampled(Some(3), 24)]
#[tokio::test]
async fn test_native_strategy_scoring_preserves_refinement_candidates(
    #[case] refine_factor: Option<u32>,
    #[case] candidate_count: usize,
    #[values(
        NativeScanFactory::Whole(RabitCacheLayout::Planes),
        NativeScanFactory::Survivors(ExIndex::Identity, RabitScanScope::Query),
        NativeScanFactory::Survivors(ExIndex::Compact, RabitScanScope::Query)
    )]
    factory: NativeScanFactory,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, 4);
    query.refine_factor = refine_factor;
    let ordinary = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let expected = search_global(&ordinary, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    assert_eq!(expected.num_rows(), candidate_count);
    let configured = open_with_session(
        dir.as_str(),
        Session::default().with_rabit_scan_factory(Arc::new(factory)),
    )
    .await;
    let strategy = configured
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let actual = search_global(&strategy, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    assert_eq!(actual.num_rows(), candidate_count);
    assert_eq!(result_bits(&actual), result_bits(&expected));
    let truth =
        super::ground_truth(&dataset, "vector", query.key.as_ref(), 8, DistanceType::L2).await;
    assert!(
        result_bits(&actual)
            .0
            .iter()
            .filter(|row| truth.contains(row))
            .count()
            >= 4,
        "recall must be >= 0.5"
    );
}
const LAZY_METADATA_CACHE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
struct RecordingScanFactory {
    opens: Arc<AtomicUsize>,
    searches: Arc<AtomicUsize>,
    behavior: TestScanBehavior,
    cache_layout: RabitCacheLayout,
}

#[derive(Debug, Clone, Copy)]
enum TestScanBehavior {
    Full,
    SearchError,
    OpenError,
}

impl super::super::rabit_scan::RabitScanFactory for RecordingScanFactory {
    fn create(
        &self,
        _file: &IndexFileKey,
        _origin: OriginLatencyClass,
    ) -> Result<Arc<dyn super::super::rabit_scan::RabitScan>> {
        self.opens.fetch_add(1, Ordering::Relaxed);
        if matches!(self.behavior, TestScanBehavior::OpenError) {
            return Err(Error::invalid_input("injected RaBitQ factory failure"));
        }
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait]
impl super::super::rabit_scan::RabitScan for RecordingScanFactory {
    fn cache_layout(&self) -> RabitCacheLayout {
        self.cache_layout
    }

    async fn search(
        &self,
        _context: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<RecordBatch>> {
        self.searches.fetch_add(1, Ordering::Relaxed);
        if matches!(self.behavior, TestScanBehavior::SearchError) {
            Err(Error::internal("injected RaBitQ execution failure"))
        } else {
            Ok(None)
        }
    }
}

#[rstest]
#[case::fast(ApproxMode::Fast)]
#[case::normal(ApproxMode::Normal)]
#[case::accurate(ApproxMode::Accurate)]
#[tokio::test]
async fn governed_rabit_search_preserves_scoring_mode_and_plane_cache(#[case] mode: ApproxMode) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let strategy = Arc::new(RecordingScanFactory {
        opens: Arc::default(),
        searches: Arc::default(),
        behavior: TestScanBehavior::Full,
        cache_layout: RabitCacheLayout::Planes,
    });
    let configured = open_with_session(
        dir.as_str(),
        Session::default().with_rabit_scan_factory(strategy.clone()),
    )
    .await;
    let index = configured
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 4, 4);
    query.query_parallelism = 1;
    query.approx_mode = mode;
    query.refine_factor = Some(3);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let memory = SegmentSearchMemory::new(PartitionSearchMemory::for_pool(&pool).unwrap(), &index);
    let governed = with_search_memory(
        Some(memory),
        search_global(&index, &query, Arc::new(NoFilter)),
    )
    .await
    .unwrap();
    assert_eq!(governed.num_rows(), 12);
    assert_eq!(strategy.opens.load(Ordering::Relaxed), 1);
    assert_eq!(strategy.searches.load(Ordering::Relaxed), 0);
    assert_eq!(pool.reserved(), 0);
    let native = lazy_index(&index);
    let first = index.find_partitions(&query).unwrap().0.value(0) as usize;
    assert!(
        native
            .raw_cache
            .peek_resident_with_key(&native.storage.plane_key(first, 0))
            .await
    );
    assert_eq!(
        native
            .raw_cache
            .peek_resident_with_key(&native.storage.plane_key(first, 1))
            .await,
        mode != ApproxMode::Fast
    );

    let unchanged_mode = search_global(&index, &query, Arc::new(NoFilter))
        .await
        .unwrap();
    assert_eq!(strategy.searches.load(Ordering::Relaxed), 1);
    assert_eq!(result_bits(&governed), result_bits(&unchanged_mode));
}

/// Spawns the preparation of each partition admission grants and scores them
/// in chunks of up to [`ADMITTED_CHUNK`], ending a chunk early when admission
/// stalls, as a prefetching strategy does.
#[derive(Debug, Clone)]
struct AdmittedScanFactory {
    pool: Arc<dyn MemoryPool>,
    budget: Arc<ReadMemoryBudget>,
    /// When `false`, tries each preparation method outside an admission and
    /// in the admission of another partition.
    scopes_preparation: bool,
    searches: Arc<AtomicUsize>,
    max_held: Arc<AtomicUsize>,
    max_reserved: Arc<AtomicUsize>,
}

const ADMITTED_CHUNK: usize = 8;

impl super::super::rabit_scan::RabitScanFactory for AdmittedScanFactory {
    fn create(
        &self,
        _: &IndexFileKey,
        _: OriginLatencyClass,
    ) -> Result<Arc<dyn super::super::rabit_scan::RabitScan>> {
        Ok(Arc::new(self.clone()))
    }
}

#[async_trait]
impl super::super::rabit_scan::RabitScan for AdmittedScanFactory {
    fn cache_layout(&self) -> RabitCacheLayout {
        RabitCacheLayout::Planes
    }

    fn prepares_admitted_probes(&self) -> bool {
        true
    }

    async fn search(
        &self,
        context: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<RecordBatch>> {
        self.searches.fetch_add(1, Ordering::Relaxed);
        context.pre_filter.wait_for_ready().await?;
        let mut admissions = context.admit_probes();
        if !self.scopes_preparation {
            let admission = admissions.next().await.flatten().unwrap();
            let other = context.partitions.value(admission.rank + 1) as usize;
            let attempt = |partition: usize| {
                let context = context.clone();
                async move {
                    [
                        context.prepare_partition(partition, 0.0).await.err(),
                        context
                            .prepare_sign_partition_with_scope(
                                partition,
                                0.0,
                                RabitScanScope::Query,
                            )
                            .await
                            .err(),
                        context.search_partition(partition, 0.0).await.err(),
                    ]
                }
            };
            let mut errors = Vec::from(attempt(admission.partition_id).await);
            errors.extend(admission.scope(attempt(other)).await);
            let errors = errors.iter().flatten().map(ToString::to_string);
            return Err(Error::internal(errors.collect::<Vec<_>>().join("; ")));
        }
        let mut heap = std::collections::BinaryHeap::new();
        let mut chunk = Vec::new();
        let mut admissions = admissions.chain(futures::stream::iter([None]));
        while let Some(admission) = admissions.next().await {
            if let Some(admission) = admission {
                self.max_reserved
                    .fetch_max(self.pool.reserved(), Ordering::Relaxed);
                let context = context.clone();
                let (partition, distance) = (admission.partition_id, admission.centroid_distance);
                let prepare = async move { context.prepare_partition(partition, distance).await };
                // The spawned preparation outlives the admission.
                chunk.push(tokio::spawn(admission.scope(prepare)));
                self.max_held.fetch_max(chunk.len(), Ordering::Relaxed);
                if chunk.len() < ADMITTED_CHUNK {
                    continue;
                }
            }
            for prepared in chunk.drain(..) {
                context.score_partition(prepared.await.unwrap()?, &mut heap)?;
            }
        }
        Ok(Some(context.finish(heap)?))
    }

    fn search_partition_stream(
        &self,
        context: Arc<super::super::rabit_scan::RabitScanContext>,
    ) -> Result<Option<SendableRecordBatchStream>> {
        self.searches.fetch_add(1, Ordering::Relaxed);
        let (pool, max_reserved) = (self.pool.clone(), self.max_reserved.clone());
        // Discarding the stall signal is safe here because each partition is
        // searched to completion before the next admission is polled.
        let stream = context
            .admit_probes()
            .filter_map(std::future::ready)
            .then(move |admission| {
                let context = context.clone();
                let (pool, max_reserved) = (pool.clone(), max_reserved.clone());
                async move {
                    let search = context
                        .search_partition(admission.partition_id, admission.centroid_distance);
                    let batch = admission
                        .scope(async {
                            let batch = search.await;
                            max_reserved.fetch_max(pool.reserved(), Ordering::Relaxed);
                            batch
                        })
                        .await?;
                    Ok(batch)
                }
            });
        Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
            VECTOR_RESULT_SCHEMA.clone(),
            stream,
        ))))
    }
}

/// Opens the native fixture with an [`AdmittedScanFactory`] whose task pool
/// fits the `pooled_partitions` largest partitions, and the same index
/// without the strategy.
async fn open_admitted_scan(
    uri: &str,
    scopes_preparation: bool,
    pooled_partitions: usize,
) -> (
    RecordBatch,
    Arc<dyn VectorIndex>,
    Arc<dyn VectorIndex>,
    Arc<AdmittedScanFactory>,
) {
    let (dataset, batch) = native_fixture(uri).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let ordinary = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut bytes = ordinary.ivf_partition_payload_bytes().unwrap().unwrap();
    bytes.sort_unstable_by(|a, b| b.cmp(a));
    let capacity = bytes.iter().take(pooled_partitions).sum::<u64>() as usize;
    let strategy = Arc::new(AdmittedScanFactory {
        pool: Arc::new(GreedyMemoryPool::new(capacity)),
        budget: Arc::new(ReadMemoryBudget::new(64 << 20)),
        scopes_preparation,
        searches: Arc::default(),
        max_held: Arc::default(),
        max_reserved: Arc::default(),
    });
    let session = Session::default()
        .with_rabit_scan_factory(strategy.clone())
        .with_read_memory_budget(strategy.budget.clone());
    let index = open_with_session(uri, session)
        .await
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    (batch, index, ordinary, strategy)
}

/// An admitting strategy runs under a finite task pool, prepares one
/// partition at a time when the pool has no room and a bounded chunk when it
/// fits two, matches native results, and releases every charge.
#[rstest]
#[tokio::test]
async fn governed_rabit_search_runs_admitted_strategy(
    #[values(false, true)] governed: bool,
    #[values(false, true)] controlled: bool,
    #[values(0, 2)] pooled_partitions: usize,
) {
    let dir = TempStrDir::default();
    let (batch, index, ordinary, strategy) =
        open_admitted_scan(dir.as_str(), true, pooled_partitions).await;
    let pool = strategy.pool.clone();
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 4, 4);
    query.query_parallelism = 1;
    query.refine_factor = Some(3);
    let search = |index: Arc<dyn VectorIndex>, memory: Option<SegmentSearchMemory>| {
        let query = query.clone();
        async move {
            let (partitions, distances) = index.find_partitions(&query).unwrap();
            let control = controlled.then(|| {
                Arc::new(RowBudget {
                    limit: usize::MAX,
                    ..Default::default()
                }) as Arc<dyn PartitionSearchControl>
            });
            with_search_memory(
                memory,
                index.search_partitions(
                    query.clone(),
                    Arc::new(partitions),
                    Arc::new(distances),
                    0,
                    4,
                    Arc::new(NoFilter),
                    control,
                    Arc::new(NoOpMetricsCollector),
                ),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(result_bits)
            .collect::<Vec<_>>()
        }
    };
    let memory = governed
        .then(|| SegmentSearchMemory::new(PartitionSearchMemory::for_pool(&pool).unwrap(), &index));
    let selected = search(index.clone(), memory).await;
    assert_eq!(strategy.searches.load(Ordering::Relaxed), 1);
    assert_eq!(selected, search(ordinary, None).await);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(strategy.budget.reserved_bytes(), 0);
    let max_reserved = strategy.max_reserved.load(Ordering::Relaxed);
    if governed {
        // A partition is charged to the pool until it is scored. Only the
        // progress exception of an empty pool exceeds the capacity.
        assert_ne!(max_reserved, 0);
        let MemoryLimit::Finite(capacity) = pool.memory_limit() else {
            unreachable!("a greedy pool is finite")
        };
        if pooled_partitions > 0 {
            assert!(max_reserved <= capacity, "{max_reserved} > {capacity}");
        }
    }
    if !controlled {
        let max_held = strategy.max_held.load(Ordering::Relaxed);
        match (governed, pooled_partitions) {
            (false, _) => assert_eq!(max_held, 4),
            (true, 0) => assert_eq!(max_held, 1),
            (true, _) => assert!((2..4).contains(&max_held), "{max_held}"),
        }
    }
}

#[tokio::test]
async fn governed_controlled_strategy_paused_merged_consumer_releases_oversized_slot() {
    use crate::index::vector::ivf::search_memory::{ADMITTED_WHOLE, PartitionLoadPlan};
    use std::time::Duration;

    #[derive(Debug)]
    struct GatedControlledStrategy {
        probes_started: Arc<AtomicUsize>,
        probe0_entered: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
        probe0_release: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
        probe1_entered: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
    }

    impl super::super::rabit_scan::RabitScanFactory for GatedControlledStrategy {
        fn create(
            &self,
            _: &IndexFileKey,
            _: OriginLatencyClass,
        ) -> Result<Arc<dyn super::super::rabit_scan::RabitScan>> {
            Ok(Arc::new(Self {
                probes_started: self.probes_started.clone(),
                probe0_entered: self.probe0_entered.clone(),
                probe0_release: self.probe0_release.clone(),
                probe1_entered: self.probe1_entered.clone(),
            }))
        }
    }

    #[async_trait]
    impl super::super::rabit_scan::RabitScan for GatedControlledStrategy {
        fn cache_layout(&self) -> RabitCacheLayout {
            RabitCacheLayout::Planes
        }

        fn prepares_admitted_probes(&self) -> bool {
            true
        }

        async fn search(
            &self,
            _: Arc<super::super::rabit_scan::RabitScanContext>,
        ) -> Result<Option<RecordBatch>> {
            Ok(None)
        }

        fn search_partition_stream(
            &self,
            context: Arc<super::super::rabit_scan::RabitScanContext>,
        ) -> Result<Option<SendableRecordBatchStream>> {
            let probes_started = self.probes_started.clone();
            let probe0_entered = self.probe0_entered.clone();
            let probe0_release = self.probe0_release.clone();
            let probe1_entered = self.probe1_entered.clone();
            let admissions = context.admit_probes().filter_map(std::future::ready);
            let stream = futures::stream::try_unfold(
                (context, admissions),
                move |(context, mut admissions)| {
                    let probes_started = probes_started.clone();
                    let probe0_entered = probe0_entered.clone();
                    let probe0_release = probe0_release.clone();
                    let probe1_entered = probe1_entered.clone();
                    async move {
                        let Some(admission) = admissions.next().await else {
                            return Ok(None);
                        };
                        let probe_idx = probes_started.fetch_add(1, Ordering::SeqCst);
                        let part_id = admission.partition_id;
                        let dist = admission.centroid_distance;
                        let probe_context = context.clone();
                        let batch = admission
                            .scope(async move {
                                if probe_idx == 0 {
                                    let tx = probe0_entered.lock().unwrap().take();
                                    if let Some(tx) = tx {
                                        let _ = tx.send(());
                                    }
                                    let rx = probe0_release.lock().unwrap().take();
                                    if let Some(rx) = rx {
                                        let _ = rx.await;
                                    }
                                } else if probe_idx == 1 {
                                    let tx = probe1_entered.lock().unwrap().take();
                                    if let Some(tx) = tx {
                                        let _ = tx.send(());
                                    }
                                    std::future::pending::<()>().await;
                                }
                                probe_context.search_partition(part_id, dist).await
                            })
                            .await?;
                        Ok::<_, Error>(Some((batch, (context, admissions))))
                    }
                },
            )
            .map_err(|err| DataFusionError::External(Box::new(err)));
            Ok(Some(Box::pin(RecordBatchStreamAdapter::new(
                VECTOR_RESULT_SCHEMA.clone(),
                stream,
            ))))
        }
    }

    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    let probes_started = Arc::new(AtomicUsize::new(0));
    let (probe0_entered_tx, probe0_entered_rx) = tokio::sync::oneshot::channel();
    let (probe0_release_tx, probe0_release_rx) = tokio::sync::oneshot::channel();
    let (probe1_entered_tx, probe1_entered_rx) = tokio::sync::oneshot::channel();
    let strategy = Arc::new(GatedControlledStrategy {
        probes_started: probes_started.clone(),
        probe0_entered: Arc::new(std::sync::Mutex::new(Some(probe0_entered_tx))),
        probe0_release: Arc::new(std::sync::Mutex::new(Some(probe0_release_rx))),
        probe1_entered: Arc::new(std::sync::Mutex::new(Some(probe1_entered_tx))),
    });
    let session = Session::default().with_rabit_scan_factory(strategy);
    let index = open_with_session(dir.as_str(), session)
        .await
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();

    // 1-byte pool forces every partition into the exclusive oversized slot.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
    let search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let seg_mem = SegmentSearchMemory::new(search.clone(), &index);

    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 4, 2);
    query.query_parallelism = 1;
    query.refine_factor = Some(3);
    let (partitions, distances) = index.find_partitions(&query).unwrap();
    let control = Arc::new(RowBudget {
        limit: usize::MAX,
        ..Default::default()
    }) as Arc<dyn PartitionSearchControl>;

    let seg1 = with_search_memory(
        Some(seg_mem),
        index.search_partitions(
            query,
            Arc::new(partitions),
            Arc::new(distances),
            0,
            2,
            Arc::new(NoFilter),
            Some(control),
            Arc::new(NoOpMetricsCollector),
        ),
    )
    .await
    .unwrap();

    // Sibling segment yields immediately while Segment 1's strategy probe 0 is
    // still awaiting async I/O, simulating merged-stream downstream backpressure.
    let seg2 = Box::pin(futures::stream::once(async move {
        Ok::<_, DataFusionError>(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
    }));
    let mut merged = futures::stream::select(seg1, seg2);

    // One poll starts Segment 1's probe 0 and yields Segment 2's batch, then
    // the merged consumer pauses without polling again.
    let sibling_batch = merged.next().await.expect("sibling batch").unwrap();
    assert_eq!(sibling_batch.num_rows(), 0);

    tokio::time::timeout(Duration::from_secs(2), probe0_entered_rx)
        .await
        .expect("Segment 1 strategy probe 0 must acquire oversized slot on first poll")
        .unwrap();
    assert!(pool.reserved() > 0);

    // Release Segment 1's pending strategy I/O while keeping the merged consumer paused.
    probe0_release_tx.send(()).unwrap();

    // An unrelated query (independent PartitionSearchMemory sharing the same
    // pool) must acquire the exclusive oversized slot without resuming the
    // paused merged consumer.
    let q2_search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let q2_res = tokio::time::timeout(
        Duration::from_secs(2),
        q2_search.reserve_plan(PartitionLoadPlan::cold(1024 * 1024, ADMITTED_WHOLE)),
    )
    .await
    .expect("governed strategy probe must release oversized slot while merged consumer is paused")
    .unwrap();
    drop(q2_res);
    drop(q2_search);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        probes_started.load(Ordering::SeqCst),
        1,
        "demand-driven producer must not eagerly start probe 1 while probe 0 batch is unread"
    );

    // Resuming the merged consumer yields probe 0's batch.
    let probe0_batch = tokio::time::timeout(Duration::from_secs(2), merged.next())
        .await
        .expect("probe 0 batch ready")
        .expect("some batch")
        .unwrap();
    assert!(probe0_batch.num_rows() <= 12);

    // Trigger probe 1 (blocked indefinitely inside its admission), then drop
    // the stream to verify cancellation aborts the producer and frees the slot.
    assert!(merged.next().now_or_never().is_none());
    tokio::time::timeout(Duration::from_secs(2), probe1_entered_rx)
        .await
        .expect("probe 1 entered")
        .unwrap();
    assert!(pool.reserved() > 0);
    drop(merged);

    let q3_search = PartitionSearchMemory::for_pool(&pool).unwrap();
    let q3_res = tokio::time::timeout(
        Duration::from_secs(2),
        q3_search.reserve_plan(PartitionLoadPlan::cold(1024 * 1024, ADMITTED_WHOLE)),
    )
    .await
    .expect("dropping stream must abort in-flight governed strategy probe and free oversized slot")
    .unwrap();
    drop(q3_res);
    drop(q3_search);
    assert_eq!(pool.reserved(), 0);
}

/// An admitting strategy cannot prepare or search a partition outside an
/// admission of it.
#[tokio::test]
async fn governed_rabit_search_rejects_unadmitted_preparation() {
    let dir = TempStrDir::default();
    let (batch, index, _, strategy) = open_admitted_scan(dir.as_str(), false, 0).await;
    let pool = strategy.pool.clone();
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 4, 4);
    let memory = SegmentSearchMemory::new(PartitionSearchMemory::for_pool(&pool).unwrap(), &index);
    let error = with_search_memory(
        Some(memory),
        search_global(&index, &query, Arc::new(NoFilter)),
    )
    .await
    .unwrap_err();
    assert_eq!(
        error
            .to_string()
            .matches("outside a probe admission of it")
            .count(),
        6,
        "{error}"
    );
    assert_eq!(pool.reserved(), 0);
}

#[rstest]
#[case::fallback(TestScanBehavior::Full)]
#[case::execution_error(TestScanBehavior::SearchError)]
#[case::open_error(TestScanBehavior::OpenError)]
#[tokio::test]
async fn test_rabit_scan_factory_rebinds_from_current_session(
    #[case] behavior: TestScanBehavior,
    #[values(RabitCacheLayout::Partition, RabitCacheLayout::Planes)] cache_layout: RabitCacheLayout,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let vectors = batch["vector"].as_fixed_size_list();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let query = lazy_test_query(vectors.value(0), 8, 4);
    let truth =
        super::ground_truth(&dataset, "vector", query.key.as_ref(), 8, DistanceType::L2).await;
    let backend = Arc::new(QuickCacheBackend::with_capacity(4 * 1024 * 1024));
    let session = || {
        Session::with_index_cache_backend(
            backend.clone(),
            LAZY_METADATA_CACHE_BYTES,
            Arc::default(),
        )
    };
    let original = Arc::new(RecordingScanFactory {
        opens: Arc::default(),
        searches: Arc::default(),
        behavior: TestScanBehavior::Full,
        cache_layout,
    });
    assert!(session().rabit_scan_factory().is_none());
    let configured = session().with_rabit_scan_factory(original.clone());
    let installed = open_with_session(
        dir.as_str(),
        session().with_rabit_scan_factory(configured.rabit_scan_factory().unwrap()),
    )
    .await;
    let mut expected = None;
    for opening in 1..=2 {
        let index = installed
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            lazy_index(&index).uses_rabit_plane_cache(),
            cache_layout == RabitCacheLayout::Planes
        );
        let result = search_global(&index, &query, Arc::new(NoFilter))
            .await
            .unwrap();
        let actual = result_bits(&result);
        assert_eq!(original.opens.load(Ordering::Relaxed), opening);
        assert_eq!(original.searches.load(Ordering::Relaxed), opening);
        assert!(
            actual.0.iter().filter(|row| truth.contains(row)).count() >= 4,
            "recall must be >= 0.5"
        );
        if let Some(expected) = &expected {
            assert_eq!(&actual, expected);
        }
        expected = Some(actual);
    }
    let expected = expected.unwrap();

    // Sharing serialized file state never installs another session's strategy.
    let ordinary = open_with_session(dir.as_str(), session()).await;
    let index = ordinary
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(lazy_index(&index).rabit_scan.is_none());
    assert!(!lazy_index(&index).uses_rabit_plane_cache());
    assert_eq!(
        result_bits(
            &search_global(&index, &query, Arc::new(NoFilter))
                .await
                .unwrap()
        ),
        expected
    );
    assert_eq!(original.searches.load(Ordering::Relaxed), 2);

    let replacement_layout = match cache_layout {
        RabitCacheLayout::Partition => RabitCacheLayout::Planes,
        RabitCacheLayout::Planes => RabitCacheLayout::Partition,
    };
    let replacement = Arc::new(RecordingScanFactory {
        behavior,
        cache_layout: replacement_layout,
        opens: Arc::default(),
        searches: Arc::default(),
    });
    let replaced = open_with_session(
        dir.as_str(),
        session().with_rabit_scan_factory(replacement.clone()),
    )
    .await;
    let opened = replaced
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await;
    assert_eq!(replacement.opens.load(Ordering::Relaxed), 1);
    if matches!(behavior, TestScanBehavior::OpenError) {
        let error = opened.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected RaBitQ factory failure")
        );
        return;
    }
    let opened = opened.unwrap();
    assert_eq!(
        lazy_index(&opened).uses_rabit_plane_cache(),
        replacement_layout == RabitCacheLayout::Planes
    );
    let result = search_global(&opened, &query, Arc::new(NoFilter)).await;
    assert_eq!(replacement.searches.load(Ordering::Relaxed), 1);
    match behavior {
        TestScanBehavior::Full => assert_eq!(result_bits(&result.unwrap()), expected),
        TestScanBehavior::SearchError => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Internal { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("injected RaBitQ execution failure")
            );
        }
        TestScanBehavior::OpenError => unreachable!(),
    }
}

#[rstest]
#[tokio::test]
async fn test_partition_survivors_preserve_native_batches(
    #[values(false, true)] filtered: bool,
    #[values(false, true)] compact: bool,
    #[values(false, true)] tied: bool,
    #[values(ExIndex::Identity, ExIndex::Compact)] ex_index: ExIndex,
) {
    let dir = TempStrDir::default();
    let (mut dataset, mut batch) = native_fixture(dir.as_str()).await;
    if tied {
        let offsets = UInt32Array::from((0..256).map(|i| i % 4).collect::<Vec<u32>>());
        batch = RecordBatch::try_new(
            batch.schema(),
            vec![
                arrow::compute::take(&batch["vector"], &offsets, None).unwrap(),
                batch["i"].clone(),
            ],
        )
        .unwrap();
        dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = VectorIndexParams::with_ivf_rq_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(
                4,
                Arc::new(batch["vector"].as_fixed_size_list().slice(0, 4)),
            )
            .unwrap(),
            RQBuildParams::new(7),
        );
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
    }
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    if compact {
        dataset.delete("i % 17 = 0").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1024,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    }
    let ordinary = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let configured = open_with_session(
        dir.as_str(),
        Session::default().with_rabit_scan_factory(Arc::new(NativeScanFactory::Survivors(
            ex_index,
            RabitScanScope::Partition,
        ))),
    )
    .await;
    let strategy = configured
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let predicate = if filtered { "i % 3 = 0" } else { "true" };
    let live = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let filter: Arc<dyn PreFilter> = if filtered {
        let mask = Arc::new(RowAddrMask::AllowList(
            live[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied()
                .collect(),
        ));
        Arc::new(DatasetPreFilter::new_with_filter_future(
            Arc::new(dataset.clone()),
            &dataset.load_indices().await.unwrap(),
            Some(async move { Ok(mask) }.boxed()),
            false,
        ))
    } else {
        Arc::new(DatasetPreFilter::new(
            Arc::new(dataset.clone()),
            &dataset.load_indices().await.unwrap(),
            None,
        ))
    };
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 4);
    query.refine_factor = Some(3);
    let (partitions, distances) = ordinary.find_partitions(&query).unwrap();
    let partitions = Arc::new(partitions);
    let distances = Arc::new(distances);
    let mut found = Vec::new();
    for rank in 0..partitions.len() {
        let mut partition_query = query.clone();
        partition_query.dist_q_c = distances.value(rank);
        let expected = ordinary
            .search_in_partition(
                partitions.value(rank) as usize,
                &partition_query,
                filter.clone(),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let actual = strategy
            .clone()
            .search_partitions(
                query.clone(),
                partitions.clone(),
                distances.clone(),
                rank,
                rank + 1,
                filter.clone(),
                None,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(actual.len(), 1);
        assert_eq!(
            result_bits(&actual[0]),
            result_bits(&expected),
            "rank={rank}, filtered={filtered}, compact={compact}, tied={tied}"
        );
        assert!(actual[0].num_rows() <= 15);
        found.extend(result_bits(&actual[0]).0);
    }
    let truth = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .nearest("vector", query.key.as_ref(), 5)
        .unwrap()
        .prefilter(true)
        .use_index(false)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    assert!(
        truth[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .filter(|id| found.contains(id))
            .count()
            >= 3,
        "recall must be >= 0.5"
    );
}

/// The portable state survives an actual remap, while each view retains its
/// own translated addresses. Exercise both live and decoded state entries.
#[rstest]
#[case::v0_memory(false, false)]
#[case::v0_serialized(false, true)]
#[case::v1_memory(true, false)]
#[case::v1_serialized(true, true)]
#[tokio::test]
async fn portable_state_survives_remapping(#[case] tagged: bool, #[case] serialized: bool) {
    let dir = TempStrDir::default();
    let (_, batch) = native_fixture(dir.as_str()).await;
    let serial = Arc::new(SerializingCacheBackend::new());
    let backend: Arc<dyn CacheBackend> = if serialized {
        serial.clone()
    } else {
        Arc::new(QuickCacheBackend::with_capacity(4 * 1024 * 1024))
    };
    let make_session = |backend| {
        Session::with_index_cache_backend(backend, LAZY_METADATA_CACHE_BYTES, Arc::default())
            .with_rabit_scan_factory(Arc::new(NativeScanFactory::Survivors(
                ExIndex::Identity,
                RabitScanScope::Query,
            )))
    };
    let mut dataset = open_with_session(dir.as_str(), make_session(backend)).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let query = lazy_test_query(batch["vector"].as_fixed_size_list().value(7), 16, 4);
    dataset.delete("i % 17 = 7").await.unwrap();
    // Keep two outputs so the next compaction actually moves their rows.
    // A 128-row target consolidates these 241 surviving rows into one file.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            max_rows_per_group: 16,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    let old = dataset.clone();
    let index_meta = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|meta| meta.uuid == uuid)
        .unwrap()
        .clone();
    let store = dataset.storage_for_index(&index_meta).await.unwrap();
    let index_dir = dataset
        .indice_files_dir(&index_meta)
        .unwrap()
        .join(uuid.to_string());
    let index_path = index_dir.join(lance_index::INDEX_FILE_NAME);
    let state_key = IvfIndexStateCacheKey::new(&uuid, &store.store_prefix, index_path.as_ref());
    let initial = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    initial.prewarm().await.unwrap();
    drop(initial);
    let state = dataset.index_cache.get_with_key(&state_key).await.unwrap();
    let inserts = serial
        .serialized_insert_count(IvfStateEntryBox::TYPE_ID)
        .await;

    dataset.delete("i = 8").await.unwrap();
    if tagged {
        let old_fragments = dataset.fragments().clone();
        let ids = old_fragments.iter().map(|f| f.id).collect::<Vec<_>>();
        let (transition, new_fragments) =
            crate::index::frag_reuse_reader::tests::prepare_partition(&dataset, &ids, 10).await;
        let fri = crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: old_fragments.as_ref().clone(),
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index: Some(fri),
            },
            None,
        );
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
    } else {
        let compacted = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1024,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(compacted.fragments_removed, 2);
        assert_eq!(dataset.fragments().len(), 1);
    }
    // A serialized backend restart retains bytes but no live cache entries.
    let old = if serialized {
        dataset = open_with_session(dir.as_str(), make_session(Arc::new(serial.restart()))).await;
        dataset
            .checkout_version(old.version().version)
            .await
            .unwrap()
    } else {
        old
    };
    let mut cases = Vec::with_capacity(2);
    let mut addresses = Vec::with_capacity(2);
    let mut v0_id = None;
    for (view_id, view) in [&old, &dataset].into_iter().enumerate() {
        let metadata = view.load_indices().await.unwrap();
        let meta = metadata.iter().find(|m| m.uuid == uuid).unwrap();
        let mapping = open_row_id_remapping(view, meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        if view_id == 0 {
            assert!(matches!(mapping, Some((_, ResolvedRemapping::V0 { .. }))));
            v0_id = fri_cache_id(&mapping).copied();
            assert!(v0_id.is_some());
        } else if tagged {
            assert!(matches!(
                mapping,
                Some((_, ResolvedRemapping::V1Translate { .. }))
            ));
        } else {
            assert!(matches!(mapping, Some((_, ResolvedRemapping::V0 { .. }))));
            assert_ne!(v0_id.as_ref(), fri_cache_id(&mapping));
        }
        let live = view
            .scan()
            .filter("i % 3 = 0")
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
        let filter: Arc<dyn PreFilter> = Arc::new(DatasetPreFilter::new_with_filter_future(
            Arc::new(view.clone()),
            &metadata,
            Some(async move { Ok(mask) }.boxed()),
            false,
        ));
        let eager_dataset = crate::DatasetBuilder::from_uri(dir.as_str())
            .with_version(view.version().version)
            .load()
            .await
            .unwrap();
        let eager = eager_dataset
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let expected = result_bits(&search_global(&eager, &query, filter.clone()).await.unwrap());
        // Match DatasetPreFilter: select top-k from the filtered rows, not
        // a filtered subset of the unfiltered top-k.
        let truth = view
            .scan()
            .nearest("vector", query.key.as_ref(), 16)
            .unwrap()
            .filter("i % 3 = 0")
            .unwrap()
            .prefilter(true)
            .use_index(false)
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(truth.num_rows(), query.k);
        let truth: HashSet<_> = truth[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect();
        let recalled = expected.0.iter().filter(|row| truth.contains(row)).count();
        assert!(
            recalled >= 8,
            "recall >= 0.5: {recalled}/16 for view {view_id}"
        );
        let metrics = LocalMetricsCollector::default();
        let index = view
            .open_vector_index("vector", &uuid, &metrics)
            .await
            .unwrap();
        assert_eq!(
            metrics.index_loads.load(Ordering::Relaxed),
            0,
            "remapping must reuse portable state"
        );
        let result = search_global(&index, &query, filter.clone()).await.unwrap();
        assert_eq!(result_bits(&result), expected);
        let mut view_addresses = Vec::new();
        let native = lazy_index(&index);
        for part in 0..4 {
            let sign = native
                .storage
                .load_sign_stage(part, &native.raw_cache, None)
                .await
                .unwrap();
            let again = native
                .storage
                .load_sign_stage(part, &native.raw_cache, None)
                .await
                .unwrap();
            assert_eq!(
                sign.row_ids().next().map(std::ptr::from_ref),
                again.row_ids().next().map(std::ptr::from_ref),
                "repeated translation must reuse the charged address buffer"
            );
            view_addresses.extend(sign.row_ids().copied());
        }
        addresses.push(view_addresses);
        cases.push((view, filter, expected));
        let current_state = view.index_cache.get_with_key(&state_key).await.unwrap();
        assert_eq!(state.deep_size_of(), current_state.deep_size_of());
        if !serialized {
            assert!(Arc::ptr_eq(&state, &current_state));
        }
    }
    assert_ne!(
        addresses[0], addresses[1],
        "translated addresses must remain view-specific"
    );
    let check = async |i: usize| {
        let case = &cases[i];
        let metrics = LocalMetricsCollector::default();
        let index = case
            .0
            .open_vector_index("vector", &uuid, &metrics)
            .await
            .unwrap();
        assert_eq!(metrics.index_loads.load(Ordering::Relaxed), 0);
        assert_eq!(
            result_bits(&search_global(&index, &query, case.1.clone()).await.unwrap()),
            case.2
        );
    };
    for _ in 0..2 {
        check(0).await;
        check(1).await;
        tokio::join!(check(0), check(1));
    }
    if serialized {
        assert_eq!(
            serial
                .serialized_insert_count(IvfStateEntryBox::TYPE_ID)
                .await,
            inserts,
            "remapping and restart must not insert another serialized state"
        );
    }
    if tagged {
        // Identity requires coverage outside the FRI lineage, including its
        // destinations. Append an untouched fragment and index only its rows.
        let appended = batch.slice(0, 32);
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                None,
            )
            .await
            .unwrap();
        let untouched = dataset.fragments().last().unwrap().clone();
        let meta = dataset
            .create_index_builder(
                &["vector"],
                IndexType::Vector,
                &VectorIndexParams::ivf_flat(1, DistanceType::L2),
            )
            .name("identity_idx".into())
            .fragments(vec![untouched.id as u32])
            .await
            .unwrap();
        let mapping = open_row_id_remapping(&dataset, &meta, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(
            matches!(mapping, Some((_, ResolvedRemapping::V1Identity))),
            "{mapping:?}"
        );
        let index = dataset
            .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let filter: Arc<dyn PreFilter> = Arc::new(DatasetPreFilter::new_with_filter_future(
            Arc::new(dataset.clone()),
            std::slice::from_ref(&meta),
            None,
            false,
        ));
        let identity_query = lazy_test_query(query.key.clone(), query.k, 1);
        let first = search_global(&index, &identity_query, filter.clone())
            .await
            .unwrap();
        let truth = dataset
            .scan()
            .with_fragments(vec![untouched])
            .nearest("vector", query.key.as_ref(), 16)
            .unwrap()
            .use_index(false)
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        // Flat partition results retain heap order; the scanner sorts them.
        // Keep `first` unchanged for the exact reconstruction comparison below.
        let order = arrow::compute::sort_to_indices(&first[DIST_COL], None, None).unwrap();
        let ordered = arrow::compute::take_record_batch(&first, &order).unwrap();
        assert_eq!(result_bits(&ordered).0, result_bits(&truth).0);
        let metrics = LocalMetricsCollector::default();
        let reconstructed = dataset
            .open_vector_index("vector", &meta.uuid, &metrics)
            .await
            .unwrap();
        assert_eq!(metrics.index_loads.load(Ordering::Relaxed), 0);
        assert_eq!(
            result_bits(&first),
            result_bits(
                &search_global(&reconstructed, &identity_query, filter)
                    .await
                    .unwrap()
            )
        );
        for (reason, purpose, message) in [
            (
                MissingCoverageReason::NoDerivedCoverage,
                OpenPurpose::Query,
                "FRI query coverage is unavailable",
            ),
            (
                MissingCoverageReason::Unsupported,
                OpenPurpose::Maintenance,
                "cannot be translated by this build",
            ),
        ] {
            let result = dataset
                .open_vector_index_from_metadata_with_plan(
                    "vector",
                    &meta,
                    Some(&SegmentRemappingPlan::MissingCoverage(reason)),
                    purpose,
                    &NoOpMetricsCollector,
                )
                .await;
            let Err(error) = result else {
                panic!("warm state must not bypass the plan");
            };
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}

#[tokio::test]
async fn pinned_planes_backend_key_hash_and_size_bytes_parity() {
    use super::super::pinned_plane_cache_from_entries;
    use lance_index::vector::bq::planes::{EntryColumns, PlaneBatch, PlaneKey};
    use lance_index::vector::bq::storage::RABIT_CODE_COLUMN;

    let key0 = PlaneKey {
        partition: 7,
        plane: 0,
        entry_columns: EntryColumns::Codes,
    };
    let key1 = PlaneKey {
        partition: 7,
        plane: 1,
        entry_columns: EntryColumns::Codes,
    };
    let batch0 = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            RABIT_CODE_COLUMN,
            arrow_schema::DataType::UInt8,
            false,
        )])),
        vec![Arc::new(arrow_array::UInt8Array::from(vec![1u8, 2, 3, 4]))],
    )
    .unwrap();
    let batch1 = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            RABIT_CODE_COLUMN,
            arrow_schema::DataType::UInt8,
            false,
        )])),
        vec![Arc::new(arrow_array::UInt8Array::from(vec![
            5u8, 6, 7, 8, 9, 10,
        ]))],
    )
    .unwrap();
    let entry0 = Arc::new(PlaneBatch(batch0));
    let entry1 = Arc::new(PlaneBatch(batch1));

    #[derive(Debug, Default)]
    struct RecordingBackend {
        total_size_bytes: std::sync::atomic::AtomicUsize,
    }

    #[lance_derive::async_trait]
    impl lance_core::cache::CacheBackend for RecordingBackend {
        async fn get(
            &self,
            _key: &lance_core::cache::InternalCacheKey,
            _codec: Option<lance_core::cache::CacheCodec>,
        ) -> Option<lance_core::cache::CacheEntry> {
            None
        }

        async fn insert(
            &self,
            _key: &lance_core::cache::InternalCacheKey,
            _entry: lance_core::cache::CacheEntry,
            size_bytes: usize,
            _codec: Option<lance_core::cache::CacheCodec>,
        ) {
            self.total_size_bytes
                .fetch_add(size_bytes, std::sync::atomic::Ordering::SeqCst);
        }

        async fn get_or_insert<'a>(
            &self,
            _key: &lance_core::cache::InternalCacheKey,
            loader: lance_core::cache::CacheLoader<'a>,
            _codec: Option<lance_core::cache::CacheCodec>,
        ) -> Result<(lance_core::cache::CacheEntry, bool)> {
            let (entry, _) = loader.await?;
            Ok((entry, false))
        }

        async fn clear(&self) {}

        async fn num_entries(&self) -> usize {
            0
        }

        async fn size_bytes(&self) -> usize {
            self.total_size_bytes
                .load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    let recording_cache =
        lance_core::cache::LanceCache::with_backend(Arc::new(RecordingBackend::default()));
    recording_cache
        .insert_with_key(&key0, Arc::clone(&entry0))
        .await;
    recording_cache
        .insert_with_key(&key1, Arc::clone(&entry1))
        .await;
    let expected_size = recording_cache.size_bytes().await;
    assert!(expected_size > 0);

    // Verify exact key-hash and supplied entry-size accounting parity against canonical LanceCache insertion.
    let cache = pinned_plane_cache_from_entries([
        (
            PlaneKey {
                partition: 7,
                plane: 0,
                entry_columns: EntryColumns::Codes,
            },
            Arc::clone(&entry0),
        ),
        (
            PlaneKey {
                partition: 7,
                plane: 1,
                entry_columns: EntryColumns::Codes,
            },
            Arc::clone(&entry1),
        ),
    ])
    .await;
    assert_eq!(cache.size().await, 2);
    assert_eq!(cache.size_bytes().await, expected_size);
    let hit0 = cache.get_with_key(&key0).await.expect("plane 0 must hit");
    let hit1 = cache.get_with_key(&key1).await.expect("plane 1 must hit");
    assert!(Arc::ptr_eq(&hit0, &entry0));
    assert!(Arc::ptr_eq(&hit1, &entry1));
}

#[tokio::test]
async fn cache_partition_rows_spawn_cpu_ownership_and_coverage_invariance() {
    use crate::dataset::builder::DatasetBuilder;
    use crate::index::vector::ivf::search_memory::{
        ADMITTED_WHOLE, PartitionLoadPlan, PartitionSearchMemory, with_partition_memory,
    };
    use crate::session::ResidentColumnsSetting;
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use lance_select::RowSetOps;

    let tmp = tempfile::tempdir().unwrap();
    let uri = tmp.path().to_str().unwrap();
    let (dataset, data) = native_fixture(uri).await;
    let meta = dataset.load_indices().await.unwrap()[0].clone();
    let session =
        Arc::new(Session::default().with_index_resident_columns(ResidentColumnsSetting::On));
    let dataset = DatasetBuilder::from_uri(dataset.uri())
        .with_session(session)
        .load()
        .await
        .unwrap();
    let raw = dataset
        .open_vector_index("vector", &meta.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let ivf = lazy_index(&raw);

    // Verify:
    // (a) Non-cacheable PartitionEntry (`cache_whole_partition = false`) exercises
    //     the `cache_partition_rows` `spawn_cpu` ownership-transfer branch and
    //     releases its reservation deterministically even when the outer caller
    //     future is cancelled;
    // (b) Concurrent `cache_partition_rows` on a cacheable PartitionEntry
    //     populates `coverage_bytes` so `size_bytes()` grows while
    //     `immutable_size_bytes()` stays 100% invariant throughout concurrency.
    let mut uncached_entry = ivf.load_partition_entry(0, None).await.unwrap();
    uncached_entry.set_uncached();
    let uncached_entry = Arc::new(uncached_entry);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let mem = PartitionSearchMemory::for_pool(&pool).unwrap();
    let res = mem
        .reserve_plan(PartitionLoadPlan::cold(4 * 1024 * 1024, ADMITTED_WHOLE))
        .await
        .unwrap();
    assert_eq!(pool.reserved(), 4 * 1024 * 1024);

    // Use a fresh empty cache and deterministic `spawn_cpu` entry/release barrier
    // keyed by a sentinel partition_id so we synchronize strictly AFTER ownership
    // transfer into `spawn_cpu`, verify the reservation SURVIVES outer cancellation
    // until closure completion, and verify deterministic release once released.
    const HOOK_PARTITION_ID: usize = 0xdead_beef;
    let fresh_cache = lance_core::cache::LanceCache::with_capacity(64 * 1024 * 1024);
    let fresh_weak = lance_core::cache::WeakLanceCache::from(&fresh_cache);
    let uncached_for_cancel = Arc::clone(&uncached_entry);
    let res_for_cancel = res.clone();
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    struct HookGuard;
    impl Drop for HookGuard {
        fn drop(&mut self) {
            super::super::set_cache_partition_rows_cpu_hook(None);
        }
    }
    super::super::set_cache_partition_rows_cpu_hook(Some((
        HOOK_PARTITION_ID,
        entered_tx,
        release_rx,
    )));
    let _hook_guard = HookGuard;
    let cancel_task = tokio::spawn(async move {
        with_partition_memory(Some(res_for_cancel), async move {
            IVFIndex::<FlatIndex, RabitQuantizer>::cache_partition_rows(
                &fresh_weak,
                HOOK_PARTITION_ID,
                &uncached_for_cancel,
            )
            .await
        })
        .await
    });
    // Wait until the `spawn_cpu` closure has actually started executing with the
    // transferred reservation.
    tokio::time::timeout(std::time::Duration::from_secs(2), entered_rx)
        .await
        .expect("non-cacheable cache_partition_rows must enter spawn_cpu closure")
        .expect("entered_tx must fire before dropping");
    // Cancel the outer task AND drop the caller's clone of `res` while `spawn_cpu`
    // is still executing: the reservation MUST remain held until the closure finishes.
    cancel_task.abort();
    let _ = cancel_task.await;
    drop(res);
    tokio::task::yield_now().await;
    assert_eq!(
        pool.reserved(),
        4 * 1024 * 1024,
        "transferred reservation must survive outer cancellation while spawn_cpu is executing"
    );
    // Unblock `spawn_cpu` and verify the reservation releases deterministically upon exit.
    release_tx
        .send(())
        .expect("spawn_cpu closure should still be waiting on release barrier");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while pool.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect(
        "non-cacheable cache_partition_rows spawn_cpu reservation must release upon closure exit",
    );
    drop(_hook_guard);

    // Also verify a completed non-cacheable call populates rows and releases cleanly.
    let res_ok = mem
        .reserve_plan(PartitionLoadPlan::cold(4 * 1024 * 1024, ADMITTED_WHOLE))
        .await
        .unwrap();
    let fresh_cache_ok = lance_core::cache::LanceCache::with_capacity(64 * 1024 * 1024);
    let fresh_weak_ok = lance_core::cache::WeakLanceCache::from(&fresh_cache_ok);
    let rows_uncached = with_partition_memory(Some(res_ok.clone()), async {
        IVFIndex::<FlatIndex, RabitQuantizer>::cache_partition_rows(
            &fresh_weak_ok,
            0,
            &uncached_entry,
        )
        .await
    })
    .await
    .unwrap();
    assert!(!rows_uncached.is_empty());
    drop(res_ok);
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while pool.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("completed non-cacheable cache_partition_rows reservation must release");

    // Concurrent coverage growth on cacheable PartitionEntry: `immutable_size_bytes()`
    // must remain identical before, during, and after concurrent `cache_partition_rows`.
    let part_entry = Arc::new(ivf.load_partition_entry(0, None).await.unwrap());
    let imm_before = part_entry.immutable_size_bytes();
    let total_before = part_entry.size_bytes();
    assert_eq!(imm_before, total_before);

    let reader_entry = Arc::clone(&part_entry);
    let writer_entry = Arc::clone(&part_entry);
    let writer_cache = ivf.index_cache.clone();
    let (rows_res, observed_imms) = tokio::join!(
        async move {
            IVFIndex::<FlatIndex, RabitQuantizer>::cache_partition_rows(
                &writer_cache,
                0,
                &writer_entry,
            )
            .await
        },
        async move {
            let mut imms = Vec::with_capacity(64);
            for _ in 0..64 {
                imms.push(reader_entry.immutable_size_bytes());
                tokio::task::yield_now().await;
            }
            imms
        }
    );
    assert!(!rows_res.unwrap().is_empty());
    assert!(
        observed_imms.iter().all(|&sz| sz == imm_before),
        "immutable_size_bytes() must never change during concurrent cache_partition_rows"
    );
    let imm_after = part_entry.immutable_size_bytes();
    let total_after = part_entry.size_bytes();
    assert_eq!(
        imm_after, imm_before,
        "immutable_size_bytes() must remain 100% invariant after cache_partition_rows populates coverage_bytes"
    );
    assert!(
        total_after > total_before,
        "PartitionEntry::size_bytes() must still reflect coverage_bytes for DeepSizeOf/cache accounting"
    );

    // 4. Verify nearest search (direct/IVF + quantized rerank) executes cleanly
    //    with query-wide priority binding.
    let q_vec = data
        .column_by_name("vector")
        .unwrap()
        .as_fixed_size_list()
        .value(0);
    let batch_q = dataset
        .scan()
        .nearest("vector", q_vec.as_ref(), 10)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert!(batch_q.num_rows() > 0);
}
