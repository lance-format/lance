// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use tokio::sync::Notify;

use super::*;

struct GatedFilter {
    selected: Arc<RowAddrMask>,
    entered: Notify,
    ready: Semaphore,
    waits: AtomicUsize,
}

impl GatedFilter {
    fn new(selected: Arc<RowAddrMask>) -> Self {
        Self {
            selected,
            entered: Notify::new(),
            ready: Semaphore::new(0),
            waits: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl PreFilter for GatedFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.entered.notify_one();
        let _ = self.ready.acquire().await;
        Ok(())
    }

    fn is_empty(&self) -> bool {
        assert!(self.ready.is_closed(), "filter must be ready before use");
        false
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        assert!(self.ready.is_closed(), "filter must be ready before use");
        self.selected.clone()
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.mask().selected_indices(row_ids)
    }
}

#[rstest]
#[case::controlled(1, true)]
#[case::shared_heap(4, false)]
#[tokio::test]
async fn declined_fast_preserves_prefilter_readiness(
    #[case] nprobes: usize,
    #[case] controlled: bool,
) {
    let dir = TempStrDir::default();
    let (dataset, batch) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].metadata.uuid;
    let selected = Arc::new(RowAddrMask::from_allowed(
        row_ids_matching(&dataset, "i % 2 = 0")
            .await
            .into_iter()
            .collect(),
    ));
    let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 8, nprobes);
    query.approx_mode = ApproxMode::Fast;

    let strategy = Arc::new(DeclineScan::new(RabitCacheLayout::Planes));
    let (dataset, index) = open(
        dir.as_str(),
        uuid,
        session().with_rabit_scan_factory(strategy.clone()),
    )
    .await;
    let native = rabit_index(&index);
    let (partitions, distances) = index.find_partitions(&query).unwrap();
    assert_eq!(partitions.len(), nprobes);
    let sign_key = native.storage.plane_key(partitions.value(0) as usize, 0);
    assert!(!native.raw_cache.peek_resident_with_key(&sign_key).await);
    let probes = Probes {
        partitions: Arc::new(partitions),
        distances: Arc::new(distances),
    };
    let store = &dataset.table_state.object_store;
    store.io_stats_incremental();
    let filter = Arc::new(GatedFilter::new(selected.clone()));
    let trace = Arc::new(SearchTrace::default());
    let feedback = Arc::new(CountBatches::default());
    let control = controlled.then(|| feedback.clone() as Arc<dyn PartitionSearchControl>);
    let search = trace.scope(async {
        probes
            .search(
                &index,
                &query,
                filter.clone(),
                control,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
    });
    let release = async {
        filter.entered.notified().await;
        if controlled {
            timeout(DEADLINE, async {
                while !native.raw_cache.peek_resident_with_key(&sign_key).await {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("the controlled Fast sign read must finish while its prefilter is pending");
            let requests = store.io_stats_snapshot().requests;
            assert!(!code_reads(native, &requests, RABIT_CODE_COLUMN).is_empty());
            assert_eq!(feedback.0.load(Ordering::Relaxed), 0);
        }
        assert!(trace.prepared.lock().unwrap().is_empty());
        filter.ready.close();
    };
    let (result, ()) = timeout(DEADLINE + DEADLINE, async { tokio::join!(search, release) })
        .await
        .expect("Fast must finish after the prefilter becomes ready");
    assert_eq!(filter.waits.load(Ordering::Relaxed), 1);
    assert_eq!(trace.prepared.lock().unwrap().len(), nprobes);
    assert_eq!(
        strategy.controlled_calls.load(Ordering::Relaxed),
        usize::from(controlled)
    );
    assert_eq!(
        strategy.shared_calls.load(Ordering::Relaxed),
        usize::from(!controlled)
    );
    assert_eq!(feedback.0.load(Ordering::Relaxed), usize::from(controlled));
    let requests = store.io_stats_incremental().requests;
    assert!(!code_reads(native, &requests, RABIT_CODE_COLUMN).is_empty());
    assert!(code_reads(native, &requests, RABIT_BLOCKED_EX_CODE_COLUMN).is_empty());

    let (_eager_dataset, eager) = open(
        dir.as_str(),
        uuid,
        session().with_rabit_scan_factory(strategy),
    )
    .await;
    let eager_filter = Arc::new(GatedFilter::new(selected));
    eager_filter.ready.close();
    let whole = Arc::new(SearchTrace {
        force_whole: true,
        ..Default::default()
    });
    let control =
        controlled.then(|| Arc::new(CountBatches::default()) as Arc<dyn PartitionSearchControl>);
    let expected = whole
        .scope(probes.single_result(&eager, &query, eager_filter, control))
        .await;
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].num_rows(), query.k);
    assert_eq!(result_bits(&result[0]), result_bits(&expected));
}
