// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::Duration;

use arrow::datatypes::Float32Type;
use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt32Array};
use bytes::Bytes;
use datafusion::error::DataFusionError;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{Error, Result};
use lance_datagen::{Dimension, array, gen_batch};
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::prefilter::PreFilter;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::vector::{PartitionSearchResult, Query, VECTOR_RESULT_SCHEMA, VectorIndex};
use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path as ObjPath, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, RenameOptions, Result as OSResult, StorageBackend,
};
use lance_linalg::distance::DistanceType;
use lance_select::RowAddrMask;
use tokio::sync::{Notify, Semaphore};
use tokio::time::timeout;

use super::{ANNIvfEarlySearchResults, ANNIvfSubIndexExec, AnnIndexMetrics};
use crate::dataset::ReadParams;
use crate::dataset::builder::DatasetBuilder;
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::vector::VectorIndexParams;
use crate::session::{RequestPlannerConfig, Session};
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

struct ToggleEmptyFilter {
    entered: Notify,
    ready: Semaphore,
    empty: AtomicBool,
}

impl ToggleEmptyFilter {
    fn pending() -> Self {
        Self {
            entered: Notify::new(),
            ready: Semaphore::new(0),
            empty: AtomicBool::new(false),
        }
    }

    fn ready_now() -> Self {
        let filter = Self::pending();
        filter.release_empty();
        filter
    }

    fn release_empty(&self) {
        self.empty.store(true, Ordering::Release);
        self.ready.close();
    }
}

#[async_trait]
impl PreFilter for ToggleEmptyFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.entered.notify_one();
        let _ = self.ready.acquire().await;
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        self.empty.load(Ordering::Acquire)
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        Arc::new(RowAddrMask::allow_nothing())
    }

    fn filter_row_ids<'a>(&self, _row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        Vec::new()
    }
}

/// Filter that becomes empty on the first `wait_for_ready` call without
/// blocking, simulating a pending prefilter that resolves empty while the first
/// partition is finishing.
struct EmptyOnFirstWaitFilter {
    ready: AtomicBool,
}

impl EmptyOnFirstWaitFilter {
    fn new() -> Self {
        Self {
            ready: AtomicBool::new(false),
        }
    }
}

#[async_trait]
impl PreFilter for EmptyOnFirstWaitFilter {
    async fn wait_for_ready(&self) -> Result<()> {
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    fn is_empty(&self) -> bool {
        false
    }

    fn selects_nothing(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        Arc::new(RowAddrMask::allow_nothing())
    }

    fn filter_row_ids<'a>(&self, _row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        Vec::new()
    }
}

/// `Storage` wrapper that gates reads on the files `is_gated` picks when `armed` is set.
#[derive(Debug)]
pub(super) struct GatedReads {
    is_gated: fn(&ObjPath) -> bool,
    armed: Arc<AtomicBool>,
    hit_gate: Arc<Notify>,
    release: Arc<Semaphore>,
}

impl GatedReads {
    pub(super) fn new(is_gated: fn(&ObjPath) -> bool) -> Self {
        Self {
            is_gated,
            armed: Arc::new(AtomicBool::new(false)),
            hit_gate: Arc::new(Notify::new()),
            release: Arc::new(Semaphore::new(0)),
        }
    }

    pub(super) fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }

    pub(super) fn release_all(&self) {
        self.armed.store(false, Ordering::Release);
        self.release.close();
    }
}

impl BackendWrapper for GatedReads {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(GatedStore {
            target: original,
            is_gated: self.is_gated,
            armed: self.armed.clone(),
            hit_gate: self.hit_gate.clone(),
            release: self.release.clone(),
        })
    }
}

#[derive(Debug)]
struct GatedStore {
    target: Arc<dyn StorageBackend>,
    is_gated: fn(&ObjPath) -> bool,
    armed: Arc<AtomicBool>,
    hit_gate: Arc<Notify>,
    release: Arc<Semaphore>,
}

impl GatedStore {
    async fn maybe_wait(&self, location: &ObjPath) {
        if self.armed.load(Ordering::Acquire) && (self.is_gated)(location) {
            self.hit_gate.notify_waiters();
            let _ = self.release.acquire().await;
        }
    }
}

impl std::fmt::Display for GatedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GatedStore")
    }
}

#[async_trait]
impl StorageBackend for GatedStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.target.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.target.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        self.maybe_wait(location).await;
        self.target.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &ObjPath, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.maybe_wait(location).await;
        self.target.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.target.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.target.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.target.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        self.target.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.target.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, opts: CopyOptions) -> OSResult<()> {
        self.target.copy_opts(from, to, opts).await
    }

    async fn rename_opts(&self, from: &ObjPath, to: &ObjPath, opts: RenameOptions) -> OSResult<()> {
        self.target.rename_opts(from, to, opts).await
    }
}

fn test_query(dim: usize, minimum_nprobes: usize, query_parallelism: i32) -> Query {
    Query {
        column: "vector".to_string(),
        key: Arc::new(Float32Array::from(vec![0.25_f32; dim])) as ArrayRef,
        k: 5,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes,
        maximum_nprobes: Some(minimum_nprobes),
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(DistanceType::L2),
        use_index: true,
        query_parallelism,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        rq_graph_scoring: Default::default(),
        segment_ef: Default::default(),
    }
}

/// WaRP request-planner preload accounting on a non-RQ flat index with an empty
/// prefilter:
/// - `minimum_nprobes = 1` cold pending -> `parts_loaded == 0`, `partitions_searched == 0`
/// - `minimum_nprobes = 2` 1-warm + 1-cold pending -> `parts_loaded == 0`, `partitions_searched == 1`
/// - `minimum_nprobes = 2` 2-cold pending -> `parts_loaded == 2`, `partitions_searched == 2`
/// - ready-empty via executor -> `parts_loaded == 0`, `partitions_searched == 0`
#[tokio::test]
async fn warp_request_planner_empty_prefilter_accounting() {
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
            FragmentRowCount::from(256),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::ivf_flat(4, DistanceType::L2);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    let open_planned = || {
        let uri = dir.as_str().to_owned();
        async move {
            let session = Arc::new(
                Session::default().with_ivf_request_planner(Some(RequestPlannerConfig::default())),
            );
            let ds = DatasetBuilder::from_uri(&uri)
                .with_read_params(ReadParams {
                    session: Some(session),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap();
            let index = ds
                .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            (ds, index)
        }
    };

    let run_initial = |index: Arc<dyn VectorIndex>,
                       minimum_nprobes: usize,
                       filter: Arc<ToggleEmptyFilter>,
                       auto_release: bool| async move {
        let query = test_query(16, minimum_nprobes, 1);
        let (partitions, dists) = index.find_partitions(&query).unwrap();
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        let stream = ANNIvfSubIndexExec::initial_search(
            index,
            query,
            Arc::new(partitions),
            Arc::new(dists),
            filter.clone(),
            metrics.clone(),
            state,
            None,
            None,
            None,
            None,
        );
        if auto_release {
            let release = async {
                filter.entered.notified().await;
                filter.release_empty();
            };
            let (batches, ()) = timeout(Duration::from_secs(10), async {
                tokio::join!(stream.try_collect::<Vec<_>>(), release)
            })
            .await
            .expect("WaRP initial_search must finish");
            let batches = batches.unwrap();
            assert!(batches.iter().all(|b| b.num_rows() == 0));
        } else {
            let batches = stream.try_collect::<Vec<_>>().await.unwrap();
            assert!(batches.iter().all(|b| b.num_rows() == 0));
        }
        let parts_loaded = metrics_set
            .clone_inner()
            .sum_by_name(lance_datafusion::utils::PARTS_LOADED_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0);
        (parts_loaded, metrics.partitions_searched.value())
    };

    // Case 1: minimum_nprobes=1 cold pending -> WaRP requires >=2 uncached so
    // nothing is preloaded; wait_for_ready short-circuits with 0 loads & 0 probes.
    let (_ds, index) = open_planned().await;
    let (parts_loaded, searched) =
        run_initial(index, 1, Arc::new(ToggleEmptyFilter::pending()), true).await;
    assert_eq!((parts_loaded, searched), (0, 0));

    // Case 2: minimum_nprobes=2 with 1-warm + 1-cold pending -> WaRP hits 1
    // cached partition (entries.len() == 1, uncached.len() == 1 < 2 so no I/O)
    // and reports parts_loaded == 0, partitions_searched == 1.
    let (_ds, index) = open_planned().await;
    let probe_query = test_query(16, 2, 1);
    let (partitions, _) = index.find_partitions(&probe_query).unwrap();
    let warm_part = partitions.value(0) as usize;
    let _ = index
        .search_in_partition(
            warm_part,
            &probe_query,
            Arc::new(lance_index::prefilter::NoFilter),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    let (parts_loaded, searched) =
        run_initial(index, 2, Arc::new(ToggleEmptyFilter::pending()), true).await;
    assert_eq!((parts_loaded, searched), (0, 1));

    // Case 3: minimum_nprobes=2 with 2-cold pending -> WaRP preloads both
    // partitions before wait_for_ready -> parts_loaded == 2, partitions_searched == 2.
    let (_ds, index) = open_planned().await;
    let (parts_loaded, searched) =
        run_initial(index, 2, Arc::new(ToggleEmptyFilter::pending()), true).await;
    assert_eq!((parts_loaded, searched), (2, 2));

    // Case 4: ready-empty via executor -> skipped before search_partitions ->
    // parts_loaded == 0, partitions_searched == 0.
    let (_ds, index) = open_planned().await;
    let (parts_loaded, searched) =
        run_initial(index, 2, Arc::new(ToggleEmptyFilter::ready_now()), false).await;
    assert_eq!((parts_loaded, searched), (0, 0));
}

/// R5 Finding #2 regression: on v2 `IVF_HNSW_SQ` with `query_parallelism=1` and
/// `minimum_nprobes=2`, when partition 0 is warm and finishes while the filter
/// turns empty and partition 1's cold read is delayed until after batch 0 is
/// yielded, `partitions_searched` must count both completed probes (`2`).
#[tokio::test]
async fn hnsw_streaming_pending_empty_filter_counts_all_completed_probes() {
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
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    let gate = Arc::new(GatedReads::new(|location| {
        location.as_ref().ends_with("index.idx") || location.as_ref().ends_with("auxiliary.idx")
    }));
    let ds = DatasetBuilder::from_uri(dir.as_str())
        .with_read_params(ReadParams {
            store_params: Some(StorageParams {
                backend_wrappers: vec![gate.clone()],
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let index = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(index.supports_prepared_partition_search());
    assert!(!index.supports_batch_partition_search());

    let query = test_query(16, 2, 1);
    let (partitions, dists) = index.find_partitions(&query).unwrap();
    assert_eq!(partitions.len(), 2);

    // Warm partition 0 only; partition 1 stays cold.
    let _ = index
        .search_in_partition(
            partitions.value(0) as usize,
            &query,
            Arc::new(lance_index::prefilter::NoFilter),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

    // Arm the store gate so partition 1's cold read blocks until we release it.
    gate.arm();

    let filter = Arc::new(EmptyOnFirstWaitFilter::new());
    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
    let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
    let mut stream = ANNIvfSubIndexExec::initial_search(
        index,
        query,
        Arc::new(partitions),
        Arc::new(dists),
        filter,
        metrics.clone(),
        state,
        None,
        None,
        None,
        None,
    );

    // Batch 0 must arrive early while partition 1 is blocked on its cold read.
    let first_batch = timeout(Duration::from_secs(10), stream.next())
        .await
        .expect("first HNSW partition batch must arrive before second cold read")
        .expect("stream must yield first batch")
        .unwrap();
    assert_eq!(first_batch.num_rows(), 0);
    assert_eq!(metrics.partitions_searched.value(), 1);

    // Release partition 1's cold read and drain the remaining stream.
    gate.release_all();
    let rest: Vec<RecordBatch> = timeout(Duration::from_secs(10), stream.try_collect())
        .await
        .expect("remaining stream must finish after releasing gate")
        .unwrap();
    assert_eq!(rest.len(), 1);
    assert_eq!(rest[0].num_rows(), 0);
    assert_eq!(metrics.partitions_searched.value(), 2);
}

/// Quantized IVF_RQ candidate refinement must NOT call
/// `score_partition_candidates` when coarse discovery returns zero candidates.
#[tokio::test]
async fn quantized_refine_empty_candidates_skips_rescore() {
    #[derive(Debug)]
    struct EmptyCandidatesRqIndex {
        score_calls: Arc<AtomicUsize>,
    }

    impl lance_core::deepsize::DeepSizeOf for EmptyCandidatesRqIndex {
        fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    #[async_trait]
    impl lance_index::Index for EmptyCandidatesRqIndex {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_index(self: Arc<Self>) -> Arc<dyn lance_index::Index> {
            self
        }
        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }
        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }
        fn index_type(&self) -> IndexType {
            IndexType::IvfRq
        }
        async fn calculate_included_frags(&self) -> Result<roaring::RoaringBitmap> {
            Ok(roaring::RoaringBitmap::new())
        }
    }

    #[async_trait]
    impl VectorIndex for EmptyCandidatesRqIndex {
        async fn search(
            &self,
            _: &Query,
            _: Arc<dyn PreFilter>,
            _: &dyn MetricsCollector,
        ) -> Result<RecordBatch> {
            unimplemented!()
        }
        fn find_partitions(&self, _: &Query) -> Result<(UInt32Array, Float32Array)> {
            unimplemented!()
        }
        fn total_partitions(&self) -> usize {
            2
        }
        async fn search_in_partition(
            &self,
            _: usize,
            _: &Query,
            _: Arc<dyn PreFilter>,
            _: &dyn MetricsCollector,
        ) -> Result<RecordBatch> {
            Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
        }
        async fn search_in_partition_with_candidates(
            &self,
            _: usize,
            _: &Query,
            _: Arc<dyn PreFilter>,
            _: &dyn MetricsCollector,
            _: usize,
        ) -> Result<PartitionSearchResult> {
            Ok(PartitionSearchResult {
                batch: RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()),
                candidates: Vec::new(),
            })
        }
        async fn score_partition_candidates(
            &self,
            _: usize,
            _: &Query,
            _: &[u32],
            _: &dyn MetricsCollector,
        ) -> Result<RecordBatch> {
            self.score_calls.fetch_add(1, Ordering::Relaxed);
            Ok(RecordBatch::new_empty(VECTOR_RESULT_SCHEMA.clone()))
        }
        fn supports_prepared_partition_search(&self) -> bool {
            true
        }
        fn is_loadable(&self) -> bool {
            false
        }
        fn use_residual(&self) -> bool {
            false
        }
        async fn load(
            &self,
            _: Arc<dyn lance_io::traits::Reader>,
            _: usize,
            _: usize,
        ) -> Result<Box<dyn VectorIndex>> {
            unimplemented!()
        }
        async fn partition_reader(
            &self,
            _: usize,
            _: bool,
            _: &dyn MetricsCollector,
        ) -> Result<datafusion::physical_plan::SendableRecordBatchStream> {
            unimplemented!()
        }
        async fn to_batch_stream(
            &self,
            _: bool,
        ) -> Result<datafusion::physical_plan::SendableRecordBatchStream> {
            unimplemented!()
        }
        fn num_rows(&self) -> u64 {
            10
        }
        fn row_ids(&self) -> Box<dyn Iterator<Item = &'_ u64> + '_> {
            unimplemented!()
        }
        async fn remap(
            &mut self,
            _: &lance_core::utils::row_addr_remap::RowAddrRemap,
        ) -> Result<()> {
            unimplemented!()
        }
        fn ivf_model(&self) -> &lance_index::vector::ivf::storage::IvfModel {
            unimplemented!()
        }
        fn quantizer(&self) -> lance_index::vector::quantizer::Quantizer {
            unimplemented!()
        }
        fn partition_size(&self, _: usize) -> usize {
            5
        }
        fn sub_index_type(
            &self,
        ) -> (
            lance_index::vector::v3::subindex::SubIndexType,
            lance_index::vector::quantizer::QuantizationType,
        ) {
            (
                lance_index::vector::v3::subindex::SubIndexType::Flat,
                lance_index::vector::quantizer::QuantizationType::Rabit,
            )
        }
        fn metric_type(&self) -> DistanceType {
            DistanceType::L2
        }
    }

    let score_calls = Arc::new(AtomicUsize::new(0));
    let index: Arc<dyn VectorIndex> = Arc::new(EmptyCandidatesRqIndex {
        score_calls: score_calls.clone(),
    });
    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
    let batch = ANNIvfSubIndexExec::search_partition(
        index,
        test_query(4, 1, 1),
        0,
        Arc::new(lance_index::prefilter::NoFilter),
        metrics,
        None,
        Some(2),
        None,
    )
    .await
    .unwrap();
    assert_eq!(batch.num_rows(), 0);
    assert_eq!(score_calls.load(Ordering::Relaxed), 0);
}

/// Ready-empty prefilters on both Branch 1 and Branch 2 of `initial_search`
/// must still reject invalid partition IDs and mismatched input lengths.
#[tokio::test]
async fn initial_search_ready_empty_validates_inputs_on_both_branches() {
    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col("vector", array::rand_vec::<Float32Type>(Dimension::from(8)))
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(64),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();

    for (parallelism, q_refine) in [(1, None), (2, None), (1, Some(2))] {
        let query = test_query(8, 1, parallelism);
        let filter: Arc<dyn PreFilter> = Arc::new(ToggleEmptyFilter::ready_now());
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));

        // Out-of-range partition ID.
        let err = ANNIvfSubIndexExec::initial_search(
            index.clone(),
            query.clone(),
            Arc::new(UInt32Array::from(vec![99])),
            Arc::new(Float32Array::from(vec![0.1])),
            filter.clone(),
            metrics.clone(),
            state.clone(),
            None,
            None,
            q_refine,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("out of range")
                || err.to_string().contains("quantized refinement requires"),
            "branch (p={parallelism}, qr={q_refine:?}) unexpected error: {err}"
        );

        // Mismatched partition / distance array lengths (for non-quantized-refine).
        if q_refine.is_none() {
            let err = ANNIvfSubIndexExec::initial_search(
                index.clone(),
                query,
                Arc::new(UInt32Array::from(vec![0, 1])),
                Arc::new(Float32Array::from(vec![0.1])),
                filter,
                metrics,
                state,
                None,
                None,
                None,
                None,
            )
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
            assert!(
                err.to_string().contains("does not match"),
                "branch (p={parallelism}) unexpected mismatch error: {err}"
            );
        }
    }
}

/// Branch 2 (`query_parallelism > 1` and `quantized_refine_factor`) on a cold
/// real `IVF_RQ` index with a ready-empty prefilter loads zero partitions and
/// records `partitions_searched == 0`.
#[tokio::test]
async fn branch2_ready_empty_ivf_rq_zero_io() {
    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        lance_index::vector::bq::RQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    for (parallelism, q_refine) in [(2, None), (1, Some(2))] {
        let cold = DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                session: Some(Arc::new(Session::default())),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let index = cold
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let query = test_query(32, 4, parallelism);
        let (partitions, dists) = index.find_partitions(&query).unwrap();
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        let batches = ANNIvfSubIndexExec::initial_search(
            index,
            query,
            Arc::new(partitions),
            Arc::new(dists),
            Arc::new(ToggleEmptyFilter::ready_now()),
            metrics.clone(),
            state,
            None,
            None,
            q_refine,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        assert!(batches.is_empty());
        let parts_loaded = metrics_set
            .clone_inner()
            .sum_by_name(lance_datafusion::utils::PARTS_LOADED_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert_eq!(parts_loaded, 0, "p={parallelism}, qr={q_refine:?}");
        assert_eq!(
            metrics.partitions_searched.value(),
            0,
            "p={parallelism}, qr={q_refine:?}"
        );
    }
}

/// Physical plan entry (`ANNIvfSubIndexExec`) carrying `refine_factor=0` on
/// native `IVF_RQ` (`query_parallelism=1`, `k=10001`, adaptive probes) must
/// still fail with `InvalidInput` even when the prefilter is already ready-empty.
#[tokio::test]
async fn physical_plan_entry_empty_prefilter_enforces_native_rq_refine_budget() {
    use crate::index::vector::ivf::v2::rabit_scan::{
        RabitCacheLayout, RabitScan, RabitScanContext, RabitScanFactory,
    };
    use crate::io::exec::utils::PreFilterSource;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_plan::empty::EmptyExec;
    use lance_index::vector::storage::{IndexFileKey, OriginLatencyClass};

    #[derive(Debug)]
    struct DeclineRabitScan;
    #[async_trait]
    impl RabitScan for DeclineRabitScan {
        fn cache_layout(&self) -> RabitCacheLayout {
            RabitCacheLayout::Planes
        }
        async fn search(&self, _ctx: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
            Ok(None)
        }
    }
    #[derive(Debug)]
    struct DeclineRabitFactory;
    impl RabitScanFactory for DeclineRabitFactory {
        fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
            Ok(Arc::new(DeclineRabitScan))
        }
    }

    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        lance_index::vector::bq::RQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let empty_rowids_schema = Arc::new(Schema::new(vec![Field::new(
        lance_core::ROW_ID,
        DataType::UInt64,
        true,
    )]));

    for (use_strategy, expected_substr) in [(true, "refine_factor=0"), (false, "refine_factor")] {
        let mut session = Session::default();
        if use_strategy {
            session = session.with_rabit_scan_factory(Arc::new(DeclineRabitFactory));
        } else {
            session = session.with_index_resident_columns(
                lance_index::vector::storage::ResidentColumnsSetting::On,
            );
        }
        let ds = Arc::new(
            DatasetBuilder::from_uri(dir.as_str())
                .with_read_params(ReadParams {
                    session: Some(Arc::new(session)),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let mut query = test_query(32, 4, 1);
        query.k = 10_001;
        query.refine_factor = Some(0);
        query.maximum_nprobes = None;

        let empty_filter_exec: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            Arc::new(EmptyExec::new(empty_rowids_schema.clone()));
        let plan = super::new_knn_exec(
            ds,
            &indices,
            &query,
            PreFilterSource::FilteredRowIds(empty_filter_exec),
            Default::default(),
            None,
            None,
        )
        .unwrap();
        let ctx = Arc::new(datafusion::execution::TaskContext::default());
        let err = plan
            .execute(0, ctx)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains(expected_substr),
            "use_strategy={use_strategy} expected {expected_substr:?}, got: {err}"
        );
    }
}

/// Resident `IVF_RQ` (`rabit_direct` path from #12011) executed through
/// `ANNIvfSubIndexExec::initial_search` must report `partitions_searched == 0`
/// (not `minimum_nprobes`) for both ready-empty and pending-empty prefilters.
#[tokio::test]
async fn resident_rabit_direct_empty_prefilter_reports_zero_partitions_searched() {
    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        lance_index::vector::bq::RQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    let ds = DatasetBuilder::from_uri(dir.as_str())
        .with_read_params(ReadParams {
            session: Some(Arc::new(Session::default().with_index_resident_columns(
                lance_index::vector::storage::ResidentColumnsSetting::On,
            ))),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let index = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query = test_query(32, 4, 1);
    let (partitions, dists) = index.find_partitions(&query).unwrap();
    assert_eq!(partitions.len(), 4);

    for is_pending in [false, true] {
        let filter: Arc<dyn PreFilter> = if is_pending {
            Arc::new(EmptyOnFirstWaitFilter::new())
        } else {
            Arc::new(ToggleEmptyFilter::ready_now())
        };
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
        let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));
        let batches = ANNIvfSubIndexExec::initial_search(
            index.clone(),
            query.clone(),
            Arc::new(partitions.clone()),
            Arc::new(dists.clone()),
            filter,
            metrics.clone(),
            state,
            None,
            None,
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 0, "is_pending={is_pending}");
        assert_eq!(
            metrics.partitions_searched.value(),
            0,
            "resident rabit_direct must report 0 partitions_searched (is_pending={is_pending})"
        );
        let hits = metrics_set
            .clone_inner()
            .sum_by_name(lance_datafusion::utils::INDEX_CACHE_HITS_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0);
        let misses = metrics_set
            .clone_inner()
            .sum_by_name(lance_datafusion::utils::INDEX_CACHE_MISSES_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0);
        assert_eq!(hits, 0, "is_pending={is_pending}");
        assert_eq!(misses, 0, "is_pending={is_pending}");
    }
}

fn unwrap_lance_error(err: &DataFusionError) -> Option<&Error> {
    match err {
        DataFusionError::Context(_, inner) => unwrap_lance_error(inner),
        DataFusionError::External(inner) => inner.downcast_ref::<Error>(),
        _ => None,
    }
}

/// Physical plan entry for BOTH `ANNIvfBatchExec` (resident IVF_RQ, 2 queries,
/// positive nprobes) and `ANNIvfSubIndexExec` (fixed `nprobes=0`, native IVF_RQ)
/// must still reject `refine_factor=0` with `Error::InvalidInput` and zero
/// partition I/O when all segments' prefilters are empty.
#[tokio::test]
async fn physical_plan_batch_and_zero_nprobe_enforce_refine_factor_zero() {
    use crate::index::vector::ivf::v2::rabit_scan::{
        RabitCacheLayout, RabitScan, RabitScanContext, RabitScanFactory,
    };
    use crate::io::exec::utils::PreFilterSource;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_plan::empty::EmptyExec;
    use lance_index::vector::storage::{IndexFileKey, OriginLatencyClass, ResidentColumnsSetting};

    #[derive(Debug)]
    struct DeclineRabitScan;
    #[async_trait]
    impl RabitScan for DeclineRabitScan {
        fn cache_layout(&self) -> RabitCacheLayout {
            RabitCacheLayout::Planes
        }
        async fn search(&self, _ctx: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
            Ok(None)
        }
    }
    #[derive(Debug)]
    struct DeclineRabitFactory;
    impl RabitScanFactory for DeclineRabitFactory {
        fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
            Ok(Arc::new(DeclineRabitScan))
        }
    }

    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        lance_index::vector::bq::RQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let empty_rowids_schema = Arc::new(Schema::new(vec![Field::new(
        lance_core::ROW_ID,
        DataType::UInt64,
        true,
    )]));

    // 1. ANNIvfBatchExec with resident IVF_RQ, 2 queries, positive nprobes, refine_factor=0.
    let batch_ds = Arc::new(
        DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                session: Some(Arc::new(
                    Session::default().with_index_resident_columns(ResidentColumnsSetting::On),
                )),
                ..Default::default()
            })
            .load()
            .await
            .unwrap(),
    );
    let mut batch_query = test_query(32, 2, 1);
    batch_query.key = Arc::new(Float32Array::from(vec![0.1_f32; 64]));
    batch_query.refine_factor = Some(0);
    let batch_plan = super::batch::ANNIvfBatchExec::try_new(
        batch_ds,
        indices.as_ref().clone(),
        batch_query,
        2,
        PreFilterSource::FilteredRowIds(Arc::new(EmptyExec::new(empty_rowids_schema.clone()))),
    )
    .unwrap();
    let ctx = Arc::new(datafusion::execution::TaskContext::default());
    let batch_err = batch_plan
        .execute(0, ctx.clone())
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    let batch_lance_err = unwrap_lance_error(&batch_err).expect("expected wrapped lance::Error");
    assert!(
        matches!(batch_lance_err, Error::InvalidInput { .. }),
        "expected Error::InvalidInput for batch refine_factor=0, got {batch_lance_err:?}"
    );
    let batch_metrics = batch_plan.metrics().unwrap();
    assert_eq!(
        batch_metrics
            .sum_by_name(lance_datafusion::utils::PARTS_LOADED_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0),
        0
    );
    assert_eq!(
        batch_metrics
            .sum_by_name(lance_datafusion::utils::PARTITIONS_SEARCHED_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0),
        0
    );

    // 2. Single-query ANNIvfSubIndexExec with fixed nprobes=0 and refine_factor=0.
    for (use_strategy, expected_substr) in [(true, "refine_factor=0"), (false, "refine_factor")] {
        let mut session = Session::default();
        if use_strategy {
            session = session.with_rabit_scan_factory(Arc::new(DeclineRabitFactory));
        } else {
            session = session.with_index_resident_columns(ResidentColumnsSetting::On);
        }
        let ds = Arc::new(
            DatasetBuilder::from_uri(dir.as_str())
                .with_read_params(ReadParams {
                    session: Some(Arc::new(session)),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let mut query = test_query(32, 0, 1);
        query.minimum_nprobes = 0;
        query.maximum_nprobes = Some(0);
        query.refine_factor = Some(0);
        let plan = super::new_knn_exec(
            ds,
            &indices,
            &query,
            PreFilterSource::FilteredRowIds(Arc::new(EmptyExec::new(empty_rowids_schema.clone()))),
            Default::default(),
            None,
            None,
        )
        .unwrap();
        let err = plan
            .execute(0, ctx.clone())
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        let lance_err = unwrap_lance_error(&err).expect("expected wrapped lance::Error");
        assert!(
            matches!(lance_err, Error::InvalidInput { .. }),
            "use_strategy={use_strategy} expected Error::InvalidInput, got {lance_err:?}"
        );
        assert!(
            err.to_string().contains(expected_substr),
            "use_strategy={use_strategy} expected {expected_substr:?}, got: {err}"
        );
        let metrics = plan.metrics().unwrap();
        assert_eq!(
            metrics
                .sum_by_name(lance_datafusion::utils::PARTS_LOADED_METRIC)
                .map(|v| v.as_usize())
                .unwrap_or(0),
            0
        );
        assert_eq!(
            metrics
                .sum_by_name(lance_datafusion::utils::PARTITIONS_SEARCHED_METRIC)
                .map(|v| v.as_usize())
                .unwrap_or(0),
            0
        );
    }
}

/// Parallel Branch 2 (`query_parallelism=2`, `quantized_refine_factor=None`) on
/// plane-cache RaBitQ with an out-of-range partition ID must preserve the index's
/// underlying `Error::InvalidInput` variant (not convert it to `Error::Index`)
/// and perform zero partition I/O.
#[tokio::test]
async fn parallel_branch2_plane_cache_oob_preserves_invalid_input_variant() {
    use crate::index::vector::ivf::v2::rabit_scan::{
        RabitCacheLayout, RabitScan, RabitScanContext, RabitScanFactory,
    };
    use lance_index::vector::storage::{IndexFileKey, OriginLatencyClass};

    #[derive(Debug)]
    struct PlaneCacheScan;
    #[async_trait]
    impl RabitScan for PlaneCacheScan {
        fn cache_layout(&self) -> RabitCacheLayout {
            RabitCacheLayout::Planes
        }
        async fn search(&self, _ctx: Arc<RabitScanContext>) -> Result<Option<RecordBatch>> {
            Ok(None)
        }
    }
    #[derive(Debug)]
    struct PlaneCacheFactory;
    impl RabitScanFactory for PlaneCacheFactory {
        fn create(&self, _: &IndexFileKey, _: OriginLatencyClass) -> Result<Arc<dyn RabitScan>> {
            Ok(Arc::new(PlaneCacheScan))
        }
    }

    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<arrow::datatypes::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<Float32Type>(Dimension::from(32)),
        )
        .into_dataset(
            dir.as_str(),
            FragmentCount::from(1),
            FragmentRowCount::from(128),
        )
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_rq_params(
        DistanceType::L2,
        IvfBuildParams::new(4),
        lance_index::vector::bq::RQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;

    let ds = DatasetBuilder::from_uri(dir.as_str())
        .with_read_params(ReadParams {
            session: Some(Arc::new(
                Session::default().with_rabit_scan_factory(Arc::new(PlaneCacheFactory)),
            )),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    let index = ds
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query = test_query(32, 2, 2);
    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = Arc::new(AnnIndexMetrics::new(&metrics_set, 0));
    let state = Arc::new(ANNIvfEarlySearchResults::new(1, query.k));

    let err = ANNIvfSubIndexExec::initial_search(
        index,
        query,
        Arc::new(UInt32Array::from(vec![0, 99])),
        Arc::new(Float32Array::from(vec![0.1, 0.2])),
        Arc::new(ToggleEmptyFilter::ready_now()),
        metrics.clone(),
        state,
        Some(2),
        None,
        None,
        None,
    )
    .try_collect::<Vec<_>>()
    .await
    .unwrap_err();
    let lance_err = unwrap_lance_error(&err).expect("expected wrapped lance::Error");
    assert!(
        matches!(lance_err, Error::InvalidInput { .. }),
        "expected Error::InvalidInput for plane-cache Branch 2 OOB, got {lance_err:?}"
    );
    assert!(
        err.to_string().contains("out of range"),
        "unexpected error message: {err}"
    );
    assert_eq!(metrics.partitions_searched.value(), 0);
    assert_eq!(
        metrics_set
            .clone_inner()
            .sum_by_name(lance_datafusion::utils::PARTS_LOADED_METRIC)
            .map(|v| v.as_usize())
            .unwrap_or(0),
        0
    );
}
