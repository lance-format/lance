// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{Display, Formatter};
use std::future::Future;
use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;
use datafusion::execution::TaskContext;
use futures::stream::BoxStream;
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{BatchCount, RowCount, array};
use lance_derive::async_trait;
use lance_index::vector::ivf::IvfBuildParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StoreResult, StorageBackend,
};
use rstest::rstest;
use tokio::sync::{Semaphore, mpsc};
use tokio::time::timeout;

use super::tests::StatsHolder;
use super::*;
use crate::dataset::WriteParams;
use crate::index::DatasetIndexExt;
use crate::index::vector::VectorIndexParams;
use crate::index::vector::coarse_quantizer::with_fingerprint;
#[cfg(feature = "substrait")]
use crate::io::exec::ann_proto::{
    ann_ivf_partition_exec_from_proto, ann_ivf_partition_exec_to_proto,
};

#[derive(Debug)]
struct OpenGate {
    claimed: AtomicBool,
    release: Semaphore,
    fail: AtomicBool,
}

#[derive(Debug)]
struct ColdOpens {
    gates: HashMap<Uuid, OpenGate>,
    started: mpsc::UnboundedSender<Uuid>,
    active: AtomicUsize,
    peak: AtomicUsize,
}

struct ActiveOpen<'a>(&'a AtomicUsize);

impl Drop for ActiveOpen<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct ColdOpenWrapper(Arc<ColdOpens>);

impl BackendWrapper for ColdOpenWrapper {
    fn wrap(&self, _: &str, target: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ColdOpenStore {
            target,
            opens: self.0.clone(),
        })
    }
}

#[derive(Debug)]
struct ColdOpenStore {
    target: Arc<dyn StorageBackend>,
    opens: Arc<ColdOpens>,
}

impl Display for ColdOpenStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "ColdOpenStore({})", self.target)
    }
}

// Unlike the shared fixed-delay/proxy utilities, this wrapper suspends a
// selected segment's first read without blocking an executor thread.
impl ColdOpenStore {
    async fn before_read(&self, location: &Path) -> StoreResult<Option<ActiveOpen<'_>>> {
        let uuid = location
            .parts()
            .find_map(|part| Uuid::parse_str(part.as_ref()).ok());
        if let Some(uuid) = uuid
            && let Some(gate) = self.opens.gates.get(&uuid)
        {
            let active = if !gate.claimed.swap(true, Ordering::SeqCst) {
                let active = self.opens.active.fetch_add(1, Ordering::SeqCst) + 1;
                let active_open = ActiveOpen(&self.opens.active);
                self.opens.peak.fetch_max(active, Ordering::SeqCst);
                self.opens.started.send(uuid).unwrap();
                gate.release.acquire().await.unwrap().forget();
                Some(active_open)
            } else {
                None
            };
            // Fail retries too, until the test explicitly restores storage.
            if gate.fail.load(Ordering::SeqCst) {
                return Err(lance_io::storage::Error::Generic {
                    store: "ColdOpenStore",
                    source: format!("injected open failure for {uuid}").into(),
                });
            }
            return Ok(active);
        }
        Ok(None)
    }
}

#[async_trait]
impl StorageBackend for ColdOpenStore {
    async fn get_opts(&self, location: &Path, options: GetOptions) -> StoreResult<GetResult> {
        let _active = self.before_read(location).await?;
        self.target.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> StoreResult<Vec<Bytes>> {
        let _active = self.before_read(location).await?;
        self.target.get_ranges(location, ranges).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> StoreResult<PutResult> {
        self.target.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.target.put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.target.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.target.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.target.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StoreResult<PaginatedListResult> {
        self.target.list_paginated(prefix, options).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.target.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
        self.target.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> StoreResult<()> {
        self.target.rename_opts(from, to, options).await
    }
}

struct Fixture {
    _dir: TempStrDir,
    dataset: Arc<Dataset>,
    indices: Vec<IndexMetadata>,
    opens: Arc<ColdOpens>,
    started: mpsc::UnboundedReceiver<Uuid>,
}

impl Fixture {
    async fn build_segments(dir: &TempStrDir, models: [usize; 3]) -> (Dataset, Vec<IndexMetadata>) {
        let reader = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Float32Type>(2.into()))
            .into_reader_rows(RowCount::from(8), BatchCount::from(3));
        let mut dataset = Dataset::write(
            reader,
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 8,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut indices = Vec::with_capacity(models.len());
        for (fragment, model) in dataset.get_fragments().iter().zip(models) {
            let values = if model == 0 {
                vec![1.0, 0.0, -1.0, 0.0]
            } else {
                vec![-1.0, 0.0, 1.0, 0.0]
            };
            let centroids =
                arrow_array::FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2)
                    .unwrap();
            let params = VectorIndexParams::with_ivf_flat_params(
                DistanceType::L2,
                IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap(),
            );
            indices.push(
                dataset
                    .create_index_builder(&["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_owned())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(indices.len(), models.len());
        (dataset, indices)
    }

    async fn new(models: [usize; 3]) -> Self {
        let dir = TempStrDir::default();
        let (mut dataset, indices) = Self::build_segments(&dir, models).await;
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices.clone())
            .await;
        let dataset = Dataset::open(dir.as_str()).await.unwrap();
        let (started_tx, started) = mpsc::unbounded_channel();
        let opens = Arc::new(ColdOpens {
            gates: indices
                .iter()
                .map(|index| {
                    (
                        index.uuid,
                        OpenGate {
                            claimed: AtomicBool::new(false),
                            release: Semaphore::new(0),
                            fail: AtomicBool::new(false),
                        },
                    )
                })
                .collect(),
            started: started_tx,
            active: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        });
        let dataset =
            Arc::new(dataset.with_backend_wrappers([
                Arc::new(ColdOpenWrapper(opens.clone())) as Arc<dyn BackendWrapper>
            ]));
        Self {
            _dir: dir,
            dataset,
            indices,
            opens,
            started,
        }
    }

    fn exec(&self) -> ANNIvfPartitionExec {
        let query = Query {
            column: "vector".to_owned(),
            key: Arc::new(Float32Array::from(vec![0.4, 0.6])),
            k: 3,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 2,
            maximum_nprobes: Some(2),
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: 1,
            dist_q_c: 0.0,
            approx_mode: Default::default(),
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
        };
        ANNIvfPartitionExec::try_new_with_metadata(self.dataset.clone(), &self.indices, query)
            .unwrap()
    }

    fn release(&self, segment: usize) {
        self.opens.gates[&self.indices[segment].uuid]
            .release
            .add_permits(1);
    }
}

async fn assert_recall(dataset: &Dataset, k: usize, ranked: usize, nprobes: usize) {
    let stats_holder = StatsHolder::default();
    let query = Float32Array::from(vec![0.4, 0.6]);
    let actual = dataset
        .scan()
        .nearest("vector", &query, k)
        .unwrap()
        .minimum_nprobes(nprobes)
        .maximum_nprobes(nprobes)
        .project(&Vec::<String>::new())
        .unwrap()
        .with_row_id()
        .scan_stats_callback(stats_holder.get_setter())
        .try_into_batch()
        .await
        .unwrap();
    let expected = dataset
        .scan()
        .nearest("vector", &query, k)
        .unwrap()
        .use_index(false)
        .project(&Vec::<String>::new())
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(actual.num_rows(), k);
    assert_eq!(
        actual[ROW_ID].as_primitive::<UInt64Type>().values(),
        expected[ROW_ID].as_primitive::<UInt64Type>().values()
    );
    for (actual, expected) in actual[DIST_COL]
        .as_primitive::<Float32Type>()
        .values()
        .iter()
        .zip(expected[DIST_COL].as_primitive::<Float32Type>().values())
    {
        assert!((actual - expected).abs() <= 1e-5);
    }
    let stats = stats_holder.consume();
    assert_eq!(stats.all_counts[PARTITIONS_RANKED_METRIC], ranked);
    assert_eq!(stats.all_counts[PARTITIONS_SEARCHED_METRIC], 3 * nprobes);
}

#[rstest]
#[case::legacy_details(2, false)]
#[case::unknown_scheme(2, true)]
#[case::equal_unknown_digests(1, true)]
#[tokio::test]
async fn reopened_mixed_segments(#[case] valid: usize, #[case] unknown_scheme: bool) {
    let dir = TempStrDir::default();
    let (mut dataset, mut segments) = Fixture::build_segments(&dir, [0; 3]).await;
    let expected = CoarseQuantizerFingerprint::from_metadata(&segments[0]).unwrap();
    for segment in &mut segments[valid..] {
        segment.index_details = if unknown_scheme {
            let mut any =
                with_fingerprint(segment.index_details.as_deref(), segment.uuid, None).unwrap();
            // An unknown field must not identify a group, even for equal digests.
            prost::encoding::bytes::encode(
                1000,
                &expected.bind(segment.uuid).fingerprint,
                &mut any.value,
            );
            Some(Arc::new(any))
        } else {
            None
        };
    }
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, segments).await;
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segments.len(), 3);
    for (i, segment) in segments.iter().enumerate() {
        assert_eq!(
            CoarseQuantizerFingerprint::from_metadata(segment),
            (i < valid).then_some(expected)
        );
    }
    // Select partitions once for the valid group and once per remaining segment.
    assert_recall(&dataset, 10, 2 * (1 + segments.len() - valid), 2).await;
}

#[tokio::test]
async fn copied_details_do_not_route_a_rewritten_segment() {
    let dir = TempStrDir::default();
    let (mut dataset, mut segments) = Fixture::build_segments(&dir, [0, 0, 1]).await;
    // An older writer copied the opaque details after reversing the centroid order.
    segments[2].index_details = segments[0].index_details.clone();
    let rewritten_uuid = segments[2].uuid;
    crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, segments).await;
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let segments = dataset.load_indices_by_name("vector_idx").await.unwrap();
    let rewritten = segments.iter().find(|s| s.uuid == rewritten_uuid).unwrap();
    assert!(CoarseQuantizerFingerprint::from_metadata(rewritten).is_none());

    // All 24 vectors have nonnegative coordinates. One probe must select partition
    // 0 for the shared pair and partition 1 for the rewritten segment.
    assert_recall(&dataset, 24, 4, 1).await;
}

fn context(concurrency: usize) -> Arc<TaskContext> {
    Arc::new(
        TaskContext::default()
            .with_session_config(SessionConfig::new().with_target_partitions(concurrency)),
    )
}

// Drive the actual ANN stream while waiting for an observable I/O event.
// The timeout is a hang guard, never the assertion of relative performance.
async fn while_pending<T>(
    stream: &mut SendableRecordBatchStream,
    event: impl Future<Output = T>,
) -> T {
    timeout(Duration::from_secs(5), async {
        tokio::select! {
            value = event => value,
            item = stream.next() => panic!("unexpected output while a preceding segment is blocked: {item:?}"),
        }
    }).await.expect("ANN stream did not reach the expected event")
}

fn metric(exec: &ANNIvfPartitionExec, name: &str) -> usize {
    exec.metrics()
        .unwrap()
        .sum_by_name(name)
        .map(|value| value.as_usize())
        .unwrap_or(0)
}

fn batch_uuid(batch: &RecordBatch) -> Uuid {
    Uuid::parse_str(batch[INDEX_UUID_COLUMN].as_string::<i32>().value(0)).unwrap()
}

#[rstest]
#[case::shared_serial([0, 0, 0], 1)]
#[case::shared_parallel([0, 0, 0], 2)]
#[case::interleaved_serial([0, 1, 0], 1)]
#[case::interleaved_parallel([0, 1, 0], 2)]
#[tokio::test]
async fn cold_opens_are_bounded_and_emit_before_the_group_finishes(
    #[case] models: [usize; 3],
    #[case] concurrency: usize,
) {
    let mut fixture = Fixture::new(models).await;
    let mut exec = fixture.exec();
    exec.query.minimum_nprobes = 1;
    exec.query.maximum_nprobes = Some(1);
    let opened_indices: OpenedIndicesMap = Arc::new(Mutex::new(HashMap::new()));
    exec.opened_indices = Some(opened_indices.clone());
    let mut stream = exec.execute(0, context(concurrency)).unwrap();
    let mut started = HashSet::new();
    for _ in 0..concurrency {
        started.insert(
            while_pending(&mut stream, fixture.started.recv())
                .await
                .unwrap(),
        );
    }
    assert_eq!(
        started,
        fixture.indices[..concurrency]
            .iter()
            .map(|index| index.uuid)
            .collect::<HashSet<_>>()
    );
    assert!(fixture.started.try_recv().is_err());
    // In particular, segment 0 must emit without releasing the other members.
    for (i, model) in models.into_iter().enumerate() {
        fixture.release(i);
        let batch = timeout(Duration::from_secs(5), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(batch_uuid(&batch), fixture.indices[i].uuid);
        // The closest centroid to (0.4, 0.6) is (1, 0) in both models,
        // but reversing their centroid order changes its partition ID.
        let ids = batch[PART_ID_COLUMN].as_list::<i32>().value(0);
        assert_eq!(ids.as_primitive::<UInt32Type>().values(), &[model as u32]);
        let distances = batch[DIST_Q_C_COLUMN].as_list::<i32>().value(0);
        let distances = distances.as_primitive::<Float32Type>().values();
        assert_eq!(distances.len(), 1);
        assert!((distances[0] - 0.72).abs() < 1e-6);
        // The downstream search can reuse each handle as soon as its batch emits.
        assert!(
            opened_indices
                .lock()
                .unwrap()
                .contains_key(&fixture.indices[i].uuid)
        );
    }
    assert!(stream.next().await.is_none());
    assert_eq!(fixture.opens.active.load(Ordering::SeqCst), 0);
    assert!(fixture.opens.peak.load(Ordering::SeqCst) <= concurrency);
    let ranked = if models[1] == 0 { 2 } else { 4 };
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), ranked);

    // A new execution must repeat partition selection even with warm indices.
    let batches = exec
        .execute(0, context(concurrency))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(batches.len(), 3);
    // The first and last segments use the same model in every case.
    for column in [PART_ID_COLUMN, DIST_Q_C_COLUMN] {
        let first = batches[0][column].as_list::<i32>().values().to_data();
        let last = batches[2][column].as_list::<i32>().values().to_data();
        assert!(first.buffers()[0].ptr_eq(&last.buffers()[0]), "{column}");
    }
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 2 * ranked);
    assert_recall(&fixture.dataset, 3, ranked, 2).await;
}

#[tokio::test]
async fn cold_opens_preserve_order_when_a_later_segment_selects_partitions_first() {
    let mut fixture = Fixture::new([0, 0, 0]).await;
    let exec = fixture.exec();
    let mut stream = exec.execute(0, context(2)).unwrap();
    for _ in 0..2 {
        while_pending(&mut stream, fixture.started.recv())
            .await
            .unwrap();
    }
    fixture.release(1);
    while_pending(&mut stream, async {
        while metric(&exec, FIND_PARTITIONS_ELAPSED_METRIC) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(futures::poll!(stream.next()).is_pending());
    fixture.release(0);
    fixture.release(2);
    let batches = stream.try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(
        batches.iter().map(batch_uuid).collect::<Vec<_>>(),
        fixture
            .indices
            .iter()
            .map(|index| index.uuid)
            .collect::<Vec<_>>()
    );
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 2);
    assert_recall(&fixture.dataset, 3, 2, 2).await;
}

#[tokio::test]
async fn cold_open_failure_is_not_silently_skipped() {
    let fixture = Fixture::new([0, 0, 0]).await;
    let failed = fixture.indices[1].uuid;
    fixture.opens.gates[&failed]
        .fail
        .store(true, Ordering::SeqCst);
    for i in 0..3 {
        fixture.release(i);
    }
    let error = fixture
        .exec()
        .execute(0, context(2))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    assert!(matches!(error, DataFusionError::External(_)));
    assert!(
        error
            .to_string()
            .contains(&format!("injected open failure for {failed}"))
    );
    assert_eq!(fixture.opens.active.load(Ordering::SeqCst), 0);
    fixture.opens.gates[&failed]
        .fail
        .store(false, Ordering::SeqCst);
    assert_recall(&fixture.dataset, 3, 2, 2).await;
}

#[tokio::test]
async fn routing_errors_are_shared_without_retry_and_do_not_escape_the_execution() {
    let fixture = Fixture::new([0, 0, 0]).await;
    for i in 0..3 {
        fixture.release(i);
    }
    let mut exec = fixture.exec();
    exec.query.key = Arc::new(Float32Array::from(vec![0.4]));
    let mut stream = exec.execute(0, context(2)).unwrap();
    let mut first_error = None;
    for _ in 0..3 {
        let error = timeout(Duration::from_secs(5), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        let DataFusionError::Shared(error) = error else {
            panic!("expected shared routing error: {error}");
        };
        assert!(matches!(error.as_ref(), DataFusionError::Execution(_)));
        assert!(error.to_string().contains("different dimensions"));
        if let Some(first) = &first_error {
            assert!(Arc::ptr_eq(first, &error));
        } else {
            first_error = Some(error);
        }
    }
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 2);
    drop(stream);
    exec.query.key = Arc::new(Float32Array::from(vec![0.4, 0.6]));
    assert_eq!(
        exec.execute(0, context(2))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len(),
        3
    );
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 4);
    assert_recall(&fixture.dataset, 3, 2, 2).await;
}

#[tokio::test]
async fn dropping_the_stream_cancels_routing_while_cold_reads_drain() {
    let mut fixture = Fixture::new([0, 0, 0]).await;
    let exec = fixture.exec();
    let owners = Arc::strong_count(&fixture.dataset);
    let mut stream = exec.execute(0, context(2)).unwrap();
    for _ in 0..2 {
        while_pending(&mut stream, fixture.started.recv())
            .await
            .unwrap();
    }
    assert_eq!(fixture.opens.active.load(Ordering::SeqCst), 2);
    assert!(Arc::strong_count(&fixture.dataset) > owners);
    drop(stream);
    assert_eq!(Arc::strong_count(&fixture.dataset), owners);

    // ScanScheduler can finish already submitted reads after the opening
    // futures are dropped. They must not resume routing or start segment 3.
    for i in 0..3 {
        fixture.release(i);
    }
    timeout(Duration::from_secs(5), async {
        while fixture.opens.active.load(Ordering::SeqCst) != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("submitted reads did not drain after cancellation");
    assert!(fixture.started.try_recv().is_err());
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 0);
    assert_eq!(
        exec.execute(0, context(2))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .len(),
        3
    );
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 2);
    assert_recall(&fixture.dataset, 3, 2, 2).await;
}

#[tokio::test]
async fn uuid_only_plan_selects_partitions_independently_for_each_segment() {
    let fixture = Fixture::new([0, 0, 0]).await;
    let plan = fixture.exec();
    let exec = ANNIvfPartitionExec::try_new(plan.dataset, plan.index_uuids, plan.query).unwrap();
    for i in 0..3 {
        fixture.release(i);
    }
    let batches = exec
        .execute(0, context(2))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        batches.iter().map(batch_uuid).collect::<Vec<_>>(),
        exec.index_uuids
    );
    assert_eq!(metric(&exec, PARTITIONS_RANKED_METRIC), 6);

    // The wire plan carries only UUIDs. Decoding can recover the group from
    // the pinned manifest without changing segment order or the wire schema.
    #[cfg(feature = "substrait")]
    {
        let proto = ann_ivf_partition_exec_to_proto(&exec).await.unwrap();
        let decoded = ann_ivf_partition_exec_from_proto(proto, Some(fixture.dataset.clone()))
            .await
            .unwrap();
        let restored = decoded
            .execute(0, context(2))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(restored, batches);
        assert_eq!(metric(&decoded, PARTITIONS_RANKED_METRIC), 2);
    }
    assert_recall(&fixture.dataset, 3, 2, 2).await;
}
